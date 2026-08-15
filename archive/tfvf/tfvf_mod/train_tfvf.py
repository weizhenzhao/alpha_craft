#!/usr/bin/env python3
"""
TFVF 模型训练脚本（精简版）。

与 train_iFinD_distribute.py 相比：
- 移除 mean_array、scale_array、close_tm、close_base、labelvalid 等冗余缓存
- 仅加载 trade_data、label、codelist、w、date_pd_list
- 模型直接预测次日收益率，用于排序，无需反归一化

数据由 data_prep_tfvf.py 生成。

用法:
  # 训练 + 训练结束后自动预测
  python train_tfvf.py
  python train_tfvf.py --data-dir ./data/data_train --epochs 50

  # 使用 data_prep_tfvf.py 生成的按年份划分数据（含 split_info.json）
  python train_tfvf.py --data-dir ../data/data_train

  # 仅预测（需已有 models_tfvf/best_sharpe.pth）
  python train_tfvf.py --predict-only
  python train_tfvf.py --predict-only --data-dir ./data/data_train

  # 预测时输出分月评测指标
  python train_tfvf.py --predict-only --monthly
"""

import os
import sys
import json
import glob
import random
import argparse
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from datetime import datetime
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm
from collections import Counter

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_BASE_DIR = _SCRIPT_DIR
for _up in range(5):
    if os.path.isdir(os.path.join(_BASE_DIR, "factor_gen")):
        break
    _parent = os.path.dirname(_BASE_DIR)
    if _parent == _BASE_DIR:
        break
    _BASE_DIR = _parent
for _p in (_BASE_DIR, os.path.join(_BASE_DIR, "factor_gen"), os.path.join(_BASE_DIR, "data_daily")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from Rankloss2 import RankLoss
from TF_VFModel import TF_VFModel
from torch.utils.tensorboard import SummaryWriter

try:
    from factor_gen.stock_data import stock_data_path
    from factor_gen.index_data import index_data_path, load_index_pct
except ImportError:
    from stock_data import stock_data_path
    from index_data import index_data_path, load_index_pct


def weights_init(m):
    classname = m.__class__.__name__
    if "Linear" in classname:
        nn.init.kaiming_uniform_(m.weight, a=5 ** 0.5)
        if m.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(m.weight)
            bound = 1 / (fan_in ** 0.5)
            nn.init.uniform_(m.bias, -bound, bound)
    elif "BatchNorm" in classname:
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)


def setup_distributed(rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12355"
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def cleanup_distributed():
    dist.destroy_process_group()


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class TFVFDataset(Dataset):
    """精简版 Dataset：仅 x, y, code, w，按日期分组。支持 split_info 按年份划分或默认 70/20/10"""

    def __init__(self, x_path, y_path, c_path, w_path, date_list, split="train", split_info=None):
        X = np.load(x_path, allow_pickle=True)
        Y = np.load(y_path)
        code_list = np.load(c_path, allow_pickle=True)
        w = np.load(w_path)

        date_counts = Counter(date_list)
        unique_dates = sorted(date_counts.keys())

        if split_info and (split_info.get("train_dates") or split_info.get("test_dates")):
            train_dates = set(split_info.get("train_dates", []))
            test_dates = set(split_info.get("test_dates", []))
            train_dates_list = sorted(train_dates)
            val_size = min(max(1, int(0.2 * len(train_dates_list))), max(0, len(train_dates_list) - 1))
            val_dates_list = train_dates_list[-val_size:] if val_size > 0 else []
            train_dates_list = train_dates_list[:-val_size] if val_size > 0 else train_dates_list
            test_dates_list = sorted(test_dates)
            if split == "train":
                self.dates = train_dates_list
            elif split == "val":
                self.dates = val_dates_list
            else:
                self.dates = test_dates_list
        else:
            total_dates = len(unique_dates)
            train_end = int(0.7 * total_dates)
            val_end = int(0.9 * total_dates)
            if split == "train":
                self.dates = unique_dates[:train_end]
            elif split == "val":
                self.dates = unique_dates[train_end:val_end]
            else:
                self.dates = unique_dates[val_end:]

        date_to_indices = {}
        idx = 0
        for d in unique_dates:
            cnt = date_counts[d]
            date_to_indices[d] = list(range(idx, idx + cnt))
            idx += cnt

        self.x_list = []
        self.y_list = []
        self.code_list = []
        self.w_list = []
        for d in self.dates:
            if d not in date_to_indices:
                continue
            indices = date_to_indices[d]
            self.x_list.append(X[indices])
            self.y_list.append(Y[indices])
            self.code_list.append(code_list[indices])
            self.w_list.append(w[indices])

    def __len__(self):
        return len(self.x_list)

    def __getitem__(self, i):
        return (
            torch.tensor(self.x_list[i], dtype=torch.float32),
            torch.tensor(self.y_list[i], dtype=torch.float32),
            torch.tensor(self.code_list[i], dtype=torch.int32),
            torch.tensor(self.w_list[i], dtype=torch.float32),
        )


def create_dataloaders(data_dir, use_distributed=False, world_size=1, verbose=True):
    date_list = json.load(open(os.path.join(data_dir, "date_pd_list.json")))
    split_info_path = os.path.join(data_dir, "split_info.json")
    split_info = None
    if os.path.exists(split_info_path):
        split_info = json.load(open(split_info_path))
        if verbose:
            n_train = len(split_info.get("train_dates", []))
            n_test = len(split_info.get("test_dates", []))
            print(f"  加载 split_info.json: 训练 {n_train} 天, 测试 {n_test} 天（按年份划分）")
    train_ds = TFVFDataset(
        os.path.join(data_dir, "trade_data.npy"),
        os.path.join(data_dir, "label.npy"),
        os.path.join(data_dir, "codelist.npy"),
        os.path.join(data_dir, "w.npy"),
        date_list,
        split="train",
        split_info=split_info,
    )
    val_ds = TFVFDataset(
        os.path.join(data_dir, "trade_data.npy"),
        os.path.join(data_dir, "label.npy"),
        os.path.join(data_dir, "codelist.npy"),
        os.path.join(data_dir, "w.npy"),
        date_list,
        split="val",
        split_info=split_info,
    )
    test_ds = TFVFDataset(
        os.path.join(data_dir, "trade_data.npy"),
        os.path.join(data_dir, "label.npy"),
        os.path.join(data_dir, "codelist.npy"),
        os.path.join(data_dir, "w.npy"),
        date_list,
        split="test",
        split_info=split_info,
    )

    train_sampler = DistributedSampler(train_ds, shuffle=False) if use_distributed else None
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=False, sampler=train_sampler, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, pin_memory=torch.cuda.is_available())
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, pin_memory=torch.cuda.is_available())
    return train_loader, val_loader, test_loader, date_list, val_ds.dates, test_ds.dates


def main_worker(rank, world_size, args):
    set_seed(42)
    if world_size > 1:
        setup_distributed(rank, world_size)

    data_dir = args.data_dir or os.path.join(_BASE_DIR, "data", "data_train")
    use_distributed = world_size > 1
    universe = getattr(args, "universe", None) or os.environ.get("ALPHA_UNIVERSE", "csi800").strip().lower()
    os.environ["ALPHA_UNIVERSE"] = universe

    with open(os.path.join(data_dir, "mapping.json"), "r") as f:
        mapping = json.load(f)
    mapping_inv = {int(v): k for k, v in mapping.items()}

    with open(os.path.join(data_dir, "input_dim.json"), "r") as f:
        input_dim = json.load(f)["input_dim"]

    if rank == 0:
        print(f"数据目录: {data_dir}")
    train_loader, val_loader, test_loader, date_list, val_dates, test_dates = create_dataloaders(
        data_dir, use_distributed, world_size, verbose=(rank == 0)
    )

    model = TF_VFModel(input_dim=input_dim, d_model=32, n_heads=1, ff_dim=32)
    model.apply(weights_init)
    rankloss = RankLoss(
        temperature=getattr(args, "temperature", 1.0),
        mse_weight=getattr(args, "mse_weight", 1.0),
    )

    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    if use_distributed:
        model = model.to(device)
        model = DDP(model, device_ids=[rank])
    else:
        if device.type == "cuda" and torch.cuda.device_count() > 1:
            model = nn.DataParallel(model)
        model = model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-5)
    writer = SummaryWriter("runs/tfvf_simple") if rank == 0 else None

    EPOCHS = 0 if getattr(args, "predict_only", False) else args.epochs
    max_sharpe = float("-inf")
    sharpe_history = []  # 用于早停：验证集夏普连续3次下降则停止

    date_counts = Counter(date_list)
    unique_dates = sorted(date_counts.keys())
    date_to_indices = {}
    idx = 0
    for d in unique_dates:
        date_to_indices[d] = list(range(idx, idx + date_counts[d]))
        idx += date_counts[d]

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        total = 0
        pbar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Epoch {epoch}")

        for batch_idx, (x, y, code, w) in pbar:
            x = x.squeeze(0).to(device)
            y = y.squeeze(0).to(device)
            w = w.squeeze(0).squeeze(-1).to(device)

            optimizer.zero_grad()
            y_pred = model(x)
            loss = rankloss(y_pred, y)
            loss = loss.mean()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * x.size(0)
            total += x.size(0)
            pbar.set_postfix(loss=loss.item())

        train_loss = running_loss / total

        if (epoch + 1) % 1 == 0:
            model.eval()
            val_loss = 0.0
            val_total = 0
            all_val_data = []
            with torch.no_grad():
                for x, y, code, w in tqdm(val_loader, desc="Val"):
                    x = x.squeeze(0).to(device)
                    y = y.squeeze(0).to(device)
                    w = w.squeeze(0).squeeze(-1).to(device)
                    y_pred = model(x)
                    loss = (rankloss(y_pred, y) * w).mean()
                    val_loss += loss.item() * x.size(0)
                    val_total += x.size(0)

                    pred = y_pred.squeeze(-1).cpu().numpy()
                    true_ret = y.squeeze(-1).cpu().numpy()
                    codes = code.squeeze(0).squeeze(-1).numpy()
                    for i in range(len(codes)):
                        all_val_data.append({"pred": pred[i], "true": true_ret[i], "code": codes[i]})

            val_loss /= val_total

            # 按日期分组，取每日 top5 真实收益
            date_idx = 0
            top5_returns = []
            for d in val_dates:
                n = date_counts[d]
                batch = all_val_data[date_idx : date_idx + n]
                date_idx += n
                sorted_batch = sorted(batch, key=lambda x: x["pred"], reverse=True)
                for s in sorted_batch[:5]:
                    top5_returns.append(s["true"])

            top5_returns = np.array(top5_returns, dtype=float)
            val_acc = top5_returns.mean() if len(top5_returns) > 0 else 0
            ann_ret = top5_returns.mean() * 252 if len(top5_returns) > 0 else 0
            ann_vol = top5_returns.std() * (252 ** 0.5) if len(top5_returns) > 1 else 1e-6
            sharpe = (ann_ret - 0) / ann_vol if ann_vol > 0 else 0

            if sharpe > max_sharpe:
                max_sharpe = sharpe
                save_path = os.path.join(_BASE_DIR, "models_tfvf", "best_sharpe.pth")
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                state = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
                torch.save(state, save_path)

            sharpe_history.append(sharpe)
            # 早停：至少训练 4 个 epoch 后，验证集夏普连续3次下降则停止
            if epoch >= 3 and len(sharpe_history) >= 4 and all(sharpe_history[-i] < sharpe_history[-i - 1] for i in range(1, 4)):
                if rank == 0:
                    print(f"早停: 验证集夏普连续3次下降 ({sharpe_history[-4]:.4f} -> {sharpe_history[-3]:.4f} -> {sharpe_history[-2]:.4f} -> {sharpe_history[-1]:.4f})")
                break

            if rank == 0:
                writer.add_scalar("Loss/train", train_loss, epoch)
                writer.add_scalar("Loss/val", val_loss, epoch)
                writer.add_scalar("Sharpe/val", sharpe, epoch)
            print(f"Epoch {epoch}: Train Loss {train_loss:.4f} | Val Loss {val_loss:.4f} | Val Acc {val_acc:.4f} | Sharpe {sharpe:.4f} | Max Sharpe {max_sharpe:.4f}")

    # 推理：加载最优模型，输出预测
    if rank == 0:
        ckpt_list = glob.glob(os.path.join(_BASE_DIR, "models_tfvf", "best_sharpe.pth"))
        if getattr(args, "predict_only", False) and not ckpt_list:
            print("错误: --predict-only 需要已有 models_tfvf/best_sharpe.pth，请先运行训练")
            return
        if ckpt_list:
            state = torch.load(ckpt_list[0], map_location=device)
            if hasattr(model, "module"):
                model.module.load_state_dict(state, strict=False)
            else:
                model.load_state_dict(state, strict=False)
        model.eval()

        if not test_dates:
            print("警告: 测试集为空（无 split_info 或 test_dates 为空），跳过预测")
        code_list_test, ratio_pred_list, ratio_true_list, date_list_test, x_list = [], [], [], [], []
        with torch.no_grad():
            for x, y, code, w in test_loader:
                x = x.squeeze(0).to(device)
                y_pred = model(x).squeeze(-1).cpu().numpy()
                y_true = y.squeeze(0).squeeze(-1).numpy()
                codes = code.squeeze(0).squeeze(-1).numpy()
                x_np = x.cpu().numpy()
                for i in range(len(codes)):
                    code_list_test.append(mapping_inv.get(int(codes[i]), str(codes[i])))
                    ratio_pred_list.append(float(y_pred[i]))
                    ratio_true_list.append(float(y_true[i]))
                    x_list.append(x_np[i])
        dates_flat = []
        for d in test_dates:
            dates_flat.extend([d] * date_counts[d])
        date_list_test = dates_flat[: len(code_list_test)]

        df_pred = pd.DataFrame({
            "code": code_list_test,
            "ratio_pred": ratio_pred_list,
            "ratio_true": ratio_true_list,
            "date": date_list_test,
            "_idx": range(len(code_list_test)),
        })
        # 每天只保留预测收益最高的前5只股票
        df_pred = (
            df_pred.sort_values(["date", "ratio_pred"], ascending=[True, False])
            .groupby("date", as_index=False)
            .head(5)
        )
        df_pred = df_pred.reset_index(drop=True)

        # 合并附加字段：行业类型、开盘价、收盘价、市值、成交量、指数涨跌幅、Alpha前6、营业收入、总资产
        df_pred["dt"] = pd.to_datetime(df_pred["date"])
        df_pred["代码"] = df_pred["code"].astype(str)
        data_csv = getattr(args, "data_csv", None) or stock_data_path(universe=universe)
        mkt_cols = ["简称", "开盘价(元)", "收盘价(元)", "成交量(万股)", "总市值(万元)", "营业收入", "净资产", "总资产"]
        try:
            mkt_header = pd.read_csv(data_csv, nrows=0).columns.tolist()
            date_col = "dt" if "dt" in mkt_header else "时间"
            merge_cols = [c for c in mkt_cols if c in mkt_header]
            usecols = ["代码", date_col] + merge_cols
            mkt_df = pd.read_csv(data_csv, encoding="utf-8-sig", usecols=usecols)
            mkt_df = mkt_df.rename(columns={date_col: "dt"})
            mkt_df["dt"] = pd.to_datetime(mkt_df["dt"].astype(str).str[:10])
            mkt_df["代码"] = mkt_df["代码"].astype(str)
            mkt_df = mkt_df.drop_duplicates(subset=["dt", "代码"], keep="first")
            df_pred = df_pred.merge(mkt_df[["dt", "代码"] + merge_cols], on=["dt", "代码"], how="left")
            if "简称" in df_pred.columns:
                df_pred = df_pred.rename(columns={"简称": "股票名称"})
            if "股票名称" not in df_pred.columns:
                df_pred["股票名称"] = ""
        except Exception:
            if "股票名称" not in df_pred.columns:
                df_pred["股票名称"] = ""
            for c in mkt_cols:
                if c not in df_pred.columns and c != "简称":
                    df_pred[c] = np.nan
        if "总资产" not in df_pred.columns and "净资产" in df_pred.columns:
            df_pred["总资产"] = df_pred["净资产"]
        elif "总资产" not in df_pred.columns:
            df_pred["总资产"] = np.nan
        try:
            from factor_gen.industry_neutralize import get_industry_for_df
        except ImportError:
            from industry_neutralize import get_industry_for_df
        try:
            df_pred["行业类型"] = get_industry_for_df(df_pred[["dt", "代码"]].copy(), _BASE_DIR, verbose=False)
        except Exception:
            df_pred["行业类型"] = "未知"
        try:
            index_path = index_data_path(universe=universe)
            index_pct = load_index_pct(index_path)
            df_pred["指数涨跌幅"] = df_pred["dt"].map(index_pct)
        except Exception:
            df_pred["指数涨跌幅"] = np.nan
        roll_cols_path = os.path.join(data_dir, "roll_cols.json")
        if os.path.exists(roll_cols_path):
            roll_cols = json.load(open(roll_cols_path))
            alpha_indices = [i for i, c in enumerate(roll_cols) if c.startswith("alpha_") and c[6:].isdigit()][:6]
            for j, feat_idx in enumerate(alpha_indices):
                df_pred[f"alpha_{j}"] = [float(x_list[int(row["_idx"])][0, feat_idx]) for _, row in df_pred.iterrows()]
        else:
            for j in range(6):
                df_pred[f"alpha_{j}"] = np.nan
        df_pred = df_pred.drop(columns=["_idx"], errors="ignore")

        # 标注跨假期：次日间隔>3天时 ratio_true 无效（被 fillna 为 0）
        unique_dates = sorted(set(str(d)[:10] for d in date_list))
        date_to_note = {}
        for i, d in enumerate(unique_dates):
            if i + 1 < len(unique_dates):
                next_d = unique_dates[i + 1]
                gap = (pd.Timestamp(next_d) - pd.Timestamp(d)).days
                date_to_note[d] = "跨假期" if gap > 3 else ""
            else:
                date_to_note[d] = "最后一天"
        df_pred["备注"] = df_pred["date"].apply(lambda x: date_to_note.get(str(x)[:10], ""))

        stime = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(_BASE_DIR, "data", f"tfvf_pred_{stime}.csv")
        col_order = ["date", "代码", "股票名称", "ratio_pred", "ratio_true", "备注", "行业类型", "开盘价(元)", "收盘价(元)", "总市值(万元)", "成交量(万股)", "指数涨跌幅"] + [f"alpha_{j}" for j in range(6)] + ["营业收入", "总资产"]
        col_order = [c for c in col_order if c in df_pred.columns]
        out_cols = [c for c in col_order if c in df_pred.columns]
        df_pred[out_cols].to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"预测结果已保存: {out_path}")

        # 评价指标：参考 factor_predict 全面计算
        if len(df_pred) >= 2:
            df_pred["dt"] = pd.to_datetime(df_pred["date"])
            daily_ret = df_pred.groupby("dt")["ratio_true"].mean()
            # 排除最后一天：future_return 为次日收益，最后一天无下一交易日数据
            last_date = daily_ret.index.max()
            if last_date is not pd.NaT:
                daily_ret = daily_ret.drop(last_date, errors="ignore")
            daily_ret = daily_ret.dropna()
            if len(daily_ret) >= 2:
                mean_raw = float(daily_ret.mean())
                if abs(mean_raw) > 0.5:
                    daily_ret = daily_ret / 100.0
                n_days = len(daily_ret)
                total_return = float(daily_ret.sum())
                mean_daily = float(daily_ret.mean())
                std_daily = float(daily_ret.std()) if n_days > 1 else 1e-10
                sharpe = (mean_daily / std_daily) if std_daily > 0 else 0.0
                # 最大回撤：基于累积净值
                cum_wealth = (1 + daily_ret).cumprod()
                peak_w = cum_wealth.cummax()
                dd_pct = (peak_w - cum_wealth) / peak_w
                max_dd = float(dd_pct.max()) if len(dd_pct) else 0.0
                trough_date = dd_pct.idxmax() if len(dd_pct) and max_dd > 0 else None
                peak_date = None
                if trough_date is not None:
                    before = cum_wealth.loc[:trough_date]
                    if len(before) > 0:
                        pv = before.max()
                        peak_date = before[before == pv].index[-1]
                calmar = (total_return / max_dd) if max_dd > 0 else (total_return if total_return <= 0 else np.inf)
                win_rate_daily = float((daily_ret > 0).mean())
                # 个股胜率、盈亏比
                valid_dates = set(daily_ret.index)
                stock_returns = df_pred[df_pred["dt"].isin(valid_dates)]["ratio_true"].dropna()
                if abs(stock_returns.mean()) > 0.5:
                    stock_returns = stock_returns / 100.0
                win_rate_stock = float((stock_returns > 0).mean()) if len(stock_returns) > 0 else np.nan
                wins = stock_returns[stock_returns > 0]
                losses = stock_returns[stock_returns < 0]
                avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
                avg_loss = float(losses.mean()) if len(losses) > 0 else 0.0
                profit_loss_ratio = (avg_win / abs(avg_loss)) if (avg_loss != 0 and len(losses) > 0) else (np.inf if len(wins) > 0 else np.nan)
                # 单日组合最大跌幅
                min_daily = float(daily_ret.min())
                min_daily_date = daily_ret.idxmin()
                # 手续费（与 factor_predict 一致）
                top_k = 5
                commission_rate, transfer_fee_rate, stamp_tax_rate = 0.0003, 0.00001, 0.0005
                buy_cost_rate = commission_rate + transfer_fee_rate
                sell_cost_rate = commission_rate + transfer_fee_rate + stamp_tax_rate
                daily_stocks = {dt: set(df_pred[df_pred["dt"] == dt]["code"].astype(str).tolist()) for dt in sorted(df_pred["dt"].unique())}
                sorted_dates = sorted(daily_stocks.keys())
                daily_costs = []
                for i, dt in enumerate(sorted_dates):
                    if i == 0:
                        buy_ratio, sell_ratio = 1.0, 0.0
                    else:
                        prev_stocks = daily_stocks[sorted_dates[i - 1]]
                        curr_stocks = daily_stocks[dt]
                        sell_ratio = len(prev_stocks - curr_stocks) / top_k if top_k > 0 else 0.0
                        buy_ratio = len(curr_stocks - prev_stocks) / top_k if top_k > 0 else 0.0
                    daily_costs.append(sell_ratio * sell_cost_rate + buy_ratio * buy_cost_rate)
                cost_series = pd.Series(daily_costs, index=sorted_dates)
                cost_series = cost_series.reindex(daily_ret.index, fill_value=0.0)
                total_cost = float(cost_series.sum())
                daily_ret_net = daily_ret - cost_series
                total_return_net = float(daily_ret_net.sum())
                cum_net = daily_ret_net.cumsum()
                peak_net = cum_net.cummax()
                dd_net = cum_net - peak_net
                max_dd_net = float((-dd_net).max()) if len(dd_net) else 0.0
                calmar_net = (total_return_net / max_dd_net) if max_dd_net > 0 else (total_return_net if total_return_net <= 0 else np.inf)
                # 预测与真实收益相关系数
                both = df_pred[["ratio_pred", "ratio_true"]].dropna(how="any")
                pred_corr = float(both["ratio_pred"].corr(both["ratio_true"])) if len(both) >= 2 else np.nan

                print("\n" + "=" * 60)
                print("策略评价指标（每日 top5 等权，参考 factor_predict）")
                print("=" * 60)
                corr_str = f"{pred_corr:.6f}" if np.isfinite(pred_corr) else "N/A"
                print(f"  预测与真实收益相关系数: {corr_str}")
                print(f"  交易日数: {n_days}")
                print(f"  日均收益: {mean_daily:.4%}")
                print(f"  日收益标准差: {std_daily:.4%}")
                print(f"  期间累计收益（未扣手续费）: {total_return:.4%}")
                print(f"  夏普比率 (Sharpe, rf=0): {sharpe:.4f}")
                print(f"  日胜率: {win_rate_daily:.2%} ({int((daily_ret > 0).sum())}/{n_days} 天为正)")
                wr_stock_str = f"{win_rate_stock:.2%}" if np.isfinite(win_rate_stock) else "N/A"
                print(f"  个股胜率: {wr_stock_str}")
                plr_str = "∞" if (np.isinf(profit_loss_ratio) and profit_loss_ratio > 0) else (f"{profit_loss_ratio:.2f}" if np.isfinite(profit_loss_ratio) else "N/A")
                loss_detail = f"盈利股均 {avg_win:.4%} / 亏损股均 {abs(avg_loss):.4%}" if len(losses) > 0 else f"盈利股均 {avg_win:.4%}，无亏损"
                print(f"  盈亏比: {plr_str} （{loss_detail}）")
                if trough_date is not None:
                    print(f"  最大回撤: {max_dd:.4%} （{pd.Timestamp(peak_date).date() if peak_date else '?'} 峰值 → {pd.Timestamp(trough_date).date()} 谷底）")
                else:
                    print(f"  最大回撤: {max_dd:.4%}")
                print(f"  单日组合最大跌幅: {min_daily:.4%} （{pd.Timestamp(min_daily_date).date()}）")
                print(f"  卡玛比率 (Calmar): {calmar:.4f}" if np.isfinite(calmar) else "  卡玛比率: N/A")
                print(f"  交易手续费: 期间累计 {total_cost:.4%}")
                print(f"  扣除手续费后: 累计收益 {total_return_net:.4%}, 最大回撤 {max_dd_net:.4%}, 卡玛 {calmar_net:.4f}")

                # 按月输出（参考 factor_predict 分月指标）
                if getattr(args, "monthly", False):
                    monthly_rows = []
                    daily_ret.index = pd.to_datetime(daily_ret.index)
                    months = daily_ret.index.to_period("M").astype(str)
                    cost_series.index = pd.to_datetime(cost_series.index)
                    for month in sorted(months.unique()):
                        mask = months == month
                        ret = daily_ret[mask].copy()
                        if len(ret) < 1:
                            continue
                        cost_m = cost_series[mask]
                        n_m = len(ret)
                        tot_m = float(ret.sum())
                        mean_m = float(ret.mean())
                        std_m = float(ret.std()) if n_m > 1 else 1e-10
                        sharpe_m = (mean_m / std_m) if std_m > 0 else 0.0
                        cum_m = ret.cumsum()
                        dd_m = cum_m - cum_m.cummax()
                        max_dd_m = float((-dd_m).max()) if len(dd_m) else 0.0
                        calmar_m = (tot_m / max_dd_m) if max_dd_m > 0 else (tot_m if tot_m <= 0 else np.inf)
                        wr_daily_m = float((ret > 0).mean())
                        cost_sum_m = float(cost_m.sum())
                        tot_net_m = tot_m - cost_sum_m
                        valid_dates_m = set(ret.index)
                        stock_ret_m = df_pred[df_pred["dt"].isin(valid_dates_m)]["ratio_true"].dropna()
                        if len(stock_ret_m) > 0 and abs(stock_ret_m.mean()) > 0.5:
                            stock_ret_m = stock_ret_m / 100.0
                        wr_stock_m = float((stock_ret_m > 0).mean()) if len(stock_ret_m) > 0 else np.nan
                        wins_m = stock_ret_m[stock_ret_m > 0]
                        losses_m = stock_ret_m[stock_ret_m < 0]
                        avg_win_m = float(wins_m.mean()) if len(wins_m) > 0 else 0.0
                        avg_loss_m = float(losses_m.mean()) if len(losses_m) > 0 else 0.0
                        plr_m = (avg_win_m / abs(avg_loss_m)) if (avg_loss_m != 0 and len(losses_m) > 0) else (np.inf if len(wins_m) > 0 else np.nan)
                        monthly_rows.append({
                            "month": month,
                            "n_days": n_m,
                            "total_return": tot_m,
                            "mean_daily": mean_m,
                            "sharpe": sharpe_m,
                            "max_dd": max_dd_m,
                            "calmar": calmar_m,
                            "win_rate_daily": wr_daily_m,
                            "win_rate_stock": wr_stock_m,
                            "profit_loss_ratio": plr_m,
                            "total_return_net": tot_net_m,
                        })
                    df_monthly = pd.DataFrame(monthly_rows)
                    monthly_path = os.path.join(_BASE_DIR, "data", f"tfvf_metrics_monthly_{stime}.csv")
                    df_monthly.to_csv(monthly_path, index=False, encoding="utf-8-sig")
                    print("\n" + "=" * 60)
                    print("分月评测指标")
                    print("=" * 60)
                    for _, row in df_monthly.iterrows():
                        calmar_s = f"{row['calmar']:.4f}" if np.isfinite(row["calmar"]) else "N/A"
                        wr_stock_s = f"{row['win_rate_stock']:.2%}" if np.isfinite(row["win_rate_stock"]) else "N/A"
                        plr_s = "∞" if (np.isinf(row["profit_loss_ratio"]) and row["profit_loss_ratio"] > 0) else (f"{row['profit_loss_ratio']:.2f}" if np.isfinite(row["profit_loss_ratio"]) else "N/A")
                        print(f"\n  {row['month']}: {int(row['n_days'])} 个交易日")
                        print(f"    累计收益: {row['total_return']:.4%}, 日均: {row['mean_daily']:.4%}, 夏普: {row['sharpe']:.4f}, 最大回撤: {row['max_dd']:.4%}, 卡玛: {calmar_s}")
                        print(f"    日胜率: {row['win_rate_daily']:.2%}, 个股胜率: {wr_stock_s}, 盈亏比: {plr_s}")
                        print(f"    扣费后累计: {row['total_return_net']:.4%}")
                    print(f"\n  已保存: {monthly_path}")

    if world_size > 1:
        cleanup_distributed()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=None, help="数据目录")
    parser.add_argument("--universe", type=str, default=None, help="universe: csi800|csi300|csi500|csi1000（默认 csi800，读 ALPHA_UNIVERSE）。决定预测附加字段合并用的行情 csv 与指数路径")
    parser.add_argument("--data-csv", type=str, default=None, help="行情 CSV 路径（合并预测附加字段用）；默认按 universe 解析 jq csv")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--predict-only", action="store_true", help="仅预测，不训练（需已有 models_tfvf/best_sharpe.pth）")
    parser.add_argument("--monthly", action="store_true", help="预测时输出分月评测指标并保存 CSV")
    parser.add_argument("--mse-weight", type=float, default=1.0, help="Spearman 损失权重，默认 1.0")
    parser.add_argument("--temperature", type=float, default=1.0, help="Spearman 软排序温度，默认 1.0")
    args = parser.parse_args()

    world_size = 1 if args.predict_only else (torch.cuda.device_count() or 1)
    if world_size > 1:
        mp.spawn(main_worker, args=(world_size, args), nprocs=world_size, join=True)
    else:
        main_worker(0, 1, args)
