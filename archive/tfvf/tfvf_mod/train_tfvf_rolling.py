#!/usr/bin/env python3
"""
TFVF 滚动训练与预测脚本。

滚动窗口：250 个交易日
重训频率：每 5 天重训一次
预测范围：每次重训后使用最新模型预测未来 5 天的次日收益率（每日 top5 选股）

- 若有 split_info.json：阶段1 从训练集最早日期开始滚动训练集；阶段2 训练集结束后在测试集上滚动。--predict-only 时跳过阶段1，仅在测试集上滚动
- 若无 split_info：在整个数据上滚动，与训练集方式一致

用法:
  # 使用默认数据目录
  python train_tfvf_rolling.py

  # 指定数据目录、窗口与重训参数
  python train_tfvf_rolling.py --data-dir ../data/data_train --window 250 --retrain-freq 5 --predict-days 5

  # 扩展窗口模式（训练集起始点固定，结束点后移）
  python train_tfvf_rolling.py --expanding-window

  # 多 GPU 并行加速（需 GPU 数 >= workers）
  python train_tfvf_rolling.py --workers 2

  # 单 GPU 下加速数据加载
  python train_tfvf_rolling.py --num-workers 4

  # 每个滚动窗口训练多轮
  python train_tfvf_rolling.py --epochs 5

  # 强制使用 CPU（不用 GPU）
  python train_tfvf_rolling.py --cpu --workers 8
"""

import os
import sys
import json
import argparse
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from datetime import datetime
from torch.utils.data import DataLoader
from tqdm import tqdm
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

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

from train_tfvf import weights_init, set_seed
from Rankloss2 import RankLoss
from TF_VFModel import TF_VFModel
from torch.utils.data import Dataset

try:
    from factor_gen.stock_data import stock_data_path
    from factor_gen.index_data import index_data_path, load_index_pct
except ImportError:
    from stock_data import stock_data_path
    from index_data import index_data_path, load_index_pct


class RollingTFVFDataset(Dataset):
    """按日期列表取数，不做 train/val 划分。用于滚动窗口。"""

    def __init__(self, data_dir, date_list, dates):
        X = np.load(os.path.join(data_dir, "trade_data.npy"), allow_pickle=True)
        Y = np.load(os.path.join(data_dir, "label.npy"))
        code_list = np.load(os.path.join(data_dir, "codelist.npy"), allow_pickle=True)
        w = np.load(os.path.join(data_dir, "w.npy"))

        date_counts = Counter(date_list)
        unique_dates = sorted(date_counts.keys())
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
        for d in dates:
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


def _collate_concat_days(batch):
    """将多天的 (x,y,code,w) 沿样本维拼接为单 batch。"""
    x_list, y_list, c_list, w_list = zip(*batch)
    return (
        torch.cat([b for b in x_list], dim=0).unsqueeze(0),
        torch.cat([b for b in y_list], dim=0).unsqueeze(0),
        torch.cat([b for b in c_list], dim=0).unsqueeze(0),
        torch.cat([b for b in w_list], dim=0).unsqueeze(0),
    )


def train_one_window(
    model,
    rankloss,
    optimizer,
    train_loader,
    train_dates,
    date_counts,
    device,
    save_path,
    batch_size=15,
    epochs=1,
    val_days=0,
    data_dir=None,
    date_list=None,
    mapping_inv=None,
):
    """在单个滚动窗口上训练。按日计算 loss 再平均。多 epoch 时取验证集夏普最大的模型用于预测。"""
    model.train()
    best_sharpe = -np.inf
    best_state = None

    val_loader = None
    val_dates = []
    if val_days > 0 and epochs > 1 and data_dir and date_list and mapping_inv and len(train_dates) > val_days:
        val_dates = train_dates[-val_days:]
        val_ds = RollingTFVFDataset(data_dir, date_list, val_dates)
        if len(val_ds) >= 2:
            val_loader = DataLoader(
                val_ds,
                batch_size=15,
                shuffle=False,
                collate_fn=_collate_concat_days,
                pin_memory=(device.type == "cuda"),
            )

    for epoch in range(epochs):
        start = 0
        for x, y, code, w in train_loader:
            x = x.squeeze(0).to(device)
            y = y.squeeze(0).to(device)

            batch_dates = train_dates[start : min(start + batch_size, len(train_dates))]
            start += len(batch_dates)

            optimizer.zero_grad()
            y_pred = model(x)

            # 按日切分，每日单独算 Spearman loss 再平均（避免跨日混排）
            idx = 0
            losses = []
            for d in batch_dates:
                n = date_counts.get(d, 0)
                if n < 2:
                    idx += n
                    continue
                y_d = y[idx : idx + n]
                p_d = y_pred[idx : idx + n]
                losses.append(rankloss(p_d, y_d))
                idx += n

            loss = torch.stack(losses).mean() if losses else torch.tensor(0.0, device=device)
            loss.backward()
            optimizer.step()

        # 多 epoch 时，用验证集夏普选最优模型
        if val_loader is not None and val_dates:
            model.eval()
            codes, preds, trues, dates, _ = predict_and_collect(
                model, val_loader, val_dates, date_counts, mapping_inv, device
            )
            sharpe = _compute_sharpe_from_pred(codes, preds, trues, dates)
            if sharpe > best_sharpe:
                best_sharpe = sharpe
                state_src = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
                best_state = {k: v.cpu().clone() for k, v in state_src.items()}
            model.train()

    if best_state is not None:
        target = model.module if hasattr(model, "module") else model
        target.load_state_dict(best_state)

    state = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
    torch.save(state, save_path)


def _compute_sharpe_from_pred(
    codes: list,
    preds: list,
    trues: list,
    dates: list,
    top_k: int = 5,
) -> float:
    """从预测结果计算每日 top-k 等权组合的夏普比率。"""
    if len(codes) < 2:
        return -np.inf
    df = pd.DataFrame({"code": codes, "ratio_pred": preds, "ratio_true": trues, "date": dates})
    df = df.sort_values(["date", "ratio_pred"], ascending=[True, False]).groupby("date", as_index=False).head(top_k)
    df["dt"] = pd.to_datetime(df["date"])
    daily_ret = df.groupby("dt")["ratio_true"].mean()
    last_date = daily_ret.index.max()
    if last_date is not pd.NaT:
        daily_ret = daily_ret.drop(last_date, errors="ignore")
    daily_ret = daily_ret.dropna()
    if len(daily_ret) < 2:
        return -np.inf
    mean_raw = float(daily_ret.mean())
    if abs(mean_raw) > 0.5:
        daily_ret = daily_ret / 100.0
    mean_daily = float(daily_ret.mean())
    std_daily = float(daily_ret.std()) if len(daily_ret) > 1 else 1e-10
    return (mean_daily / std_daily) if std_daily > 0 else 0.0


def _compute_metrics(df_sub, label, verbose=True):
    """计算策略评价指标（与 train_tfvf.py 一致）。"""
    if df_sub is None or len(df_sub) < 2:
        if verbose:
            print(f"\n  [{label}] 样本不足，跳过")
        return
    df_sub = df_sub.copy()
    df_sub["dt"] = pd.to_datetime(df_sub["date"])
    daily_ret = df_sub.groupby("dt")["ratio_true"].mean()
    last_date = daily_ret.index.max()
    if last_date is not pd.NaT:
        daily_ret = daily_ret.drop(last_date, errors="ignore")
    daily_ret = daily_ret.dropna()
    if len(daily_ret) < 2:
        if verbose:
            print(f"\n  [{label}] 有效交易日不足，跳过")
        return
    mean_raw = float(daily_ret.mean())
    if abs(mean_raw) > 0.5:
        daily_ret = daily_ret / 100.0
    n_days = len(daily_ret)
    total_return = float(daily_ret.sum())
    mean_daily = float(daily_ret.mean())
    std_daily = float(daily_ret.std()) if n_days > 1 else 1e-10
    sharpe = (mean_daily / std_daily) if std_daily > 0 else 0.0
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
    valid_dates = set(daily_ret.index)
    stock_returns = df_sub[df_sub["dt"].isin(valid_dates)]["ratio_true"].dropna()
    if abs(stock_returns.mean()) > 0.5:
        stock_returns = stock_returns / 100.0
    win_rate_stock = float((stock_returns > 0).mean()) if len(stock_returns) > 0 else np.nan
    wins = stock_returns[stock_returns > 0]
    losses = stock_returns[stock_returns < 0]
    avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
    avg_loss = float(losses.mean()) if len(losses) > 0 else 0.0
    profit_loss_ratio = (avg_win / abs(avg_loss)) if (avg_loss != 0 and len(losses) > 0) else (np.inf if len(wins) > 0 else np.nan)
    min_daily = float(daily_ret.min())
    min_daily_date = daily_ret.idxmin()
    top_k = 5
    commission_rate, transfer_fee_rate, stamp_tax_rate = 0.0003, 0.00001, 0.0005
    buy_cost_rate = commission_rate + transfer_fee_rate
    sell_cost_rate = commission_rate + transfer_fee_rate + stamp_tax_rate
    daily_stocks = {dt: set(df_sub[df_sub["dt"] == dt]["code"].astype(str).tolist()) for dt in sorted(df_sub["dt"].unique())}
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
    both = df_sub[["ratio_pred", "ratio_true"]].dropna(how="any")
    pred_corr = float(both["ratio_pred"].corr(both["ratio_true"])) if len(both) >= 2 else np.nan

    if verbose:
        print("\n" + "=" * 60)
        print(f"策略评价指标 - {label}（每日 top5 等权）")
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


def predict_and_collect(
    model,
    test_loader,
    test_dates,
    date_counts,
    mapping_inv,
    device,
):
    """对测试集预测，返回 (code_list, ratio_pred_list, ratio_true_list, date_list, x_list)。"""
    code_list_test = []
    ratio_pred_list = []
    ratio_true_list = []
    date_list_test = []
    x_list = []

    dates_flat = []
    for d in test_dates:
        dates_flat.extend([d] * date_counts[d])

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

    date_list_test = dates_flat[: len(code_list_test)]
    return code_list_test, ratio_pred_list, ratio_true_list, date_list_test, x_list


def _run_one_window(args):
    """
    单窗口训练+预测的 worker 函数，用于多进程并行。
    每个子进程独立创建模型、加载数据、训练、预测，返回结果。
    """
    (
        step_idx,
        train_dates,
        predict_dates,
        data_dir,
        date_list,
        date_counts,
        mapping_inv,
        input_dim,
        base_dir,
        device_id,
        num_workers,
        epochs,
        val_days,
    ) = args

    # 子进程需重新设置 path 并导入（spawn 模式下子进程是全新解释器）
    if base_dir not in sys.path:
        sys.path.insert(0, base_dir)

    from train_tfvf import weights_init, set_seed
    from Rankloss2 import RankLoss
    from TF_VFModel import TF_VFModel

    set_seed(42 + step_idx)
    device = torch.device(f"cuda:{device_id}" if device_id is not None else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    train_ds = RollingTFVFDataset(data_dir, date_list, train_dates)
    test_ds = RollingTFVFDataset(data_dir, date_list, predict_dates)
    if len(train_ds) == 0 or len(test_ds) == 0:
        first_date = predict_dates[0] if predict_dates else ""
        last_date = predict_dates[-1] if predict_dates else ""
        print(f"  [步骤 {step_idx + 1}] 跳过（无数据）| 预测日期: {first_date}~{last_date}", flush=True)
        return step_idx, [], [], [], [], []

    train_start = train_dates[0] if train_dates else ""
    train_end = train_dates[-1] if train_dates else ""
    pred_start = predict_dates[0] if predict_dates else ""
    pred_end = predict_dates[-1] if predict_dates else ""
    print(f"  [步骤 {step_idx + 1}] 开始训练 | 当前日期: {train_start}~{train_end} | 窗口: {len(train_dates)} 天 | 预测: {pred_start}~{pred_end}", flush=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=15,
        shuffle=False,
        collate_fn=_collate_concat_days,
        pin_memory=(device.type == "cuda"),
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=15,
        shuffle=False,
        collate_fn=_collate_concat_days,
        pin_memory=(device.type == "cuda"),
        num_workers=num_workers,
    )

    model = TF_VFModel(input_dim=input_dim, d_model=32, n_heads=1, ff_dim=32)
    rankloss = RankLoss(temperature=1.0, mse_weight=1.0)
    model = model.to(device)
    model.apply(weights_init)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=1e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-5
    )

    ckpt_dir = os.path.join(base_dir, "models_tfvf")
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f"_rolling_tmp_step{step_idx}.pth")

    train_one_window(
        model, rankloss, optimizer,
        train_loader, train_dates, date_counts, device, ckpt_path,
        epochs=epochs,
        val_days=val_days,
        data_dir=data_dir,
        date_list=date_list,
        mapping_inv=mapping_inv,
    )
    model.eval()

    codes, preds, trues, dates, x_list = predict_and_collect(
        model, test_loader, predict_dates, date_counts, mapping_inv, device
    )

    try:
        os.remove(ckpt_path)
    except OSError:
        pass

    first_date = predict_dates[0] if predict_dates else ""
    last_date = predict_dates[-1] if predict_dates else ""
    dev_str = f"cuda:{device_id}" if device_id is not None else "cpu"
    print(f"  [步骤 {step_idx + 1}] 训练完毕 | 窗口: {len(train_dates)} 天 | 预测日期: {first_date}~{last_date} ({len(predict_dates)} 天) | {dev_str}", flush=True)
    return step_idx, codes, preds, trues, dates, x_list


def main():
    print("TFVF 滚动训练启动中...", flush=True)
    parser = argparse.ArgumentParser(description="TFVF 滚动训练与预测")
    parser.add_argument("--data-dir", type=str, default=None, help="数据目录")
    parser.add_argument("--universe", type=str, default=None, help="universe: csi800|csi300|csi500|csi1000（默认 csi800，读 ALPHA_UNIVERSE）。决定预测附加字段合并用的行情 csv 与指数路径")
    parser.add_argument("--data-csv", type=str, default=None, help="行情 CSV 路径（合并预测附加字段用）；默认按 universe 解析 jq csv")
    parser.add_argument("--window", type=int, default=250, help="滚动窗口长度（交易日数）")
    parser.add_argument("--retrain-freq", type=int, default=5, help="每 N 天重训一次")
    parser.add_argument("--predict-days", type=int, default=5, help="每次重训后预测未来 N 天")
    parser.add_argument("--expanding-window", action="store_true", help="扩展窗口（起始点固定）")
    parser.add_argument("--predict-only", action="store_true", help="仅预测模式：只在测试集上滚动，跳过训练集阶段")
    parser.add_argument("--monthly", action="store_true", help="输出分月评测指标")
    parser.add_argument("--workers", type=int, default=1, help="并行 worker 数（需多 GPU 时有效，单 GPU 建议 1）")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader 的 num_workers，用于加速数据加载")
    parser.add_argument("--epochs", type=int, default=1, help="每个滚动窗口的训练轮数")
    parser.add_argument("--val-days", type=int, default=20, help="验证集天数（取训练窗口最后 N 天），用于多 epoch 时选夏普最优模型")
    parser.add_argument("--cpu", action="store_true", help="强制使用 CPU，忽略 GPU")
    args = parser.parse_args()

    set_seed(42)
    universe = getattr(args, "universe", None) or os.environ.get("ALPHA_UNIVERSE", "csi800").strip().lower()
    os.environ["ALPHA_UNIVERSE"] = universe
    data_dir = args.data_dir or os.path.join(_BASE_DIR, "data", "data_train")
    window = args.window
    retrain_freq = args.retrain_freq
    predict_days = args.predict_days
    expanding = args.expanding_window
    predict_only = getattr(args, "predict_only", False)

    if not os.path.isdir(data_dir):
        print(f"错误: 数据目录不存在 {data_dir}")
        print("请先运行 data_prep_tfvf.py 生成数据")
        return

    date_list = json.load(open(os.path.join(data_dir, "date_pd_list.json")))
    date_counts = Counter(date_list)
    unique_dates = sorted(date_counts.keys())

    split_info_path = os.path.join(data_dir, "split_info.json")
    use_test_rolling = False
    train_dates_all = []
    test_dates_all = []

    if os.path.exists(split_info_path):
        split_info = json.load(open(split_info_path))
        train_dates_all = sorted(split_info.get("train_dates", []))
        test_dates_all = sorted(split_info.get("test_dates", []))
        if train_dates_all and test_dates_all:
            use_test_rolling = True
            if len(train_dates_all) < window:
                print(f"错误: 训练集仅 {len(train_dates_all)} 天，需要至少 {window} 天作为初始窗口")
                return
            print(f"  使用 split_info: 训练 {len(train_dates_all)} 天, 测试 {len(test_dates_all)} 天")
            if predict_only:
                print(f"  predict_only: 仅在测试集上滚动")
            else:
                print(f"  阶段1: 从训练集最早日期 {train_dates_all[0]} 开始滚动训练集")
                print(f"  阶段2: 训练集结束后在测试集上滚动")
        else:
            print(f"  未找到有效 train/test 划分，将在全量数据上滚动")

    if not use_test_rolling and len(unique_dates) < window + predict_days:
        print(f"错误: 数据仅 {len(unique_dates)} 天，需要至少 {window + predict_days} 天")
        return

    with open(os.path.join(data_dir, "mapping.json"), "r") as f:
        mapping = json.load(f)
    mapping_inv = {int(v): k for k, v in mapping.items()}

    with open(os.path.join(data_dir, "input_dim.json"), "r") as f:
        input_dim = json.load(f)["input_dim"]

    use_cpu = getattr(args, "cpu", False)
    device = torch.device("cpu" if use_cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    n_gpus = 0 if use_cpu else (torch.cuda.device_count() if torch.cuda.is_available() else 0)
    num_workers_dl = getattr(args, "num_workers", 0) or 0
    workers_arg = getattr(args, "workers", 1) or 1
    # 多 GPU 时并行；无 GPU 时也可多进程跑 CPU
    use_parallel = workers_arg > 1 and (n_gpus >= workers_arg or n_gpus == 0)

    if use_parallel:
        model = None
        rankloss = None
    else:
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
        model = TF_VFModel(input_dim=input_dim, d_model=32, n_heads=1, ff_dim=32)
        rankloss = RankLoss(temperature=1.0, mse_weight=1.0)
        model = model.to(device)

    all_code = []
    all_ratio_pred = []
    all_ratio_true = []
    all_date = []
    all_x_list = []

    n_steps = 0
    t_start = 0

    print("=" * 60)
    print("TFVF 滚动训练与预测")
    epochs_arg = getattr(args, "epochs", 1)
    val_days_arg = getattr(args, "val_days", 20)
    print(f"  窗口: {window} 天 | 重训间隔: {retrain_freq} 天 | 每次预测: {predict_days} 天 | 每窗口训练: {epochs_arg} epoch(s)" + (f" | 验证: 最后{val_days_arg}天" if epochs_arg > 1 else ""))
    print(f"  模式: {'扩展窗口' if expanding else '滚动窗口'}")
    if use_parallel:
        par_desc = f"{workers_arg} CPU" if use_cpu or n_gpus == 0 else f"{workers_arg} GPU"
        print(f"  并行: {workers_arg} workers ({par_desc})")
    elif num_workers_dl > 0:
        print(f"  DataLoader num_workers: {num_workers_dl}")
    if use_test_rolling:
        if predict_only:
            print(f"  仅在测试集上滚动")
        else:
            print(f"  两阶段滚动: 训练集({train_dates_all[0]}起) → 测试集")
    print("=" * 60)

    if use_test_rolling:
        step_list = []
        if not predict_only:
            # 阶段1：从训练集最早日期开始滚动，覆盖整个训练集
            t_start = 0
            while t_start + window + predict_days <= len(train_dates_all):
                if expanding:
                    train_dates = train_dates_all[: t_start + window]
                else:
                    train_dates = train_dates_all[t_start : t_start + window]
                predict_dates = train_dates_all[t_start + window : t_start + window + predict_days]
                if len(predict_dates) == 0:
                    break
                step_list.append((train_dates, predict_dates))
                t_start += retrain_freq

        # 阶段2：训练集结束后（或 predict_only 时直接）在测试集上滚动
        k = 0
        while k * retrain_freq + predict_days <= len(test_dates_all):
            predict_start = k * retrain_freq
            predict_dates = test_dates_all[predict_start : predict_start + predict_days]
            history = train_dates_all + test_dates_all[:predict_start]
            train_dates = history[-window:] if len(history) >= window else history
            if len(train_dates) < 2:
                k += 1
                continue
            step_list.append((train_dates, predict_dates))
            k += 1
    else:
        # 全量数据上滚动
        step_list = []
        while t_start + window + predict_days <= len(unique_dates):
            if expanding:
                train_dates = unique_dates[: t_start + window]
            else:
                train_dates = unique_dates[t_start : t_start + window]
            predict_dates = unique_dates[t_start + window : t_start + window + predict_days]
            if len(predict_dates) == 0:
                break
            step_list.append((train_dates, predict_dates))
            t_start += retrain_freq

    if use_parallel:
        # 多进程并行：每个 worker 使用独立 GPU
        print(f"  提交 {len(step_list)} 个任务到 {workers_arg} 个 worker...", flush=True)
        task_args = []
        for step_idx, (train_dates, predict_dates) in enumerate(step_list):
            device_id = step_idx % workers_arg if n_gpus > 0 else None
            task_args.append((
                step_idx,
                train_dates,
                predict_dates,
                data_dir,
                date_list,
                dict(date_counts),
                mapping_inv,
                input_dim,
                _BASE_DIR,
                device_id,
                num_workers_dl,
                getattr(args, "epochs", 1),
                getattr(args, "val_days", 20),
            ))

        mp_context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers_arg, mp_context=mp_context) as executor:
            futures = {executor.submit(_run_one_window, a): a[0] for a in task_args}
            results = {}
            done = 0
            for fut in as_completed(futures):
                step_idx = futures[fut]
                try:
                    step_idx, codes, preds, trues, dates, x_list = fut.result()
                    results[step_idx] = (codes, preds, trues, dates, x_list)
                    done += 1
                    print(f"  进度: {done}/{len(step_list)} 个窗口已完成", flush=True)
                except Exception as e:
                    print(f"  步骤 {step_idx + 1} 失败: {e}", flush=True)
                    raise

        for step_idx in sorted(results.keys()):
            codes, preds, trues, dates, x_list = results[step_idx]
            all_code.extend(codes)
            all_ratio_pred.extend(preds)
            all_ratio_true.extend(trues)
            all_date.extend(dates)
            all_x_list.extend(x_list)
            n_steps += 1
            train_dates, predict_dates = step_list[step_idx]
            first_date = predict_dates[0] if predict_dates else ""
            last_date = predict_dates[-1] if predict_dates else ""
            print(f"  步骤 {n_steps}: 训练 {len(train_dates)} 天 -> 预测 {first_date} ~ {last_date} ({len(predict_dates)} 天)")
    else:
        # 单进程顺序执行
        for train_dates, predict_dates in step_list:
            train_ds = RollingTFVFDataset(data_dir, date_list, train_dates)
            test_ds = RollingTFVFDataset(data_dir, date_list, predict_dates)

            train_loader = DataLoader(
                train_ds,
                batch_size=15,
                shuffle=False,
                collate_fn=_collate_concat_days,
                pin_memory=torch.cuda.is_available(),
                num_workers=num_workers_dl,
            )
            test_loader = DataLoader(
                test_ds,
                batch_size=15,
                shuffle=False,
                collate_fn=_collate_concat_days,
                pin_memory=torch.cuda.is_available(),
                num_workers=num_workers_dl,
            )

            if len(train_ds) == 0 or len(test_ds) == 0:
                continue

            n_steps += 1
            train_start = train_dates[0] if train_dates else ""
            train_end = train_dates[-1] if train_dates else ""
            pred_start = predict_dates[0] if predict_dates else ""
            pred_end = predict_dates[-1] if predict_dates else ""
            print(f"  [步骤 {n_steps}] 开始训练 | 当前日期: {train_start}~{train_end} | 窗口: {len(train_dates)} 天 | 预测: {pred_start}~{pred_end}", flush=True)

            model.apply(weights_init)
            optimizer = torch.optim.Adam(
                model.parameters(), lr=1e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-5
            )

            ckpt_path = os.path.join(_BASE_DIR, "models_tfvf", "rolling_best.pth")
            os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)

            train_one_window(
                model, rankloss, optimizer,
                train_loader, train_dates, date_counts, device, ckpt_path,
                epochs=getattr(args, "epochs", 1),
                val_days=getattr(args, "val_days", 20),
                data_dir=data_dir,
                date_list=date_list,
                mapping_inv=mapping_inv,
            )

            model.eval()

            codes, preds, trues, dates, x_list = predict_and_collect(
                model, test_loader, predict_dates, date_counts, mapping_inv, device
            )

            all_code.extend(codes)
            all_ratio_pred.extend(preds)
            all_ratio_true.extend(trues)
            all_date.extend(dates)
            all_x_list.extend(x_list)

            first_date = predict_dates[0] if predict_dates else ""
            last_date = predict_dates[-1] if predict_dates else ""
            print(f"  [步骤 {n_steps}] 训练完毕 | 窗口: {len(train_dates)} 天 | 预测日期: {first_date}~{last_date} ({len(predict_dates)} 天)", flush=True)

    if not all_code:
        print("未产生任何预测，请检查数据与参数")
        return

    df_pred = pd.DataFrame({
        "code": all_code,
        "ratio_pred": all_ratio_pred,
        "ratio_true": all_ratio_true,
        "date": all_date,
        "_idx": range(len(all_code)),
    })

    df_pred = (
        df_pred.sort_values(["date", "ratio_pred"], ascending=[True, False])
        .groupby("date", as_index=False)
        .head(5)
    )
    df_pred = df_pred.reset_index(drop=True)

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
            df_pred[f"alpha_{j}"] = [float(all_x_list[int(row["_idx"])][0, feat_idx]) for _, row in df_pred.iterrows()]
    else:
        for j in range(6):
            df_pred[f"alpha_{j}"] = np.nan
    df_pred = df_pred.drop(columns=["_idx"], errors="ignore")

    unique_dates_str = sorted(set(str(d)[:10] for d in date_list))
    date_to_note = {}
    for i, d in enumerate(unique_dates_str):
        if i + 1 < len(unique_dates_str):
            next_d = unique_dates_str[i + 1]
            gap = (pd.Timestamp(next_d) - pd.Timestamp(d)).days
            date_to_note[d] = "跨假期" if gap > 3 else ""
        else:
            date_to_note[d] = "最后一天"
    df_pred["备注"] = df_pred["date"].apply(lambda x: date_to_note.get(str(x)[:10], ""))

    stime = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(_BASE_DIR, "data", f"tfvf_rolling_pred_{stime}.csv")
    col_order = ["date", "代码", "股票名称", "ratio_pred", "ratio_true", "备注", "行业类型", "开盘价(元)", "收盘价(元)", "总市值(万元)", "成交量(万股)", "指数涨跌幅"] + [f"alpha_{j}" for j in range(6)] + ["营业收入", "总资产"]
    col_order = [c for c in col_order if c in df_pred.columns]
    df_pred[[c for c in col_order if c in df_pred.columns]].to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\n预测结果已保存: {out_path}")

    if len(df_pred) >= 2:
        df_pred["dt"] = pd.to_datetime(df_pred["date"])
        df_pred["_date_str"] = df_pred["dt"].dt.strftime("%Y-%m-%d")
        train_dates_set = set(str(d)[:10] for d in train_dates_all) if train_dates_all else set()
        test_dates_set = set(str(d)[:10] for d in test_dates_all) if test_dates_all else set()

        if train_dates_set and test_dates_set:
            df_train = df_pred[df_pred["_date_str"].isin(train_dates_set)]
            df_test = df_pred[df_pred["_date_str"].isin(test_dates_set)]
            _compute_metrics(df_train, "训练集")
            _compute_metrics(df_test, "测试集")
        elif train_dates_set:
            df_train = df_pred[df_pred["_date_str"].isin(train_dates_set)]
            _compute_metrics(df_train, "训练集")
        elif test_dates_set:
            df_test = df_pred[df_pred["_date_str"].isin(test_dates_set)]
            _compute_metrics(df_test, "测试集")
        else:
            _compute_metrics(df_pred, "全部")

        df_pred = df_pred.drop(columns=["_date_str"], errors="ignore")

        if args.monthly:
            daily_ret_all = df_pred.groupby("dt")["ratio_true"].mean()
            last_date = daily_ret_all.index.max()
            if last_date is not pd.NaT:
                daily_ret_all = daily_ret_all.drop(last_date, errors="ignore")
            daily_ret_all = daily_ret_all.dropna()
            if len(daily_ret_all) >= 1:
                if abs(daily_ret_all.mean()) > 0.5:
                    daily_ret_all = daily_ret_all / 100.0
                daily_ret_all.index = pd.to_datetime(daily_ret_all.index)
                months = daily_ret_all.index.to_period("M").astype(str)
                monthly_rows = []
                for month in sorted(months.unique()):
                    mask = months == month
                    ret = daily_ret_all[mask].copy()
                    if len(ret) < 1:
                        continue
                    n_m = len(ret)
                    tot_m = float(ret.sum())
                    mean_m = float(ret.mean())
                    std_m = float(ret.std()) if n_m > 1 else 1e-10
                    sharpe_m = (mean_m / std_m) if std_m > 0 else 0.0
                    cum_m = ret.cumsum()
                    dd_m = cum_m - cum_m.cummax()
                    max_dd_m = float((-dd_m).max()) if len(dd_m) else 0.0
                    monthly_rows.append({
                        "month": month,
                        "n_days": n_m,
                        "total_return": tot_m,
                        "mean_daily": mean_m,
                        "sharpe": sharpe_m,
                        "max_dd": max_dd_m,
                    })
                df_monthly = pd.DataFrame(monthly_rows)
                monthly_path = os.path.join(_BASE_DIR, "data", f"tfvf_rolling_monthly_{stime}.csv")
                df_monthly.to_csv(monthly_path, index=False, encoding="utf-8-sig")
                print(f"\n分月指标已保存: {monthly_path}")


if __name__ == "__main__":
    main()
