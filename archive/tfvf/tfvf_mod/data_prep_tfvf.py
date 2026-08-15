#!/usr/bin/env python3
"""
TFVF 模型数据准备脚本。

参考 factor_train_raw 的数据清洗逻辑：
- MAD 因子截断（按日横截面）
- 按日横截面归一化，std 下限
- 异常值处理
- 行业中性化、市值中性化
- 不可交易过滤（涨停/停牌）
- 缺失值处理

同时构建 5 日滞后特征以适配 TFVF Transformer 模型。

输出精简：仅保存训练所需的数据，不保存 mean_array、scale_array、close_tm、close_base 等用于反归一化的冗余数据。

用法:
  # 默认 universe=csi800（读 ALPHA_UNIVERSE 环境变量），自动解析 jq csv 与 Alphas191 目录
  python data_prep_tfvf.py --train-before 2026-01-01
  # 按年份划分训练/测试集

  # 指定 universe（csi800|csi300|csi500|csi1000）
  python data_prep_tfvf.py --universe csi500 --train-years 2020,2021,2022,2023,2024 --test-years 2025,2026

  python data_prep_tfvf.py ... --noise-mask   # 启用去噪（异常日权重 0.3）
  python data_prep_tfvf.py ... --alpha-list alpha192,alpha114,alpha046   # 指定加载的 alpha 因子
  python data_prep_tfvf.py ... --alpha-dir alphas/csi500/Alphas191/2025,alphas/csi500/Alphas191/2026  # 多年份因子目录
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
from multiprocessing import Pool
from functools import partial
from tqdm import tqdm
from itertools import chain

# 兼容项目根目录运行：tfvf_mod 嵌套在 archive/tfvf/tfvf_mod 下，
# factor_gen 在项目根 alpha_craft/，需上溯三级。向上查找含 factor_gen 的目录作为项目根。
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

try:
    from factor_gen.factor_calculate import load_and_prepare_data, compute_future_return
except ImportError:
    from factor_gen.factor_calculate import load_and_prepare_data, compute_future_return

try:
    from factor_gen.factor_train_raw import (
        load_alpha_values_from_csv,
        ALPHA_LOAD_FROM_CSV,
        _clip_X_by_mad,
        _filter_unbuyable,
        add_extra_factors,
    )
except ImportError:
    from factor_gen.factor_train_raw import (
        load_alpha_values_from_csv,
        ALPHA_LOAD_FROM_CSV,
        _clip_X_by_mad,
        _filter_unbuyable,
        add_extra_factors,
    )

try:
    from factor_gen.industry_neutralize import get_industry_for_df, neutralize_by_industry, neutralize_by_mcap_log
except ImportError:
    from industry_neutralize import get_industry_for_df, neutralize_by_industry, neutralize_by_mcap_log

try:
    from factor_gen.factor_predict import load_unbuyable_stocks
except ImportError:
    from factor_predict import load_unbuyable_stocks

try:
    from factor_gen.stock_data import stock_data_path
except ImportError:
    from stock_data import stock_data_path

try:
    from data_daily.jq_common import universe_factor_paths
except ImportError:
    from jq_common import universe_factor_paths

MAD_SCALE = 1.4826
# 按因子尺度调整 floor：小量级因子用更小 floor，与 factor_train_raw 一致
STD_FLOOR_MAX = 0.01  # 大因子上限
STD_FLOOR_MIN = 1e-12  # 避免除零
WINDOW_SIZES = 5


def add_noise_mask(df: pd.DataFrame) -> pd.DataFrame:
    """异常日 + 多周期一致掩码（来自 data_fusing_iFinD_noise）"""
    df = df.copy()
    df["vol20"] = df["ret"].rolling(5).std()
    df["ma20"] = df["close"].rolling(5).mean()
    df["ma60"] = df["close"].rolling(10).mean()
    df["ma120"] = df["close"].rolling(20).mean()
    df["hlr"] = (df["high"] - df["low"]) / df["open"].replace(0, np.nan)

    z = np.abs(df["ret"]) / df["vol20"].replace(0, np.nan)
    z = z.fillna(0)
    cond1 = z > 3.5

    vol_quantile = df["volume"].rolling(5).quantile(0.2)
    cond2 = df["volume"] < vol_quantile
    cond2 = cond2.fillna(False)

    hlr_threshold = 2 * df["vol20"]
    cond3 = df["hlr"] > hlr_threshold
    cond3 = cond3.fillna(False)

    trend20 = df["ma20"].diff() > 0
    trend60 = df["ma60"].diff() > 0
    trend120 = df["ma120"].diff() > 0
    cond4 = ~(trend20 == trend60) | ~(trend20 == trend120)
    cond4 = cond4.fillna(False)

    df["is_noisy"] = (cond1 & cond2 & cond3) | cond4
    df["is_noisy"] = df["is_noisy"].fillna(False)
    return df


def _neutralize_one_col(args):
    """对单列做行业+市值中性化"""
    col, values = args
    global _df_work_neutral
    _df_work_neutral["_val"] = values
    n1 = neutralize_by_industry(_df_work_neutral, "_val", "行业类型", "dt")
    _df_work_neutral["_val"] = n1.values
    n2 = neutralize_by_mcap_log(_df_work_neutral, "_val", "总市值(万元)", "dt")
    return col, n2.values


def _init_neutralize_worker(df_work):
    global _df_work_neutral
    _df_work_neutral = df_work


def _daily_cross_section_scale(X: pd.DataFrame, df_with_dt: pd.DataFrame, cols: list) -> pd.DataFrame:
    """按日横截面标准化，std 下限按因子尺度自适应（与 factor_train_raw 一致）"""
    if not cols or "dt" not in df_with_dt.columns:
        return X
    X = X.copy()
    work = df_with_dt[["dt"]].copy()
    for col in cols:
        if col not in X.columns:
            continue
        work[col] = X[col].values

    def scale_group(g):
        out = g.copy()
        for c in cols:
            if c not in g.columns:
                continue
            vals = g[c].astype(float).values
            mean_val = np.nanmean(vals)
            std_val = np.nanstd(vals)
            if std_val is None or not np.isfinite(std_val) or std_val < STD_FLOOR_MIN:
                std_val = 1.0
            else:
                # 自适应 floor: max(1e-12, min(0.01, std))，小量级因子保留其 std 量级
                std_floor = max(STD_FLOOR_MIN, min(STD_FLOOR_MAX, std_val))
                std_val = max(std_val, std_floor)
            out[c] = (g[c].astype(float) - mean_val) / std_val
        return out

    scaled = work.groupby("dt", group_keys=False).apply(scale_group)
    for col in cols:
        if col in scaled.columns:
            X[col] = scaled[col].values
    return X


def process_single_stock(args):
    """处理单只股票：构建滞后特征、噪音掩码"""
    code, sub = args
    sub = sub.sort_values("dt").reset_index(drop=True)
    if len(sub) < WINDOW_SIZES + 1:
        return None

    # 收益率（用于噪音标识）
    sub["ret"] = sub["收盘价(元)"].pct_change()
    noise_df = pd.DataFrame({
        "ret": sub["ret"],
        "close": sub["收盘价(元)"],
        "high": sub["最高价(元)"],
        "low": sub["最低价(元)"],
        "open": sub["开盘价(元)"],
        "volume": sub["成交量(万股)"].fillna(0),
    })
    try:
        noise_df = add_noise_mask(noise_df)
        sub["is_noisy"] = noise_df["is_noisy"].values
    except Exception:
        sub["is_noisy"] = False

    return code, sub


def main():
    parser = argparse.ArgumentParser(description="TFVF 模型数据准备（参考 factor_train_raw 清洗 + 5 日滞后）")
    parser.add_argument("--data-csv", type=str, default=None, help="行情 CSV 路径；默认按 universe 解析 jq csv")
    parser.add_argument("--universe", type=str, default=None, help="universe: csi800|csi300|csi500|csi1000（默认 csi800，读 ALPHA_UNIVERSE）。决定默认 data-csv 与 alpha-dir")
    parser.add_argument("--alpha-dir", type=str, default=None, help="Alphas191 因子目录，逗号分隔可指定多年份")
    parser.add_argument("--alpha-year", type=int, default=None, help="Alphas191 因子年份，默认当前年份；--alpha-dir 优先")
    parser.add_argument("--alpha-list", type=str, default=None, help="指定加载的 alpha 因子，逗号分隔，如 alpha192,alpha114,alpha046；默认使用 factor_train_raw.ALPHA_LOAD_FROM_CSV")
    parser.add_argument("--output-dir", type=str, default=None, help="输出目录，默认 data/data_train")
    parser.add_argument("--train-before", type=str, default=None, help="训练截止日期（与 train-years 同时用时取交集）")
    parser.add_argument("--train-years", type=str, default=None, help="训练集年份，逗号分隔，如 2020,2021,2022,2023,2024")
    parser.add_argument("--test-years", type=str, default=None, help="测试集年份，逗号分隔，如 2025。与 train-years 一起指定时按年份划分")
    parser.add_argument("--no-mad", action="store_true", help="禁用 MAD 截断")
    parser.add_argument("--mad-k", type=float, default=3.0, help="MAD 截断系数")
    parser.add_argument("--noise-mask", action="store_true", help="启用噪音掩码（异常日权重 0.3），默认不带去噪")
    parser.add_argument("--no-neutralize", action="store_true", help="跳过高耗时的行业/市值中性化（用于快速测试）")
    parser.add_argument("--workers", type=int, default=4, help="并行进程数")
    parser.add_argument("--limit", type=int, default=None, help="限制交易日数（用于测试，如 --limit 60）")
    args = parser.parse_args()

    base_dir = _BASE_DIR
    universe = (args.universe or os.environ.get("ALPHA_UNIVERSE", "csi800")).strip().lower()
    # 与 --universe 一致的值写入环境变量，让 industry_neutralize / stock_data_path 等下游解析器读到同一 universe
    os.environ["ALPHA_UNIVERSE"] = universe
    data_csv = args.data_csv or stock_data_path(universe=universe)
    import datetime as _dt
    alpha_year = args.alpha_year or _dt.date.today().year
    alpha_dir = args.alpha_dir or universe_factor_paths(universe, year=alpha_year)["alpha_dir"]
    output_dir = args.output_dir or os.path.join(base_dir, "data", "data_train")
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print(f"TFVF 数据准备（factor_train_raw 清洗 + 5 日滞后）  universe={universe}")
    print("=" * 60)
    print(f"  data_csv: {data_csv}")
    print(f"  alpha_dir: {alpha_dir}")

    # 1. 加载数据
    print("\n[1/8] 加载数据...")
    df_full = load_and_prepare_data(data_csv)
    df_full = df_full.sort_values(["代码", "dt"])
    df_full["future_return"] = compute_future_return(df_full)
    print(f"  全量数据: {len(df_full)} 行")

    # 日期筛选
    if args.train_before:
        df_full = df_full[df_full["dt"] < pd.Timestamp(args.train_before)]
    train_years = [int(y.strip()) for y in (args.train_years or "").split(",") if y.strip()]
    test_years = [int(y.strip()) for y in (args.test_years or "").split(",") if y.strip()]
    if train_years or test_years:
        years = list(set(train_years) | set(test_years))
        df_full = df_full[pd.to_datetime(df_full["dt"]).dt.year.isin(years)]
        print(f"  训练年份: {train_years or '未指定'}, 测试年份: {test_years or '未指定'}")
    dates_all = sorted(df_full["dt"].dropna().unique())
    if args.limit:
        dates_all = dates_all[: args.limit]
        df_full = df_full[df_full["dt"].isin(dates_all)]
        print(f"  限制为前 {args.limit} 个交易日")
    print(f"  筛选后: {len(df_full)} 行, {len(dates_all)} 个交易日")

    # 2. 加载 Alpha 因子（与 factor_train_raw 一致：只加载指定的 alpha 因子）
    alpha_names = (
        [x.strip() for x in args.alpha_list.split(",") if x.strip()]
        if args.alpha_list
        else ALPHA_LOAD_FROM_CSV
    )
    print(f"\n[2/8] 从 {alpha_dir} 加载 {len(alpha_names)} 个指定因子...")
    # alpha_dir 支持逗号分隔的多年份目录（如 alphas/Alphas191/2025,alphas/Alphas191/2026）
    _alpha_dirs = [d.strip() for d in alpha_dir.split(",") if d.strip()] if isinstance(alpha_dir, str) else [alpha_dir]
    for d in _alpha_dirs:
        if not os.path.isdir(d):
            raise FileNotFoundError(f"因子目录不存在: {d}")
    X_full, valid_exprs = load_alpha_values_from_csv(_alpha_dirs, alpha_names, df_full)
    if not valid_exprs:
        raise ValueError("无有效因子")
    cols = [f"alpha_{i}" for i, _ in valid_exprs]
    X_full = X_full[cols].replace([np.inf, -np.inf], np.nan).fillna(0)
    X_full = X_full.clip(-1e10, 1e10)
    print(f"  加载 {len(valid_exprs)} 个因子")

    # 3. 不可交易过滤
    print("\n[3/8] 不可交易过滤...")
    unbuyable_map = load_unbuyable_stocks(data_csv, dates_all)
    if unbuyable_map:
        n_before = len(df_full)
        df_full = _filter_unbuyable(df_full, unbuyable_map)
        # 同步裁剪 X_full，保持与 df_full 索引一致
        common_idx = X_full.index.intersection(df_full.index)
        X_full = X_full.loc[common_idx]
        print(f"  剔除涨停/停牌: {n_before - len(df_full)} 条")
    else:
        print("  无涨停/停牌数据，跳过")

    # 4. MAD 截断
    if not args.no_mad:
        print(f"\n[4/8] MAD 异常值截断 (k={args.mad_k})...")
        X_full = _clip_X_by_mad(X_full, df_full, cols, k=args.mad_k)
    else:
        print("\n[4/8] MAD 截断: 已禁用")

    # 5. 行业 + 市值中性化
    if not args.no_neutralize:
        print("\n[5/8] 行业 + 市值中性化...")
        df_work = df_full[["dt", "代码"]].copy()
        df_work["行业类型"] = get_industry_for_df(df_work, base_dir, verbose=False)
        df_work["总市值(万元)"] = pd.to_numeric(df_full["总市值(万元)"], errors="coerce").fillna(0).values if "总市值(万元)" in df_full.columns else 0.0
        n_workers = min(args.workers, len(cols), os.cpu_count() or 4)
        if n_workers <= 1:
            for col in cols:
                df_work["_val"] = X_full[col].values
                n1 = neutralize_by_industry(df_work, "_val", "行业类型", "dt")
                df_work["_val"] = n1.values
                n2 = neutralize_by_mcap_log(df_work, "_val", "总市值(万元)", "dt")
                X_full[col] = n2.values
        else:
            tasks = [(col, X_full[col].values.copy()) for col in cols]
            with Pool(processes=n_workers, initializer=_init_neutralize_worker, initargs=(df_work,)) as pool:
                results = pool.map(_neutralize_one_col, tasks)
            for col, values in results:
                X_full[col] = values
    else:
        print("\n[5/8] 行业 + 市值中性化: 已跳过 (--no-neutralize)")

    # 6. 加入额外因子
    print("\n[6/8] 加入额外因子...")
    X_full, valid_exprs = add_extra_factors(df_full, X_full, valid_exprs, base_dir)
    cols = [c for c in X_full.columns if c.startswith("alpha_")]
    if not args.no_mad:
        name_to_col = {name: f"alpha_{idx}" for idx, name in valid_exprs}
        mad_cols = [name_to_col.get(n) for n in ("净利润", "营业收入", "净资产") if name_to_col.get(n) and name_to_col.get(n) in X_full.columns]
        if mad_cols:
            X_full = _clip_X_by_mad(X_full, df_full, mad_cols, k=args.mad_k)

    # 7. 按日横截面标准化
    print("\n[7/8] 按日横截面标准化 (std 下限自适应 {}-{})...".format(STD_FLOOR_MIN, STD_FLOOR_MAX))
    X_full = _daily_cross_section_scale(X_full, df_full, cols)
    X_full = X_full.fillna(0).replace([np.inf, -np.inf], 0)

    # 合并到 df
    df_full = df_full.copy()
    for col in cols:
        df_full[col] = X_full[col].values

    # 构建交易特征列（与 data_fusing 一致）
    trade_cols = []
    if "开盘价(元)" in df_full.columns:
        df_full["openPrice"] = pd.to_numeric(df_full["开盘价(元)"], errors="coerce").fillna(0)
        trade_cols.append("openPrice")
    if "最高价(元)" in df_full.columns:
        df_full["highestPrice"] = pd.to_numeric(df_full["最高价(元)"], errors="coerce").fillna(0)
        trade_cols.append("highestPrice")
    if "最低价(元)" in df_full.columns:
        df_full["lowestPrice"] = pd.to_numeric(df_full["最低价(元)"], errors="coerce").fillna(0)
        trade_cols.append("lowestPrice")
    if "收盘价(元)" in df_full.columns:
        df_full["closePrice"] = pd.to_numeric(df_full["收盘价(元)"], errors="coerce").fillna(0)
        trade_cols.append("closePrice")
    if "前收盘价(元)" in df_full.columns:
        df_full["preClosePrice"] = pd.to_numeric(df_full["前收盘价(元)"], errors="coerce").fillna(df_full["closePrice"])
    else:
        df_full["preClosePrice"] = df_full["closePrice"]
    df_full["S_DQ_CHANGE"] = df_full["closePrice"] - df_full["preClosePrice"]
    trade_cols.append("S_DQ_CHANGE")
    for c, src in [
        ("chgPct", "涨跌幅(%)"),
        ("turnoverVol", "成交量(万股)"),
        ("turnoverValue", "成交金额(万元)"),
        ("turnoverRate", "换手率(%)"),
        ("marketValue", "总市值(万元)"),
        ("marketGainRate", "PE市盈率"),
        ("marketRevene", "净利润"),
        ("marketIncome", "营业收入"),
        ("marketProverty", "净资产"),
        ("marketPure", "市净率"),
        ("marketPureReturn", "净资产收益"),
        ("marketPureDebet", "资产负债率"),
        ("marketPureChg", "总资产周转"),
        ("marketRevenRate", "销售毛利率"),
    ]:
        if src in df_full.columns:
            df_full[c] = pd.to_numeric(df_full[src], errors="coerce").fillna(0)
            trade_cols.append(c)

    # 对交易列按日横截面标准化（std 下限按因子尺度自适应，与 factor_train_raw 一致）
    for col in trade_cols:
        if col not in df_full.columns:
            continue
        gb = df_full.groupby("dt")[col]
        mean_s = gb.transform("mean")
        raw_std = gb.transform("std").replace(0, 1).replace(np.nan, 1)
        std_floor = np.maximum(STD_FLOOR_MIN, np.minimum(STD_FLOOR_MAX, raw_std.values))
        std_s = pd.Series(np.maximum(raw_std.values, std_floor), index=raw_std.index)
        df_full[col] = ((df_full[col] - mean_s) / std_s).fillna(0)

    # 股票代码映射
    codes_unique = df_full["代码"].astype(str).drop_duplicates().reset_index(drop=True)
    mapping = {str(c): i for i, c in enumerate(codes_unique)}
    df_full["col_idx"] = df_full["代码"].astype(str).map(mapping)

    # 8. 按股票构建滞后 + 噪音
    print("\n[8/8] 构建 5 日滞后特征...")
    grp = df_full.groupby("代码")
    stock_args = [(code, sub) for code, sub in grp]
    results = []
    for stock_arg in tqdm(stock_args, desc="处理股票"):
        r = process_single_stock(stock_arg)
        if r is not None:
            results.append(r)

    # 合并
    df_stocks = pd.concat([sub for _, sub in results], ignore_index=True)
    df_stocks = df_stocks.sort_values(["dt", "代码"]).reset_index(drop=True)

    # 构建滞后特征（按股票 shift，前 w 行用首行填充）
    roll_cols = [c for c in (trade_cols + cols) if c in df_stocks.columns]
    F = len(roll_cols)
    grp = df_stocks.groupby("代码")
    lag_frames = []
    for w in range(WINDOW_SIZES):
        shifted = grp[roll_cols].shift(w)
        first_per_group = grp[roll_cols].transform("first")
        shifted = shifted.fillna(first_per_group)
        shifted = shifted.rename(columns=lambda c: f"{c}_lag{w}")
        lag_frames.append(shifted)
    df_stocks = pd.concat([df_stocks] + lag_frames, axis=1)

    # 构建 (N, 5, F) 特征数组
    arr_list = []
    for w in range(WINDOW_SIZES):
        cols_w = [f"{c}_lag{w}" for c in roll_cols]
        arr_list.append(df_stocks[cols_w].values)
    tmp_data_np = np.stack(arr_list, axis=1)  # (N, 5, F)

    # 标签
    label_np = df_stocks["future_return"].fillna(0).values[:, np.newaxis]
    code_np = df_stocks["col_idx"].values[:, np.newaxis]
    is_noisy = df_stocks["is_noisy"].values
    w_np = np.where(is_noisy, 0.3, 1.0).astype(np.float32)[:, np.newaxis]
    if not args.noise_mask:
        w_np = np.ones_like(w_np)

    # 日期列表（与样本一一对应）
    date_str_list = pd.to_datetime(df_stocks["dt"]).dt.strftime("%Y-%m-%d").tolist()

    # 填充 inf/nan
    tmp_data_np = np.nan_to_num(tmp_data_np, nan=0, posinf=0, neginf=0)

    input_dim = tmp_data_np.shape[2]
    print(f"\n  特征维度: (N={len(tmp_data_np)}, T=5, F={input_dim})")

    # 保存
    mapping_path = os.path.join(output_dir, "mapping.json")
    with open(mapping_path, "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)
    print(f"  保存 mapping: {mapping_path}")

    np.save(os.path.join(output_dir, "trade_data.npy"), tmp_data_np.astype(np.float32))
    np.save(os.path.join(output_dir, "label.npy"), label_np.astype(np.float32))
    np.save(os.path.join(output_dir, "codelist.npy"), code_np.astype(np.int32))
    np.save(os.path.join(output_dir, "w.npy"), w_np.astype(np.float32))

    with open(os.path.join(output_dir, "date_pd_list.json"), "w", encoding="utf-8") as f:
        json.dump(date_str_list, f, ensure_ascii=False)

    # 按年份划分训练/测试集
    unique_dates_str = sorted(set(date_str_list))
    train_dates = [d for d in unique_dates_str if pd.Timestamp(d).year in train_years] if train_years else []
    test_dates = [d for d in unique_dates_str if pd.Timestamp(d).year in test_years] if test_years else []
    if train_dates or test_dates:
        split_info = {"train_dates": train_dates, "test_dates": test_dates}
        with open(os.path.join(output_dir, "split_info.json"), "w", encoding="utf-8") as f:
            json.dump(split_info, f, ensure_ascii=False, indent=2)
        print(f"  保存 split_info.json: 训练 {len(train_dates)} 天, 测试 {len(test_dates)} 天")

    with open(os.path.join(output_dir, "input_dim.json"), "w", encoding="utf-8") as f:
        json.dump({"input_dim": input_dim}, f)
    with open(os.path.join(output_dir, "roll_cols.json"), "w", encoding="utf-8") as f:
        json.dump(roll_cols, f, ensure_ascii=False)

    print(f"\n  保存到 {output_dir}:")
    print(f"    trade_data.npy: {tmp_data_np.shape}")
    print(f"    label.npy: {label_np.shape}")
    print(f"    codelist.npy, w.npy, date_pd_list.json")
    print("\n完成（未保存 mean_array/scale_array/close_tm/close_base，训练仅需 trade_data、label、codelist、w、date）")


if __name__ == "__main__":
    main()
