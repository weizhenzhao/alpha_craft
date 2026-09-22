#!/usr/bin/env python3
"""
增量计算 Alphas191 因子：仅加载最近 250 天数据，计算最新一天（或补齐缺口日）的因子值并追加到现有 CSV。
相比 run_alphas191 全量计算，大幅减少数据加载与计算时间。

缺口日补齐（防呆，2026-09 引入）：
  停跑 N 天后重启时，行情 panel 已连续但 alpha CSV 中间缺 N-1 天。
  默认行为：对比「行情 panel 交易日」与「alpha CSV 已有日期」，把 (最后已有日, 最新行情日]
  之间的缺口按时间顺序逐日补算（每天一轮 250 天窗口）。可用 --no-fill-gap 关闭。

用法:
  python -m factor_gen.run_alphas191_incremental
  python -m factor_gen.run_alphas191_incremental --out-dir alphas/Alphas191/2026
  python -m factor_gen.run_alphas191_incremental --alpha alpha001,alpha002 --workers 8
  python -m factor_gen.run_alphas191_incremental --target-date 2026-02-28  # 指定目标日期
  python -m factor_gen.run_alphas191_incremental --no-fill-gap            # 只算最新一天，不补缺口

  python3 run_alphas191_incremental.py --workers 16 --alpha alpha192,alpha114,alpha140,alpha046,alpha163,alpha171,alpha184,alpha041,alpha048,alpha026,alpha121,alpha168,alpha196,alpha111,alpha012,alpha008,alpha099,alpha025,alpha042,alpha166,alpha142,alpha120,alpha037,alpha001,alpha054,alpha061,alpha185,alpha098,alpha002,alpha156,alpha004,alpha062,alpha006,alpha183,alpha035,alpha072,alpha038,alpha108,alpha086,alpha039,alpha033,alpha007,alpha170,alpha165,alpha005,alpha032,alpha164,alpha016,alpha091,alpha015,alpha064,alpha144,alpha087,alpha136,alpha113,alpha182,alpha154,alpha103,alpha125,alpha157,alpha105,alpha056,alpha073,alpha104,alpha130,alpha191,alpha123,alpha092,alpha181,alpha148,alpha141,alpha085,alpha077,alpha127,alpha115,alpha013,alpha076,alpha129,alpha186,alpha119,alpha101,alpha107,alpha180,alpha068,alpha169,alpha028,alpha151,alpha152,alpha179,alpha060,alpha146,alpha044,alpha074,alpha084,alpha155,alpha058,alpha094,alpha135,alpha131,alpha075,alpha132,alpha036,alpha177,alpha134,alpha116,alpha122,alpha010,alpha145,alpha176,alpha188,alpha069,alpha011,alpha021,alpha162,alpha043,alpha045,alpha200,alpha178,alpha022,alpha109,alpha198,alpha117,alpha159,alpha158,alpha124,alpha205

"""

import os
import sys
import argparse
import traceback
import time
import pickle
import tempfile
import pandas as pd
import numpy as np
from multiprocessing import Pool

from index_data import index_data_path, load_index_benchmark_df
from stock_data import stock_data_path

try:
    from jq_common import universe_factor_paths
except ImportError:
    universe_factor_paths = None


def _resolve_universe(args) -> str:
    import os
    return getattr(args, "universe", None) or os.environ.get("ALPHA_UNIVERSE", "csi800")


def alphas_from_cache(universe: str) -> list[str]:
    """读因子缓存 alpha_expressions.json，返回实际入模的 alphaXXX 列名。

    盘后流水线必须用这份列表，而不是 daily_pipeline 里写死的 125 个——
    缓存多出来的列（如 alpha001）漏算一天，factor_cache_update 就会拒写。
    """
    import json
    import re
    fp = universe_factor_paths(universe) if universe_factor_paths else None
    if fp:
        cache_dir = fp["cache_dir"]
    elif universe == "csi800":
        cache_dir = os.path.join(BASE_DIR, "factor_cache")
    else:
        cache_dir = os.path.join(BASE_DIR, f"factor_cache_{universe}")
    path = os.path.join(cache_dir, "alpha_expressions.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"未找到 {path}，无法按缓存列选因子（先跑 factor_train_raw）")
    with open(path, encoding="utf-8") as f:
        xs = json.load(f)
    names = [str(x.get("expression", "")) for x in xs]
    names = [n for n in names if re.match(r"^alpha\d+$", n, re.I)]
    if not names:
        raise ValueError(f"{path} 里没有 alphaXXX 列")
    return names

try:
    from csv_append_utils import append_row_to_csv_incremental
except ImportError:
    from factor_gen.csv_append_utils import append_row_to_csv_incremental

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALPHA_OLD = os.path.join(BASE_DIR, 'Alpha_old')
WINDOW_DAYS = 250  # 因子最长窗口（alpha025 等用 250 日）

if ALPHA_OLD not in sys.path:
    sys.path.insert(0, ALPHA_OLD)


def _import_alphas191():
    try:
        from alphas191 import Alphas191
        return Alphas191
    except ImportError:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "alphas191", os.path.join(ALPHA_OLD, "alphas191.py")
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules["alphas191"] = mod
        sys.path.insert(0, ALPHA_OLD)
        import alphas
        spec.loader.exec_module(mod)
        return mod.Alphas191


def prepare_stock_panel_last_n_days(
    stock_csv: str,
    index_excel: str,
    n_days: int = WINDOW_DAYS,
    target_date: str = None,
) -> tuple:
    """
    加载最近 n_days 个交易日的数据，返回 (panel, last_date)。
    target_date: 若指定，则加载以该日期为结尾的 n_days 数据；否则用数据中最晚日期。
    """
    stock_data = pd.read_csv(stock_csv, encoding='utf-8-sig', low_memory=False)
    if 'date' in stock_data.columns:
        stock_data = stock_data.drop(columns=['date'], errors='ignore')

    date_col = '时间' if '时间' in stock_data.columns else 'dt'
    stock_data[date_col] = pd.to_datetime(stock_data[date_col].astype(str).str[:10])

    target_df = load_index_benchmark_df(index_excel)
    target_df = target_df[target_df['开盘点位'].astype(str).str.strip() != ""]
    target_df = target_df.dropna(subset=['开盘点位'])
    target_df['交易日期'] = pd.to_datetime(
        target_df['交易日期'].astype(str).str[:10], errors='coerce'
    )

    # ① 取最近 n_days(250) 天交易日
    trading_dates = sorted(target_df['交易日期'].dropna().unique())
    if target_date:
        end_ts = pd.Timestamp(target_date)
        # 找 <= end_ts 的最后一个交易日
        candidates = [i for i, d in enumerate(trading_dates) if pd.Timestamp(d) <= end_ts]
        end_idx = candidates[-1] if candidates else 0
    else:
        end_idx = len(trading_dates) - 1
    start_idx = max(0, end_idx - n_days + 1)
    date_range = trading_dates[start_idx:end_idx + 1]
    start_dt = pd.Timestamp(date_range[0])
    end_dt = pd.Timestamp(date_range[-1])

    stock_data = stock_data[
        (stock_data[date_col] >= start_dt) &
        (stock_data[date_col] <= end_dt)
    ]
    target_df = target_df[
        (target_df['交易日期'] >= start_dt) &
        (target_df['交易日期'] <= end_dt)
    ]

    for col in ['开盘价(元)', '成交量(万股)', '换手率(%)']:
        if col in stock_data.columns:
            stock_data = stock_data[stock_data[col].astype(str).isin(['--', '-', '', 'nan']) == False]

    stock_data['openPrice'] = pd.to_numeric(stock_data['开盘价(元)'], errors='coerce')
    stock_data['closePrice'] = pd.to_numeric(stock_data['收盘价(元)'], errors='coerce')
    stock_data['highestPrice'] = pd.to_numeric(stock_data['最高价(元)'], errors='coerce')
    stock_data['lowestPrice'] = pd.to_numeric(stock_data['最低价(元)'], errors='coerce')
    stock_data['volume'] = pd.to_numeric(stock_data['成交量(万股)'], errors='coerce')
    stock_data['amount'] = pd.to_numeric(stock_data['成交金额(万元)'], errors='coerce')
    stock_data['avgPrice'] = pd.to_numeric(stock_data['均价(元)'], errors='coerce') if '均价(元)' in stock_data.columns else np.nan
    stock_data['pctChg'] = pd.to_numeric(
        stock_data['涨跌幅(%)'].astype(str).str.replace('%', '', regex=False).str.replace(',', ''),
        errors='coerce'
    ) / 100
    stock_data['turnover'] = pd.to_numeric(
        stock_data['换手率(%)'].astype(str).str.replace('%', '', regex=False).str.replace(',', ''),
        errors='coerce'
    ) / 100

    for c in ['开盘点位', '收盘价', '最高点位', '最低点位']:
        if c in target_df.columns:
            target_df[c] = target_df[c].astype(str).str.replace(',', '').str.replace(' ', '')
            target_df[c] = pd.to_numeric(target_df[c], errors='coerce')

    target_df = target_df.rename(columns={
        "交易日期": "benchmark_date",
        "开盘点位": "benchmark_open",
        "收盘价": "benchmark_close",
        "最高点位": "benchmark_high",
        "最低点位": "benchmark_low",
    })

    dfs = {code: grp for code, grp in stock_data.groupby("代码")}
    joined_list = []
    for df in dfs.values():
        df = df.merge(
            target_df[["benchmark_date", "benchmark_open", "benchmark_close", "benchmark_high", "benchmark_low"]],
            how="outer",
            left_on=date_col,
            right_on="benchmark_date",
        )
        joined_list.append(df)

    panel = pd.concat(joined_list, ignore_index=True)
    panel = panel.rename(columns={
        date_col: "date",
        "openPrice": "open",
        "closePrice": "close",
        "highestPrice": "high",
        "lowestPrice": "low",
        "volume": "volume",
        "amount": "amount",
        "pctChg": "pctChg",
        "turnover": "turnover",
    })
    if "date" not in panel.columns and "benchmark_date" in panel.columns:
        panel["date"] = panel["benchmark_date"]
    panel["asset"] = panel["代码"]
    panel["vwap"] = np.where(
        panel["avgPrice"].notna(), panel["avgPrice"],
        np.where(panel["volume"] > 0, panel["amount"] / panel["volume"], np.nan)
    )
    panel["turnover"] = panel["turnover"].fillna(0)

    panel = panel[["asset", "date", "open", "close", "high", "low", "volume", "amount", "vwap", "pctChg", "turnover", "benchmark_open", "benchmark_close"]]
    # ② 去重、pivot 成 date×asset
    panel = panel.drop_duplicates(subset=["date", "asset"])
    panel = panel[panel["asset"].notna()]

    result = panel.pivot(index="date", columns="asset")
    last_date = pd.Timestamp(date_range[-1])
    return result, last_date


def _worker_compute_alpha(args: tuple) -> tuple:
    """多进程 worker：计算 alpha 并返回最后一行（最新日期）"""
    method_name, temp_data_path = args
    try:
        t1 = time.time()
        with open(temp_data_path, 'rb') as f:
            stock_data = pickle.load(f)
        Alphas191 = _import_alphas191()
        stock = Alphas191(stock_data)
        func = getattr(stock, method_name)
        res = func()
        if res is not None and len(res) > 0:
            last_row = res.iloc[[-1]]
            elapsed = time.time() - t1
            print(f"  {method_name} 计算完毕，耗时 {elapsed:.2f} 秒", flush=True)
            return (method_name, True, last_row, None)
        return (method_name, False, None, "结果为空")
    except Exception as e:
        err_msg = f"{e}\n{traceback.format_exc()}"
        print(f"  {method_name} 计算失败: {e}", flush=True)
        return (method_name, False, None, err_msg)


def append_row_to_csv(csv_path: str, new_row: pd.DataFrame, overwrite: bool = False) -> None:
    """③ append_row_to_csv：使用公共增量追加工具。overwrite=True 时覆盖同日期旧行。"""
    append_row_to_csv_incremental(csv_path, new_row, fill_value="", overwrite=overwrite)


def get_alpha_methods(cls) -> list:
    return [
        m for m in dir(cls)
        if m.startswith("alpha") and m[5:].isdigit() and callable(getattr(cls, m))
    ]


def detect_gap_dates(stock_csv: str, out_dir: str, methods: list, max_gap: int = 20) -> list:
    """检测 alpha CSV 相对行情 panel 的日期缺口。

    取行情 CSV 的交易日全集，与 alpha CSV（任选一个因子文件）已有日期对比，
    返回 (alpha 最后已有日, 行情最新日] 之间缺失的交易日列表（升序）。
    alpha CSV 全空时返回 []（首次初始化，不算缺口）。
    max_gap 上限防止误判成超大重算任务。
    """
    probe = os.path.join(out_dir, f"{methods[0]}.csv") if methods else None
    if not probe or not os.path.exists(probe):
        return []

    # 行情 panel 交易日（先探列名，兼容 dt / 时间 两种 schema）
    head_cols = pd.read_csv(stock_csv, encoding='utf-8-sig', nrows=0).columns
    date_col = 'dt' if 'dt' in head_cols else ('时间' if '时间' in head_cols else None)
    if date_col is None:
        print(f"  警告: {stock_csv} 无 dt/时间 列，跳过缺口检测")
        return []
    df = pd.read_csv(stock_csv, encoding='utf-8-sig', usecols=[date_col], low_memory=False)
    panel_dates = sorted(
        pd.to_datetime(df[date_col].astype(str).str[:10]).dropna().dt.normalize().unique()
    )
    # alpha CSV 已有日期
    alpha_dates = pd.read_csv(probe, usecols=[0], index_col=0).index
    alpha_set = set(pd.to_datetime(alpha_dates.astype(str)).normalize())
    if not alpha_set:
        return []

    last_alpha = max(alpha_set)
    gaps = [pd.Timestamp(d) for d in panel_dates if pd.Timestamp(d) > last_alpha]
    if len(gaps) > max_gap:
        print(f"  警告: 检测到 {len(gaps)} 个缺口日，超过 max_gap={max_gap}，不自动补（请人工确认后用 --target-date 逐日补）")
        return []
    return gaps


def run_one_date(
    stock_csv: str,
    index_excel: str,
    out_dir: str,
    methods: list,
    n_workers: int,
    target_date: str,
    overwrite: bool,
    window: int,
) -> int:
    """对 target_date 计算全部 methods 因子并追加。返回成功追加的因子数。"""
    t0 = time.time()
    stock_data, last_date = prepare_stock_panel_last_n_days(
        stock_csv, index_excel, n_days=window, target_date=target_date
    )
    print(f"  目标日期: {last_date.date()}  面板形状: {stock_data.shape}  加载耗时: {time.time()-t0:.2f}s")

    Alphas191 = _import_alphas191()

    if n_workers <= 1:
        results = []
        for m in methods:
            stock = Alphas191(stock_data)
            func = getattr(stock, m)
            try:
                t1 = time.time()
                res = func()
                if res is not None and len(res) > 0:
                    last_row = res.iloc[[-1]]
                    elapsed = time.time() - t1
                    print(f"  {m} 计算完毕，耗时 {elapsed:.2f} 秒")
                    results.append((m, True, last_row, None))
                else:
                    results.append((m, False, None, "结果为空"))
            except Exception as e:
                results.append((m, False, None, str(e)))
                print(f"  {m} 计算失败: {e}")
    else:
        fd, temp_path = tempfile.mkstemp(suffix='.pkl')
        os.close(fd)
        try:
            with open(temp_path, 'wb') as f:
                pickle.dump(stock_data, f)
            tasks = [(m, temp_path) for m in methods]
            with Pool(processes=n_workers) as pool:
                results = pool.map(_worker_compute_alpha, tasks)
        finally:
            try:
                os.unlink(temp_path)
            except OSError:
                pass

    ok_count = 0
    for method_name, ok, last_row, err in results:
        if not ok:
            print(f"  跳过 {method_name}: {err}")
            continue
        csv_path = os.path.join(out_dir, f"{method_name}.csv")
        try:
            append_row_to_csv(csv_path, last_row, overwrite=overwrite)
            ok_count += 1
        except Exception as e:
            print(f"  追加 {method_name} 失败: {e}")
    return ok_count, last_date


def main():
    parser = argparse.ArgumentParser(description="增量计算 Alphas191 因子（最近 250 天窗口）")
    parser.add_argument("--out-dir", type=str, default=None,
                        help="输出目录，默认 alphas/Alphas191/2026")
    parser.add_argument("--alpha", type=str, default=None,
                        help="仅计算指定 alpha，逗号分隔")
    parser.add_argument("--alpha-from-cache", action="store_true",
                        help="按因子缓存 alpha_expressions.json 的入模列计算（避免硬编码列表漏因子）")
    parser.add_argument("--workers", type=int, default=None,
                        help="并行进程数，默认 CPU 核数")
    parser.add_argument("--target-date", type=str, default=None,
                        help="目标日期 YYYY-MM-DD，默认用数据最新日期")
    parser.add_argument("--overwrite", action="store_true",
                        help="覆盖同日期已有因子行（盘中同一日期行情会变化时使用）")

    parser.add_argument("--window", type=int, default=WINDOW_DAYS,
                        help=f"历史窗口天数，默认 {WINDOW_DAYS}")
    parser.add_argument("--no-fill-gap", action="store_true",
                        help="只算最新一天，不自动补 alpha CSV 相对行情 panel 的日期缺口（默认自动补，上限 20 日）")
    parser.add_argument("--universe", default=None,
                        help="universe: csi800|csi300|csi500（默认 csi800，读 ALPHA_UNIVERSE）。"
                             "决定默认 out-dir/stock_csv/index_excel 路径。")
    args = parser.parse_args()

    base_dir = BASE_DIR
    universe = _resolve_universe(args)
    fp = universe_factor_paths(universe) if universe_factor_paths else None
    stock_csv = stock_data_path(base_dir, universe=universe)
    index_excel = index_data_path(base_dir, universe=universe)
    out_dir = args.out_dir or (fp["alpha_dir"] if fp else os.path.join(base_dir, "alphas", "Alphas191", "2026"))

    if not os.path.exists(stock_csv):
        print(f"错误: 股票数据不存在 {stock_csv}")
        sys.exit(1)
    if not os.path.exists(index_excel):
        print(f"错误: 指数数据不存在 {index_excel}")
        sys.exit(1)

    print("=" * 60)
    print(f"Alphas191 增量计算（最近 {args.window} 天窗口）  universe={universe}")
    print("=" * 60)
    print(f"股票数据: {stock_csv}")
    print(f"指数数据: {index_excel}")
    print(f"输出目录: {out_dir}")

    if args.alpha_from_cache:
        cache_names = alphas_from_cache(universe)
        print(f"  因子列表来自缓存: {len(cache_names)} 个（含 {', '.join(cache_names[:3])}…）")
        extra = f",{args.alpha}" if args.alpha else ""
        args.alpha = ",".join(cache_names) + extra

    # 0. 缺口检测：alpha CSV 落后行情 panel 时，先按时间顺序补齐缺口日
    #    （防呆：停跑 N 天后重启，避免只算最新一天留下中间空洞）
    gap_dates = []
    if not args.no_fill_gap and not args.target_date:
        Alphas191_probe = _import_alphas191()
        methods_probe = get_alpha_methods(Alphas191_probe)
        if args.alpha:
            methods_probe = [m.strip() for m in args.alpha.split(',') if m.strip()]
        gap_dates = detect_gap_dates(stock_csv, out_dir, methods_probe)
        if gap_dates:
            gap_str = ', '.join(d.strftime('%Y-%m-%d') for d in gap_dates)
            print(f"\n[0/3] 检测到 alpha CSV 缺口 {len(gap_dates)} 天，将按序补算: {gap_str}")

    # 目标日序列：先补缺口日，再算最新一天
    target_seq = [d.strftime('%Y-%m-%d') for d in gap_dates] + [args.target_date]
    # 序列去重（缺口末日本身就是最新行情日时避免重复算）
    seen = set()
    target_seq = [d for d in target_seq if not (d in seen or seen.add(d))]

    # 1. 确定 alpha 方法列表（一次）
    Alphas191 = _import_alphas191()
    methods = get_alpha_methods(Alphas191)
    if args.alpha:
        selected = [m.strip() for m in args.alpha.split(',') if m.strip()]
        invalid = [m for m in selected if m not in methods]
        if invalid:
            print(f"  错误: 未找到因子 {invalid}")
            sys.exit(1)
        methods = selected

    n_workers = args.workers if args.workers is not None else os.cpu_count() or 4
    os.makedirs(out_dir, exist_ok=True)

    total_ok = 0
    last_date = None
    n_days_planned = len(target_seq)
    for i, td in enumerate(target_seq, 1):
        if n_days_planned > 1:
            print(f"\n[{i}/{n_days_planned}] 计算目标日 {td} ...")
        print(f"  加载最近 {args.window} 天数据...")
        ok, last_date = run_one_date(
            stock_csv, index_excel, out_dir, methods, n_workers,
            target_date=td, overwrite=args.overwrite, window=args.window,
        )
        total_ok += ok

    if last_date is None:
        print("错误: 未计算任何日期")
        sys.exit(1)

    print(f"\n完成，本次共追加 {total_ok} 因子行 × {n_days_planned} 日 到 {out_dir}，最后目标日期 {last_date.date()}")
    print(f"  提示: 若使用 factor_predict，需运行 factor_train_raw 重建 factor_cache 以包含最新日期")


if __name__ == "__main__":
    main()
