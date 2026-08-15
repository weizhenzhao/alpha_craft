#!/usr/bin/env python3
"""
增量计算 Alphas191 因子：仅加载最近 250 天数据，计算最新一天的因子值并追加到现有 CSV。
相比 run_alphas191 全量计算，大幅减少数据加载与计算时间。

用法:
  python -m factor_gen.run_alphas191_incremental
  python -m factor_gen.run_alphas191_incremental --out-dir alphas/Alphas191/2026
  python -m factor_gen.run_alphas191_incremental --alpha alpha001,alpha002 --workers 8
  python -m factor_gen.run_alphas191_incremental --target-date 2026-02-28  # 指定目标日期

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


def main():
    parser = argparse.ArgumentParser(description="增量计算 Alphas191 因子（最近 250 天窗口）")
    parser.add_argument("--out-dir", type=str, default=None,
                        help="输出目录，默认 alphas/Alphas191/2026")
    parser.add_argument("--alpha", type=str, default=None,
                        help="仅计算指定 alpha，逗号分隔")
    parser.add_argument("--workers", type=int, default=None,
                        help="并行进程数，默认 CPU 核数")
    parser.add_argument("--target-date", type=str, default=None,
                        help="目标日期 YYYY-MM-DD，默认用数据最新日期")
    parser.add_argument("--overwrite", action="store_true",
                        help="覆盖同日期已有因子行（盘中同一日期行情会变化时使用）")

    parser.add_argument("--window", type=int, default=WINDOW_DAYS,
                        help=f"历史窗口天数，默认 {WINDOW_DAYS}")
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

    # 1. 加载最近 N 天数据
    print("\n[1/3] 加载最近 {} 天数据...".format(args.window))
    t0 = time.time()
    stock_data, last_date = prepare_stock_panel_last_n_days(
        stock_csv, index_excel, n_days=args.window, target_date=args.target_date
    )
    print(f"  面板形状: {stock_data.shape}")
    print(f"  目标日期: {last_date.date()}")
    print(f"  耗时: {time.time()-t0:.2f}s")

    # 2. 计算 alpha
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
    print(f"\n[2/3] 计算 {len(methods)} 个 alpha（{'串行' if n_workers <= 1 else f'{n_workers} 进程并行'}）...")

    os.makedirs(out_dir, exist_ok=True)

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

    # 3. 追加到现有 CSV
    print("\n[3/3] 追加到因子文件...")
    ok_count = 0
    for method_name, ok, last_row, err in results:
        if not ok:
            print(f"  跳过 {method_name}: {err}")
            continue
        csv_path = os.path.join(out_dir, f"{method_name}.csv")
        try:
            append_row_to_csv(csv_path, last_row, overwrite=args.overwrite)
            ok_count += 1
        except Exception as e:
            print(f"  追加 {method_name} 失败: {e}")

    print(f"\n完成，已追加 {ok_count}/{len(methods)} 个因子到 {out_dir}，目标日期 {last_date.date()}")
    print(f"  提示: 若使用 factor_predict，需运行 factor_train_raw 重建 factor_cache 以包含最新日期")


if __name__ == "__main__":
    main()
