#!/usr/bin/env python3
"""
调用 Alpha_old/alphas191.py 中的 alpha 因子计算函数，
使用 data/csi800_jq_stock_daily.csv 作为股票数据（可通过 STOCK_DATA_SOURCE=ifind 回退），
使用 data/csi800_jq_index_daily.csv 作为指数历史价格（可通过 INDEX_DATA_SOURCE=ifind 回退 xlsx），
计算 alpha 因子的值并保存到 alphas/Alphas191/ 目录。

用法:
  python -m factor_gen.run_alphas191                    # 默认 year=2025，多进程并行
  python -m factor_gen.run_alphas191 --year 2026
  python -m factor_gen.run_alphas191 --workers 8        # 8 进程并行（默认 CPU 核数）
  python -m factor_gen.run_alphas191 --workers 1        # 串行
  python -m factor_gen.run_alphas191 --alpha alpha001,alpha002  # 仅计算指定因子

  python -m factor_gen.run_alphas191 --year 2026 --workers 24 --alpha alpha192,alpha193,alpha194,alpha195,alpha196,alpha197,alpha198,alpha199,alpha200,alpha201,alpha202,alpha203,alpha204,alpha205

  python3 run_alphas191.py --universe csi500 --year 2026 --workers 16 --alpha alpha192,alpha114,alpha140,alpha046,alpha163,alpha171,alpha184,alpha041,alpha048,alpha026,alpha121,alpha168,alpha196,alpha111,alpha012,alpha008,alpha099,alpha025,alpha042,alpha166,alpha142,alpha120,alpha037,alpha001,alpha054,alpha061,alpha185,alpha098,alpha002,alpha156,alpha004,alpha062,alpha006,alpha183,alpha035,alpha072,alpha038,alpha108,alpha086,alpha039,alpha033,alpha007,alpha170,alpha165,alpha005,alpha032,alpha164,alpha016,alpha091,alpha015,alpha064,alpha144,alpha087,alpha136,alpha113,alpha182,alpha154,alpha103,alpha125,alpha157,alpha105,alpha056,alpha073,alpha104,alpha130,alpha191,alpha123,alpha092,alpha181,alpha148,alpha141,alpha085,alpha077,alpha127,alpha115,alpha013,alpha076,alpha129,alpha186,alpha119,alpha101,alpha107,alpha180,alpha068,alpha169,alpha028,alpha151,alpha152,alpha179,alpha060,alpha146,alpha044,alpha074,alpha084,alpha155,alpha058,alpha094,alpha135,alpha131,alpha075,alpha132,alpha036,alpha177,alpha134,alpha116,alpha122,alpha010,alpha145,alpha176,alpha188,alpha069,alpha011,alpha021,alpha162,alpha043,alpha045,alpha200,alpha178,alpha022,alpha109,alpha198,alpha117,alpha159,alpha158,alpha124,alpha205

  python3 run_alphas191.py --universe csi300 --year 2026 --workers 16 --alpha alpha192,alpha114,alpha140,alpha046,alpha163,alpha171,alpha184,alpha041,alpha048,alpha026,alpha121,alpha168,alpha196,alpha111,alpha012,alpha008,alpha099,alpha025,alpha042,alpha166,alpha142,alpha120,alpha037,alpha001,alpha054,alpha061,alpha185,alpha098,alpha002,alpha156,alpha004,alpha062,alpha006,alpha183,alpha035,alpha072,alpha038,alpha108,alpha086,alpha039,alpha033,alpha007,alpha170,alpha165,alpha005,alpha032,alpha164,alpha016,alpha091,alpha015,alpha064,alpha144,alpha087,alpha136,alpha113,alpha182,alpha154,alpha103,alpha125,alpha157,alpha105,alpha056,alpha073,alpha104,alpha130,alpha191,alpha123,alpha092,alpha181,alpha148,alpha141,alpha085,alpha077,alpha127,alpha115,alpha013,alpha076,alpha129,alpha186,alpha119,alpha101,alpha107,alpha180,alpha068,alpha169,alpha028,alpha151,alpha152,alpha179,alpha060,alpha146,alpha044,alpha074,alpha084,alpha155,alpha058,alpha094,alpha135,alpha131,alpha075,alpha132,alpha036,alpha177,alpha134,alpha116,alpha122,alpha010,alpha145,alpha176,alpha188,alpha069,alpha011,alpha021,alpha162,alpha043,alpha045,alpha200,alpha178,alpha022,alpha109,alpha198,alpha117,alpha159,alpha158,alpha124,alpha205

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

# 项目根目录（factor_gen 的上级）
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALPHA_OLD = os.path.join(BASE_DIR, 'Alpha_old')
if ALPHA_OLD not in sys.path:
    sys.path.insert(0, ALPHA_OLD)

# 延迟导入，避免 datas 依赖
def _import_alphas191():
    try:
        from alphas191 import Alphas191
        return Alphas191
    except ImportError:
        # 若 alphas191 依赖 alphas 和 datas，尝试最小化导入
        import importlib.util
        spec = importlib.util.spec_from_file_location("alphas191", os.path.join(ALPHA_OLD, "alphas191.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules["alphas191"] = mod
        # 先加载 alphas（alphas191 继承它）
        sys.path.insert(0, ALPHA_OLD)
        import alphas
        spec.loader.exec_module(mod)
        return mod.Alphas191


def prepare_stock_panel(
    stock_csv: str,
    index_excel: str,
    year: str = '2025',
) -> pd.DataFrame:
    """
    参考 prepare_stock_panel_tl / prepare_stock_panel_iFinD 的数据准备方法。
    读取 iFinD 股票 CSV 与中证800指数 Excel，按指数交易日历补全，
    整理成因子面板格式（MultiIndex 列：open, close, high, low, volume, amount, vwap, pctChg, turnover, benchmark_open, benchmark_close）。
    """
    stock_data = pd.read_csv(stock_csv, encoding='utf-8-sig', low_memory=False)
    if 'date' in stock_data.columns:
        stock_data = stock_data.drop(columns=['date'], errors='ignore')

    # 使用 时间 或 dt 作为日期列
    date_col = '时间' if '时间' in stock_data.columns else 'dt'
    stock_data[date_col] = pd.to_datetime(stock_data[date_col].astype(str).str[:10])

    target_df = load_index_benchmark_df(index_excel)
    target_df = target_df[target_df['开盘点位'].astype(str).str.strip() != ""]
    target_df = target_df.dropna(subset=['开盘点位'])
    target_df['交易日期'] = pd.to_datetime(
        target_df['交易日期'].astype(str).str[:10], errors='coerce'
    )

    year_int = int(year)
    stock_data = stock_data[
        (stock_data[date_col] >= f'{year_int-15}-01-01') &
        (stock_data[date_col] <= f'{year_int+3}-01-01')
    ]
    target_df = target_df[
        (target_df['交易日期'] >= f'{year_int-15}-01-01') &
        (target_df['交易日期'] <= f'{year_int+3}-01-01')
    ]

    # ① 剔除无效值行
    for col in ['开盘价(元)', '成交量(万股)', '换手率(%)']:
        if col in stock_data.columns:
            stock_data = stock_data[stock_data[col].astype(str).isin(['--', '-', '', 'nan']) == False]

    # ② 数值列转 float
    stock_data['openPrice'] = pd.to_numeric(stock_data['开盘价(元)'], errors='coerce')
    stock_data['closePrice'] = pd.to_numeric(stock_data['收盘价(元)'], errors='coerce')
    stock_data['highestPrice'] = pd.to_numeric(stock_data['最高价(元)'], errors='coerce')
    stock_data['lowestPrice'] = pd.to_numeric(stock_data['最低价(元)'], errors='coerce')
    stock_data['volume'] = pd.to_numeric(stock_data['成交量(万股)'], errors='coerce')
    stock_data['amount'] = pd.to_numeric(stock_data['成交金额(万元)'], errors='coerce')
    stock_data['avgPrice'] = pd.to_numeric(stock_data['均价(元)'], errors='coerce') if '均价(元)' in stock_data.columns else np.nan
    # ③ 涨跌幅/换手率去 % 后除以 100
    stock_data['pctChg'] = pd.to_numeric(stock_data['涨跌幅(%)'].astype(str).str.replace('%', '', regex=False).str.replace(',', ''), errors='coerce') / 100
    stock_data['turnover'] = pd.to_numeric(stock_data['换手率(%)'].astype(str).str.replace('%', '', regex=False).str.replace(',', ''), errors='coerce') / 100

    # 指数开高低收：去逗号转数值，rename 为 benchmark_open/close/high/low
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

    # 按股票分组，与指数 outer-join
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
    # vwap 优先使用 均价(元)，缺失时用 成交金额/成交量
    panel["vwap"] = np.where(panel["avgPrice"].notna(), panel["avgPrice"],
                             np.where(panel["volume"] > 0, panel["amount"] / panel["volume"], np.nan))
    panel["turnover"] = panel["turnover"].fillna(0)

    panel = panel[["asset", "date", "open", "close", "high", "low", "volume", "amount", "vwap", "pctChg", "turnover", "benchmark_open", "benchmark_close"]]
    panel = panel.drop_duplicates(subset=["date", "asset"])
    panel = panel[panel["asset"].notna()]

    result = panel.pivot(index="date", columns="asset")
    return result


def _worker_compute_alpha(args: tuple) -> tuple:
    """
    多进程 worker：加载面板数据，计算单个 alpha 并保存。
    args = (method_name, output_path, temp_data_path)
    """
    method_name, output_path, temp_data_path = args
    try:
        t1 = time.time()
        with open(temp_data_path, 'rb') as f:
            stock_data = pickle.load(f)
        Alphas191 = _import_alphas191()
        stock = Alphas191(stock_data)
        func = getattr(stock, method_name)
        res = func()
        if res is not None:
            res.to_csv(output_path)
        elapsed = time.time() - t1
        print(f"  {method_name} 计算完毕，耗时 {elapsed:.2f} 秒", flush=True)
        return (method_name, True, elapsed, None)
    except Exception as e:
        err_msg = f"{e}\n{traceback.format_exc()}"
        print(f"  {method_name} 计算失败: {e}", flush=True)
        return (method_name, False, 0, err_msg)


def calc_alpha_save(path: str, func) -> None:
    """计算单个 alpha 并保存到 CSV（串行用）"""
    alpha_name = os.path.basename(path).replace('.csv', '')
    try:
        t1 = time.time()
        res = func()
        if res is not None:
            res.to_csv(path)
        elapsed = time.time() - t1
        print(f"  {alpha_name} 计算完毕，耗时 {elapsed:.2f} 秒")
    except Exception as e:
        print(f"  {alpha_name} 计算失败: {e}")
        traceback.print_exc()


def get_alpha_methods(cls) -> list:
    """获取所有 alpha 方法名"""
    return [
        m for m in dir(cls)
        if m.startswith("alpha") and m[5:].isdigit() and callable(getattr(cls, m))
    ]


def main():
    parser = argparse.ArgumentParser(description="计算 Alphas191 因子值")
    parser.add_argument("--year", type=str, default="2025", help="年份")
    parser.add_argument("--out-dir", type=str, default=None, help="输出目录，默认 alphas/Alphas191/{year}")
    parser.add_argument("--alpha", type=str, default=None, help="仅计算指定 alpha，如 alpha001 或 alpha001,alpha002,alpha003（默认计算全部）")
    parser.add_argument("--workers", type=int, default=None, help="并行进程数，默认 CPU 核数；设为 1 则串行")
    parser.add_argument("--universe", default=None,
                        help="universe: csi800|csi300|csi500（默认 csi800，读 ALPHA_UNIVERSE）。"
                             "决定默认 out-dir/stock_csv/index_excel 路径。")
    args = parser.parse_args()

    base_dir = BASE_DIR
    universe = _resolve_universe(args)
    stock_csv = stock_data_path(base_dir, universe=universe)
    index_excel = index_data_path(base_dir, universe=universe)

    if not os.path.exists(stock_csv):
        print(f"错误: 股票数据不存在 {stock_csv}")
        sys.exit(1)
    if not os.path.exists(index_excel):
        print(f"错误: 指数数据不存在 {index_excel}")
        sys.exit(1)

    print("=" * 60)
    print("Alphas191 因子计算")
    print("=" * 60)
    print(f"股票数据: {stock_csv}")
    print(f"指数数据: {index_excel}")
    print(f"年份: {args.year}")

    # 1. 数据准备
    print("\n[1/3] 数据准备...")
    t0 = time.time()
    stock_data = prepare_stock_panel(stock_csv, index_excel, args.year)
    print(f"  面板形状: {stock_data.shape}")
    print(f"  耗时: {time.time()-t0:.2f}s")

    # 2. 加载 Alphas191 并实例化
    print("\n[2/3] 加载 Alphas191...")
    Alphas191 = _import_alphas191()
    stock = Alphas191(stock_data)

    if args.out_dir:
        out_dir = args.out_dir
    elif universe_factor_paths:
        # universe_factor_paths 用当前年份；这里用 args.year 覆盖
        fp = universe_factor_paths(universe, year=int(args.year))
        out_dir = fp["alpha_dir"]
    else:
        out_dir = os.path.join(base_dir, "alphas", "Alphas191", args.year)
    os.makedirs(out_dir, exist_ok=True)
    print(f"  输出目录: {out_dir}（universe={universe}）")

    # 3. 计算并保存所有 alpha
    n_workers = args.workers if args.workers is not None else os.cpu_count() or 4
    print(f"\n[3/3] 计算 alpha 因子（{'串行' if n_workers <= 1 else f'{n_workers} 进程并行'}）...")
    methods = get_alpha_methods(Alphas191)
    if args.alpha:
        selected = [m.strip() for m in args.alpha.split(',') if m.strip()]
        invalid = [m for m in selected if m not in methods]
        if invalid:
            print(f"  错误: 未找到因子 {invalid}")
            sys.exit(1)
        methods = selected
    print(f"  共 {len(methods)} 个因子")

    if n_workers <= 1:
        for m in methods:
            func = getattr(stock, m)
            path = os.path.join(out_dir, f"{m}.csv")
            calc_alpha_save(path, func)
    else:
        # 多进程：每个因子一个进程，数据通过临时文件传递
        fd, temp_path = tempfile.mkstemp(suffix='.pkl')
        os.close(fd)
        try:
            with open(temp_path, 'wb') as f:
                pickle.dump(stock_data, f)
            tasks = [(m, os.path.join(out_dir, f"{m}.csv"), temp_path) for m in methods]
            with Pool(processes=n_workers) as pool:
                results = pool.map(_worker_compute_alpha, tasks)
            for name, ok, elapsed, err in results:
                if not ok:
                    print(f"  {name} 计算失败详情: {err}")
        finally:
            try:
                os.unlink(temp_path)
            except OSError:
                pass

    print(f"\n完成，结果已保存到 {out_dir}")


if __name__ == "__main__":
    main()
