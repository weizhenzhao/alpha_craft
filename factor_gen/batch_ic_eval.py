#!/usr/bin/env python3
"""
批量计算 Alphas191 全部因子的多视野 IC 衰减评价。

数据流：
  1. 用 run_alphas191.prepare_stock_panel 构造全历史面板（date×asset, MultiIndex 列）；
  2. 每个因子一个进程：调用 Alphas191.alphaXXX() 得到 (T,N) 因子矩阵；
  3. 用 factor_calculate.compute_ic_decay_table 计算 1/5/10/20/60 日 IC 衰减
     （含 IC(20日)−IC(1日) 配对差检验，用于识别「短多长空」的出货形态）；
  4. 汇总成一张 CSV 排名表，按用户关心的口径排序输出。

用法:
  python3 batch_ic_eval.py --workers 6                      # 全部 205 个因子
  python3 batch_ic_eval.py --alpha alpha001,alpha002        # 指定因子
  python3 batch_ic_eval.py --start 2018-01-01               # 只用 2018 年以后样本
  python3 batch_ic_eval.py --reuse-cache                    # 复用上次的面板 pickle（免重复构造）

输出:
  data/batch_ic_eval_{universe}.csv   排名表
  data/batch_ic_eval_{universe}_daily.parquet  每因子日频 IC 序列（供后续分析）
"""

import os
import sys
import argparse
import traceback
import time
import pickle
import tempfile

import numpy as np
import pandas as pd
from multiprocessing import Pool

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

try:
    from run_alphas191 import (
        _import_alphas191, get_alpha_methods, prepare_stock_panel, BASE_DIR as _RA_BASE,
    )
    from index_data import index_data_path
    from stock_data import stock_data_path
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from run_alphas191 import (
        _import_alphas191, get_alpha_methods, prepare_stock_panel, BASE_DIR as _RA_BASE,
    )
    from index_data import index_data_path
    from stock_data import stock_data_path

try:
    from factor_calculate import compute_ic_decay_table
except ImportError:
    from factor_calculate import compute_ic_decay_table


def _load_alpha_csv(csv_path: str, close_len: int):
    """加载预计算好的 alpha 宽表 CSV。行数过少视为损坏文件，返回 None 回退现算。"""
    df = pd.read_csv(csv_path, index_col=0)
    df.index = pd.to_datetime(df.index)
    if len(df) < 0.5 * close_len:
        return None
    return df.sort_index()


def _worker_eval_alpha(args: tuple) -> tuple:
    """多进程 worker：算单个因子并返回 IC 衰减统计。

    args 5 元组时第 5 位为 alpha_dir：该因子 CSV 存在则直接加载，否则现算。
    args 6 元组时第 6 位为 horizons（逗号分隔字符串）。
    """
    if len(args) == 6:
        method_name, temp_panel_path, start_ts, end_ts, alpha_dir, horizons_str = args
    elif len(args) == 5:
        method_name, temp_panel_path, start_ts, end_ts, alpha_dir = args
        horizons_str = None
    else:
        method_name, temp_panel_path, start_ts, end_ts = args
        alpha_dir = None
        horizons_str = None
    horizons = tuple(int(h) for h in horizons_str.split(',')) if horizons_str else (1, 5, 10, 20, 60)
    t0 = time.time()
    try:
        with open(temp_panel_path, 'rb') as f:
            panel = pickle.load(f)
        close_df = panel['close']
        alpha_df = None
        source = 'compute'
        if alpha_dir:
            csv_path = os.path.join(alpha_dir, f'{method_name}.csv')
            if os.path.exists(csv_path):
                try:
                    alpha_df = _load_alpha_csv(csv_path, len(close_df))
                    source = 'csv' if alpha_df is not None else 'compute'
                except Exception:
                    source = 'compute'
        if alpha_df is None:
            Alphas191 = _import_alphas191()
            # 每个进程独立实例化，避免 alpha144(Sumif) 等原地修改污染共享状态
            stock = Alphas191(panel)
            alpha_df = getattr(stock, method_name)()
        if alpha_df is None or len(alpha_df) == 0:
            return (method_name, None, "结果为空", time.time() - t0)
        if isinstance(alpha_df, pd.DataFrame):
            alpha_df = alpha_df.loc[start_ts:end_ts]
        else:
            return (method_name, None, f"返回类型异常: {type(alpha_df)}", time.time() - t0)

        decay = compute_ic_decay_table(alpha_df, close_df, horizons=horizons)
        rows = decay['rows']
        if not rows:
            return (method_name, None, "无有效 IC 天数", time.time() - t0)
        stats = {f'ic{n}': np.nan for n in horizons}
        icir = {f'icir{n}': np.nan for n in horizons}
        days = {f'days{n}': 0 for n in horizons}
        for n, m, s, ir, ir_ann, d in rows:
            stats[f'ic{n}'] = m
            icir[f'icir{n}'] = ir
            days[f'days{n}'] = d
        out = {**stats, **icir, **days}
        diff = decay.get('diff_test')
        if diff:
            vals = list(diff.values())
            out['diff20_1'] = float(np.mean(vals))
            se = float(np.std(vals)) / np.sqrt(len(vals))
            out['diff20_1_t'] = float(np.mean(vals) / se) if se > 0 else np.nan
        else:
            out['diff20_1'] = np.nan
            out['diff20_1_t'] = np.nan
        # 返回日频 IC 序列（供 parquet 汇总）：优先 1 日与视野里最大的不超过 20 的档位
        daily_1 = decay['daily'].get(1, {})
        n_mid = max([h for h in horizons if h <= 20], default=1)
        daily_20 = decay['daily'].get(n_mid, {})
        return (method_name, out, None, time.time() - t0, daily_1, daily_20)
    except Exception as e:
        return (method_name, None, f"{e}\n{traceback.format_exc()[-800:]}", time.time() - t0)


def main():
    parser = argparse.ArgumentParser(description="批量评价 Alphas191 因子（多视野 IC 衰减）")
    parser.add_argument("--alpha", type=str, default=None,
                        help="仅评价指定因子，逗号分隔（默认全部）")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--start", type=str, default=None, help="样本起始日期，如 2018-01-01")
    parser.add_argument("--end", type=str, default=None, help="样本结束日期，如 2025-12-31")
    parser.add_argument("--universe", default=None,
                        help="universe: csi800|csi300|csi500（默认读 ALPHA_UNIVERSE 环境变量，否则 csi800）")
    parser.add_argument("--year", type=str, default=None,
                        help="面板构造年份参数（默认自动取数据最新年）")
    parser.add_argument("--reuse-cache", action="store_true",
                        help="复用 data/batch_ic_eval_panel.pkl（跳过面板构造，分钟级→秒级）")
    parser.add_argument("--out-dir", type=str, default=None, help="输出目录，默认 data/")
    parser.add_argument("--alpha-dir", type=str, default=None,
                        help="预计算 alpha 宽表目录（如 alphas/csi300/2026）：命中则直读 CSV，缺失/损坏则现算")
    parser.add_argument("--horizons", type=str, default="1,5,10,20,60",
                        help="IC 视野列表，逗号分隔（默认 1,5,10,20,60）")
    args = parser.parse_args()

    universe = args.universe or os.environ.get("ALPHA_UNIVERSE", "csi800")
    stock_csv = stock_data_path(BASE_DIR, universe=universe)
    index_excel = index_data_path(BASE_DIR, universe=universe)

    if not os.path.exists(stock_csv):
        print(f"错误: 股票数据不存在 {stock_csv}")
        sys.exit(1)
    if not os.path.exists(index_excel):
        print(f"错误: 指数数据不存在 {index_excel}")
        sys.exit(1)

    print("=" * 60)
    print(f"Alphas191 批量 IC 评价  universe={universe}")
    print("=" * 60)

    # 1. 面板构造（可缓存，按 universe 区分避免混用）
    cache_path = os.path.join(BASE_DIR, 'data', f'batch_ic_eval_panel_{universe}.pkl')
    panel = None
    if args.reuse_cache and os.path.exists(cache_path):
        print(f"\n[1/3] 复用缓存面板 {cache_path}")
        with open(cache_path, 'rb') as f:
            panel = pickle.load(f)
    if panel is None:
        print("\n[1/3] 构造全历史面板...")
        t0 = time.time()
        if args.year is None:
            # 按文件行数动态取尾部若干行，估计最新日期（避免全量读入）
            head = pd.read_csv(stock_csv, encoding='utf-8-sig', nrows=1)
            date_col = '时间' if '时间' in head.columns else 'dt'
            with open(stock_csv, 'rb') as f:
                n_lines = sum(1 for _ in f)
            skip = max(0, n_lines - 2000)
            tail = pd.read_csv(stock_csv, encoding='utf-8-sig', skiprows=range(1, skip), nrows=2000)
            date_vals = pd.to_datetime(tail[date_col].astype(str).str[:10], errors='coerce').dropna()
            if date_vals.empty:
                raise ValueError(f"无法从 {stock_csv} 尾部探测日期，请显式传 --year")
            latest = date_vals.max()
            year = str(latest.year)
        else:
            year = args.year
        panel = prepare_stock_panel(stock_csv, index_excel, year)
        print(f"  面板形状: {panel.shape}, 构造耗时 {time.time()-t0:.1f}s, year={year}")
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, 'wb') as f:
            pickle.dump(panel, f, protocol=4)
        print(f"  面板已缓存到 {cache_path}（下次加 --reuse-cache 秒级加载）")

    close_df = panel['close']
    all_dates = pd.to_datetime(close_df.index)
    start_ts = pd.Timestamp(args.start) if args.start else all_dates.min()
    end_ts = pd.Timestamp(args.end) if args.end else all_dates.max()
    print(f"  样本区间: {start_ts.date()} ~ {end_ts.date()}（{len(close_df)} 个交易日）")

    # 2. 因子列表
    Alphas191 = _import_alphas191()
    methods = get_alpha_methods(Alphas191)
    if args.alpha:
        selected = [m.strip() for m in args.alpha.split(',') if m.strip()]
        invalid = [m for m in selected if m not in methods]
        if invalid:
            print(f"错误: 未找到因子 {invalid}")
            sys.exit(1)
        methods = selected
    print(f"\n[2/3] 待评价因子 {len(methods)} 个，{'串行' if args.workers <= 1 else f'{args.workers} 进程并行'}")

    # 3. 并行评价
    results = []
    if args.workers <= 1:
        for i, m in enumerate(methods):
            results.append(_eval_serial(m, panel, start_ts, end_ts))
            print(f"  [{i+1}/{len(methods)}] {m} 完成", flush=True)
    else:
        fd, temp_path = tempfile.mkstemp(suffix='.pkl')
        os.close(fd)
        try:
            # 因子最长窗口 250 日：保留前置窗口以保证 start 处因子值可用
            idx = close_df.index
            pos = idx.searchsorted(start_ts)
            pre_start = idx[max(0, pos - 260)]
            slim = panel.loc[pre_start:end_ts]
            with open(temp_path, 'wb') as f:
                pickle.dump(slim, f, protocol=4)
            tasks = [(m, temp_path, start_ts, end_ts, args.alpha_dir, args.horizons) for m in methods]
            with Pool(processes=args.workers) as pool:
                for i, r in enumerate(pool.imap_unordered(_worker_eval_alpha, tasks)):
                    results.append(r)
                    name = r[0]
                    ok = r[1] is not None
                    err = r[2] if not ok else ''
                    print(f"  [{i+1}/{len(methods)}] {name} {'OK' if ok else 'FAIL: ' + str(err)[:120]}", flush=True)
        finally:
            try:
                os.unlink(temp_path)
            except OSError:
                pass

    # 4. 汇总排名表
    print(f"\n[3/3] 汇总结果...")
    rows = []
    daily_frames = []
    for r in results:
        name = r[0]
        stats = r[1]
        err = r[2]
        if stats is None:
            rows.append({'alpha': name, 'error': err[:200] if err else 'unknown'})
            continue
        rows.append({'alpha': name, 'error': '', **stats})
        if len(r) >= 6:
            daily_frames.append(pd.DataFrame({
                'alpha': name,
                'ic1': pd.Series(r[4]),
                'ic20': pd.Series(r[5]),
            }).reset_index().rename(columns={'index': 'dt'}))

    df = pd.DataFrame(rows)
    ok = df[df['error'] == ''].copy()
    fail = df[df['error'] != ''].copy()
    horizons = [int(h) for h in args.horizons.split(',')]
    # 主排序视野：优先 20，否则取最大的不超过 20 的档位，再退回最大视野
    sort_h = 20 if 20 in horizons else max([h for h in horizons if h <= 20] or [max(horizons)])
    ok[f'ir_ann{sort_h}'] = ok.get(f'icir{sort_h}', np.nan) * np.sqrt(252)
    ok['abs_ic1'] = ok['ic1'].abs() if 'ic1' in ok.columns else np.nan
    ok = ok.sort_values(f'ir_ann{sort_h}', ascending=False)

    out_dir = args.out_dir or os.path.join(BASE_DIR, 'data')
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, f'batch_ic_eval_{universe}.csv')
    ok.to_csv(out_csv, index=False, encoding='utf-8-sig')
    if len(fail):
        fail_out = os.path.join(out_dir, f'batch_ic_eval_{universe}_fail.csv')
        fail[['alpha', 'error']].to_csv(fail_out, index=False, encoding='utf-8-sig')
        print(f"  失败 {len(fail)} 个，详情 {fail_out}")
    if daily_frames:
        try:
            daily_df = pd.concat(daily_frames, ignore_index=True)
            daily_out = os.path.join(out_dir, f'batch_ic_eval_{universe}_daily.parquet')
            daily_df.to_parquet(daily_out, index=False)
            print(f"  日频 IC 序列已存 {daily_out}")
        except Exception as e:
            print(f"  日频 IC 序列保存失败（不影响主表）: {e}")

    # 5. 打印摘要
    print(f"\n成功 {len(ok)} / {len(results)} 个因子，结果: {out_csv}")
    if len(ok):
        def classify(r):
            ic_long_col = f'ic{sort_h}'
            ic1, ic_long = r.get('ic1', np.nan), r.get(ic_long_col, np.nan)
            d_t = r.get('diff20_1_t', np.nan)
            if pd.isna(ic1) or pd.isna(ic_long):
                return '数据不足'
            if ic1 > 0 and ic_long < 0:
                return '出货形态(短多长空)'
            if ic1 < 0 and ic_long > 0:
                return '长线反转(短空长多)'
            if not pd.isna(d_t) and d_t < -2:
                return '明显衰减'
            if ic1 > 0 and ic_long > 0:
                return '双正(信号持久)' if ic_long > ic1 * 0.5 else '衰减偏快'
            return '双负(反向使用)'
        ok['形态'] = ok.apply(classify, axis=1)
        ic_cols = [c for c in ok.columns if c.startswith('ic') and c[2:].isdigit()]
        icir_cols = [c for c in ok.columns if c.startswith('icir') and c[4:].isdigit()]
        cols_show = ['alpha', '形态'] + ic_cols + icir_cols[:2] + ['diff20_1', 'diff20_1_t']
        cols_show = [c for c in cols_show if c in ok.columns]
        print(f"\n按 {sort_h} 日年化 ICIR 降序（前 30）:")
        with pd.option_context('display.float_format', '{:,.4f}'.format):
            print(ok[cols_show].head(30).to_string(index=False))
        neg20 = ok[ok['形态'] == '出货形态(短多长空)']
        if len(neg20):
            print(f"\n[出货形态警告] 1 日 IC>0 但 20 日 IC<0 的因子 {len(neg20)} 个:")
            with pd.option_context('display.float_format', '{:,.4f}'.format):
                print(neg20[cols_show].to_string(index=False))
        print("\n形态分布:")
        print(ok['形态'].value_counts().to_string())
        print("\n按 |1日IC| 降序（前 15）:")
        ok2 = ok.sort_values('abs_ic1', ascending=False)
        with pd.option_context('display.float_format', '{:,.4f}'.format):
            print(ok2[cols_show].head(15).to_string(index=False))


def _eval_serial(method_name, panel, start_ts, end_ts):
    """串行评价单个因子（直接持有 panel，免 pickle）。"""
    t0 = time.time()
    try:
        close_df = panel['close']
        Alphas191 = _import_alphas191()
        stock = Alphas191(panel)
        alpha_df = getattr(stock, method_name)()
        if alpha_df is None or len(alpha_df) == 0:
            return (method_name, None, "结果为空", time.time() - t0)
        alpha_df = alpha_df.loc[start_ts:end_ts]
        decay = compute_ic_decay_table(alpha_df, close_df)
        rows = decay['rows']
        if not rows:
            return (method_name, None, "无有效 IC 天数", time.time() - t0)
        out = {}
        for n, m, s, ir, ir_ann, d in rows:
            out[f'ic{n}'] = m
            out[f'icir{n}'] = ir
            out[f'days{n}'] = d
        diff = decay.get('diff_test')
        if diff:
            vals = list(diff.values())
            out['diff20_1'] = float(np.mean(vals))
            se = float(np.std(vals)) / np.sqrt(len(vals))
            out['diff20_1_t'] = float(np.mean(vals) / se) if se > 0 else np.nan
        else:
            out['diff20_1'] = np.nan
            out['diff20_1_t'] = np.nan
        return (method_name, out, None, time.time() - t0, decay['daily'].get(1, {}), decay['daily'].get(20, {}))
    except Exception as e:
        return (method_name, None, f"{e}\n{traceback.format_exc()[-800:]}", time.time() - t0)


if __name__ == '__main__':
    main()
