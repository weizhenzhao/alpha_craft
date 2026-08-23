#!/usr/bin/env python3
"""5 个候选因子在 1/3/5 日持仓下的 IC 对比（500 日窗口，逐因子释放内存）。"""
import os
import sys
import gc
import numpy as np
import pandas as pd

os.environ.setdefault("ALPHA_UNIVERSE", "csi300")

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, "factor_gen"))
sys.path.insert(0, os.path.join(BASE, "data_daily"))

from factor_calculate import load_and_prepare_data, long_to_panel, AlphaExpressionParser
from stock_data import stock_data_path

# 调整后的表达式：上下影线取反、新增反转_3d
EXPRS = [
    ("上下影线_反",  "Rank(DIV(SUB(HIGH, MAX(OPEN, CLOSE)), CLOSE)) - Rank(DIV(SUB(MIN(OPEN, CLOSE), LOW), CLOSE))"),
    ("振幅_20d",     "-1 * Rank(Std(DIV(SUB(HIGH, LOW), CLOSE), 20))"),
    ("反转_3d",      "-1 * Decaylinear(RETURNS, 3)"),
    ("反转_5d",      "-1 * Decaylinear(RETURNS, 5)"),
    ("均线收敛发散",  "Rank(DIV(SUB(Mean(CLOSE, 5), Mean(CLOSE, 20)), Mean(CLOSE, 20)))"),
    ("球队硬币_5d",  "Sum(Sign(Delta(CLOSE, 1)), 5)"),
]

LOOKBACK_DAYS = 500
HOLD_PERIODS = [1, 3, 5]
EVAL_DAYS = 250
MAX_GAP_MULT = 3  # 跨期 > n*3 天置 NaN

def compute_future_return_n(df, n):
    """未来 n 日累计收益：close[t+n]/close[t] - 1，跨期过大置 NaN。"""
    df = df.sort_values(['代码', 'dt'])
    g = df.groupby('代码')
    fut_close = g['收盘价(元)'].shift(-n)
    ret = fut_close / df['收盘价(元)'] - 1
    fut_dt = g['dt'].shift(-n)
    gap = (fut_dt - df['dt']).dt.days
    return ret.where(gap <= n * MAX_GAP_MULT)

def main():
    csv_file = stock_data_path()
    print(f"数据: {csv_file}  ALPHA_UNIVERSE={os.environ.get('ALPHA_UNIVERSE')}")
    print("加载数据...")
    df = load_and_prepare_data(csv_file)
    df = df.sort_values(['代码', 'dt'])

    # 预计算各持仓周期未来收益
    for n in HOLD_PERIODS:
        df[f'fut_ret_{n}d'] = compute_future_return_n(df, n)

    # 截取最近 LOOKBACK_DAYS 个交易日
    all_dates = sorted(df['dt'].unique())
    keep = set(all_dates[-LOOKBACK_DAYS:])
    df = df[df['dt'].isin(keep)].copy()
    print(f"截取最近 {LOOKBACK_DAYS} 日: {pd.Timestamp(df['dt'].min()).date()} ~ {pd.Timestamp(df['dt'].max()).date()}, {len(df)} 行")

    eval_dates = set(sorted(df['dt'].unique())[-EVAL_DAYS:])
    print(f"IC 评估窗口: 最近 {EVAL_DAYS} 日\n")

    panel = long_to_panel(df)
    parser = AlphaExpressionParser()

    # 表头
    hdr = f"{'因子':<14}" + "".join(f"{'IC'+str(n)+'d':>9}{'ICIR'+str(n)+'d':>8}" for n in HOLD_PERIODS)
    print("=" * (14 + 17 * len(HOLD_PERIODS)))
    print(hdr)
    print("=" * (14 + 17 * len(HOLD_PERIODS)))

    for name, expr in EXPRS:
        try:
            alpha_result = parser.create_alpha_function_panel(expr, panel)
            if alpha_result is None:
                print(f"{name:<14}  计算失败")
                continue
            alpha_stack = alpha_result.stack(dropna=False)

            row = f"{name:<14}"
            for n in HOLD_PERIODS:
                fr = df.set_index(['dt', '代码'])[f'fut_ret_{n}d']
                aligned = pd.DataFrame(
                    {'alpha': alpha_stack, 'fr': fr.reindex(alpha_stack.index)}
                ).dropna(how='any')
                aligned = aligned[aligned.index.get_level_values(0).isin(eval_dates)]

                daily_ics = []
                for dt, g in aligned.groupby(level=0):
                    if len(g) < 10:
                        continue
                    ic = g['alpha'].corr(g['fr'], method='spearman')
                    if not (np.isnan(ic) or np.isinf(ic)):
                        daily_ics.append(ic)

                if not daily_ics:
                    row += f"{'--':>9}{'--':>8}"
                    continue
                arr = np.array(daily_ics)
                mic = arr.mean()
                icir = mic / arr.std() if arr.std() > 0 else 0.0
                row += f"{mic:>9.4f}{icir:>8.3f}"
                del aligned
            print(row)
            del alpha_result, alpha_stack
        except Exception as e:
            print(f"{name:<14}  异常: {type(e).__name__}: {e}")
        gc.collect()

    print("=" * (14 + 17 * len(HOLD_PERIODS)))
    print("注: ICnd = 因子值 vs 未来 n 日累计收益的日均 Spearman IC；ICIRnd = IC均值/IC标准差")

if __name__ == "__main__":
    main()
