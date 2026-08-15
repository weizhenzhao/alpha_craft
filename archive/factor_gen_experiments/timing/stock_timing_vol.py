#!/usr/bin/env python3
"""
单只股票择时（办法 A）：用最近 N 日波动率估计次日最高/最低价。

  预测最高 ≈ 今日收盘 × (1 + k × 波动率)
  预测最低 ≈ 今日收盘 × (1 - k × 波动率)

简单买卖规则（可改参数）：
  - 预估上涨空间 >= --min-upside  且  预估下跌空间 <= --max-downside → 建议买入
  - 否则 → 建议观望

用法:
  python3 stock_timing_vol.py --code 600588.SH
  python3 stock_timing_vol.py --code 600588.SH --date 2026-06-04
  python3 stock_timing_vol.py --code 600588.SH --window 20 --k 1.0 --min-upside 0.03 --max-downside 0.05
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

from stock_data import stock_data_path


def load_stock_closes(data_csv: str, code: str) -> pd.DataFrame:
    """读取单只股票日线收盘价，按日期去重排序。"""
    if not os.path.exists(data_csv):
        raise FileNotFoundError(f"行情文件不存在: {data_csv}")

    usecols = ['代码', '时间', '收盘价(元)']
    df = pd.read_csv(data_csv, usecols=usecols, encoding='utf-8-sig', low_memory=False)
    df = df[df['代码'].astype(str) == str(code)].copy()
    if df.empty:
        raise ValueError(f"未找到股票: {code}")

    df = df.rename(columns={'时间': 'dt', '收盘价(元)': 'close'})
    df['dt'] = pd.to_datetime(df['dt'].astype(str).str[:10])
    df['close'] = pd.to_numeric(df['close'], errors='coerce')
    df = df.dropna(subset=['close'])
    df = df.sort_values('dt').drop_duplicates('dt', keep='last')
    return df.reset_index(drop=True)


DEFAULT_VOL_FALLBACK = 0.02


def rolling_close_vol(closes: pd.Series, window: int) -> pd.Series:
    """单只股票按日的滚动收盘收益率标准差。"""
    ret = closes.pct_change()
    min_periods = max(2, window // 2)
    vol = ret.rolling(window, min_periods=min_periods).std()
    fallback = ret.expanding(min_periods=2).std()
    vol = vol.fillna(fallback)
    vol = vol.where(vol > 0, DEFAULT_VOL_FALLBACK)
    return vol


def estimate_next_range(
    closes: pd.Series,
    *,
    window: int,
    k: float,
) -> tuple[float, float, float]:
    """
    用最近 window 日收盘收益率的标准差估计次日区间。
    返回 (波动率, 预估上涨比例, 预估下跌比例)。
    """
    vol = rolling_close_vol(closes, window).iloc[-1]
    if not np.isfinite(vol) or vol <= 0:
        vol = DEFAULT_VOL_FALLBACK

    up = float(k * vol)
    down = float(k * vol)
    return float(vol), up, down


def compute_vol_bracket_panel(
    data_csv: str,
    *,
    window: int = 20,
    k: float = 1.0,
) -> pd.DataFrame:
    """
    全市场每只股每个交易日：用历史波动率生成动态止盈/止损比例。

    take_profit_pct = k × vol_window
    stop_loss_pct   = k × vol_window
    """
    if not os.path.exists(data_csv):
        raise FileNotFoundError(f"行情文件不存在: {data_csv}")

    usecols = ['代码', '时间', '收盘价(元)']
    df = pd.read_csv(data_csv, usecols=usecols, encoding='utf-8-sig', low_memory=False)
    df = df.rename(columns={'时间': 'dt', '收盘价(元)': 'close'})
    df['dt'] = pd.to_datetime(df['dt'].astype(str).str[:10])
    df['close'] = pd.to_numeric(df['close'], errors='coerce')
    df = df.dropna(subset=['close'])
    df = df.sort_values(['代码', 'dt']).drop_duplicates(['代码', 'dt'], keep='last')

    g = df.groupby('代码', sort=False)['close']
    ret = g.pct_change()
    min_periods = max(2, window // 2)
    vol = ret.groupby(df['代码']).transform(
        lambda x: x.rolling(window, min_periods=min_periods).std()
    )
    vol = vol.fillna(ret.groupby(df['代码']).transform(lambda x: x.expanding(min_periods=2).std()))
    vol = vol.where(vol > 0, DEFAULT_VOL_FALLBACK)

    out = df[['dt', '代码']].copy()
    out['vol'] = vol.values
    out['take_profit_pct'] = (k * out['vol']).astype(float)
    out['stop_loss_pct'] = (k * out['vol']).astype(float)
    out['代码'] = out['代码'].astype(str)
    return out


def decide_action(up_pct: float, down_pct: float, min_upside: float, max_downside: float) -> str:
    if up_pct >= min_upside and down_pct <= max_downside:
        return '买入'
    return '观望'


def run_one(
    data_csv: str,
    code: str,
    *,
    date: str | None,
    window: int,
    k: float,
    min_upside: float,
    max_downside: float,
) -> dict:
    df = load_stock_closes(data_csv, code)
    if date:
        target_dt = pd.Timestamp(date).normalize()
        hist = df[df['dt'] <= target_dt]
        if hist.empty:
            raise ValueError(f"{code} 在 {date} 之前无行情")
    else:
        hist = df
        target_dt = hist['dt'].iloc[-1]

    if len(hist) < 3:
        raise ValueError(f"{code} 历史数据不足（至少 3 个交易日）")

    close_t = float(hist['close'].iloc[-1])
    vol, up_pct, down_pct = estimate_next_range(hist['close'], window=window, k=k)

    pred_high = close_t * (1 + up_pct)
    pred_low = close_t * (1 - down_pct)
    action = decide_action(up_pct, down_pct, min_upside, max_downside)

    return {
        '代码': str(code),
        '日期': target_dt.strftime('%Y-%m-%d'),
        '收盘价': round(close_t, 4),
        f'波动率_{window}日': round(vol, 6),
        'k': k,
        '预估上涨': f'{up_pct:.2%}',
        '预估下跌': f'{down_pct:.2%}',
        '预测最高价': round(pred_high, 4),
        '预测最低价': round(pred_low, 4),
        '建议': action,
        '规则': f'上涨>={min_upside:.0%} 且 下跌<={max_downside:.0%}',
    }


def main() -> int:
    parser = argparse.ArgumentParser(description='单股择时：历史波动率估计次日高低价（办法 A）')
    parser.add_argument('--code', required=True, help='股票代码，如 600588.SH')
    parser.add_argument('--date', default=None, help='决策日（默认用该股票最新交易日）')
    parser.add_argument('--window', type=int, default=20, help='波动率窗口（默认 20 日）')
    parser.add_argument('--k', type=float, default=1.0, help='波动倍数，1.0≈1倍标准差（默认 1.0）')
    parser.add_argument('--min-upside', type=float, default=0.03, help='买入条件：预估上涨至少多少（默认 3%%）')
    parser.add_argument('--max-downside', type=float, default=0.05, help='买入条件：预估下跌至多多少（默认 5%%）')
    parser.add_argument('--data-csv', default=None, help='行情 CSV 路径')
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_csv = args.data_csv or stock_data_path(base_dir)

    try:
        result = run_one(
            data_csv,
            args.code,
            date=args.date,
            window=args.window,
            k=args.k,
            min_upside=args.min_upside,
            max_downside=args.max_downside,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f'错误: {exc}', file=sys.stderr)
        return 1

    print('=' * 50)
    print('单股择时（办法 A：历史波动率）')
    print('=' * 50)
    for key, val in result.items():
        print(f'  {key}: {val}')
    print('=' * 50)
    if result['建议'] == '买入':
        print('说明: 预估明天涨的空间够大，跌的空间可控，可以考虑收盘买入。')
    else:
        print('说明: 预估区间不够理想，建议先观望。')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
