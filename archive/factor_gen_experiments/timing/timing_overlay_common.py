#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
择时内核：两段 future_return 在单笔持仓上按算术累加（与 strategy_v8 一致），不用 (1+r1)(1+r2)-1 复利。

供 factor_train_raw_overlay_timing / factor_predict_overlay_timing 复用，
不修改 factor_train_raw / factor_predict 本体。
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


@dataclass
class OverlayLot:
    """一笔在 entry_dt 收盘建仓、持仓若干交易日的仿真仓位"""

    cohort_id: int
    code: str
    entry_dt: pd.Timestamp
    notional: float  # 该笔分配的资金（元或比例单位）
    seg1_ret: float
    seg2_ret: Optional[float]
    exit_dt: pd.Timestamp
    realized_ret: float
    exit_reason: str


@dataclass
class OverlaySimResult:
    lots: List[OverlayLot]
    cash_series: pd.Series  # cohort 开仓并扣减 deploy 后的账面现金快照
    final_cash: float
    n_cohorts_opened: int
    skipped_index_up: int
    skipped_no_slot: int
    skipped_no_fwd: int


def _normalize_dt(x) -> pd.Timestamp:
    return pd.Timestamp(x).normalize()


def forecast_ret_for_trade(
    entry_dt: pd.Timestamp,
    code: str,
    fwd_map: Mapping[Tuple[str, pd.Timestamp], float],
    trade_dates: Sequence[pd.Timestamp],
    dt_to_idx: Mapping[pd.Timestamp, int],
    hold_days: int,
) -> Tuple[Optional[float], Optional[float]]:
    """entry_dt=T 建仓：第一段为 (T,T+1] 收盘收益即 factor 行的 future_return@T；
    第二段为因子行 @ T+1 的 future_return。若任一缺失返回 None"""
    dt0 = _normalize_dt(entry_dt)
    i0 = dt_to_idx.get(dt0)
    if i0 is None:
        return None, None
    if i0 + hold_days >= len(trade_dates):
        return None, None
    dt1 = trade_dates[i0 + 1]
    seg1 = fwd_map.get((str(code), dt0))
    if seg1 is None or not np.isfinite(seg1):
        return None, None
    if hold_days <= 1:
        return float(seg1), None
    seg2 = fwd_map.get((str(code), dt1))
    if seg2 is None or not np.isfinite(seg2):
        return float(seg1), None
    return float(seg1), float(seg2)


def realized_trade_return(
    seg1: float,
    seg2: Optional[float],
    *,
    stop_cum: float,
    hold_days: int,
) -> Tuple[float, str]:
    """两段均为收盘到收盘的简单收益（小数）。
    stop_cum: 累计阈值，例如 -0.04；第二段后与第一段按算术相加比较止损/到期（strategy_v8 口径）。
    hold_days>=2：最多两段；第一段末若 seg1 <= stop_cum 则第一段末离场。"""
    if hold_days <= 1 or seg2 is None:
        return float(seg1), "持有1段"
    c1 = float(seg1)
    if c1 <= stop_cum:
        return c1, "第1段止损"
    c2 = float(seg2)
    simple_sum = c1 + c2
    if simple_sum <= stop_cum:
        return simple_sum, "第2段末累计止损"
    return simple_sum, f"期满{hold_days}段"


def simulate_timing_overlay(
    *,
    trade_dates: Sequence[pd.Timestamp],
    picks_by_dt: Mapping[pd.Timestamp, List[str]],
    fwd_map: Mapping[Tuple[str, pd.Timestamp], float],
    index_ret_by_dt: Mapping[pd.Timestamp, float],
    top_k: int,
    hold_days: int,
    stop_cum: float,
    deploy_fraction: float,
    initial_cash: float = 1.0,
    allow_same_code_overlap: bool = False,
) -> OverlaySimResult:
    """
    择时规则：只有 index_ret[dt] < 0 的交易日才可开新 cohort。
    picks_by_dt[dt] 为该日线性预测候选代码（已排序）；每 cohort 至多 top_k 只，
    单只分配 deploy_cash / 实际开仓只数。
    现金流：卖出的资金在「最后一段收盘完成后的下一个交易日」划入账面。
    默认：资金到账并释放代码前不重买同名股票。
    """
    td = [_normalize_dt(d) for d in trade_dates]
    dt_to_idx = {d: i for i, d in enumerate(td)}
    cash = float(initial_cash)
    lots: List[OverlayLot] = []
    cohort_id = 0
    skipped_index_up = 0
    skipped_no_slot = 0
    skipped_no_fwd = 0
    snapshot_after_open: Dict[pd.Timestamp, float] = {}

    cash_in_schedule: Dict[int, List[float]] = defaultdict(list)
    blocked_until: Dict[str, int] = {}
    hd = max(1, int(hold_days))

    def try_plan(code_s: str, ei: int) -> Optional[tuple]:
        nonlocal skipped_no_fwd
        seg1, seg2 = forecast_ret_for_trade(td[ei], code_s, fwd_map, td, dt_to_idx, hd)
        if seg1 is None:
            skipped_no_fwd += 1
            return None
        if hd <= 1 or seg2 is None:
            r_trade, reason = realized_trade_return(seg1, None, stop_cum=stop_cum, hold_days=1)
            n_seg = 1
        else:
            r_trade, reason = realized_trade_return(seg1, seg2, stop_cum=stop_cum, hold_days=hd)
            if '第1段止损' in reason:
                n_seg = 1
            else:
                n_seg = 2

        last_close_idx = ei + n_seg  # ei 建仓日；n 段后最后一笔收益的收盘在日 ei+n_seg
        if last_close_idx >= len(td):
            skipped_no_fwd += 1
            return None
        cash_avail_idx = last_close_idx + 1
        return (
            str(code_s),
            float(seg1),
            seg2,
            float(r_trade),
            reason,
            last_close_idx,
            cash_avail_idx,
            n_seg,
        )

    for idx, dt in enumerate(td):
        for inc in cash_in_schedule.pop(idx, []):
            cash += float(inc)

        ix_ret = index_ret_by_dt.get(dt)
        idx_ok = ix_ret is not None and np.isfinite(float(ix_ret)) and float(ix_ret) < 0
        if not idx_ok:
            skipped_index_up += 1
            continue

        raw_list = picks_by_dt.get(dt) or []
        cand = []
        for c in raw_list:
            sc = str(c)
            if not allow_same_code_overlap:
                if idx < blocked_until.get(sc, 0):
                    continue
            cand.append(sc)
            if len(cand) >= top_k:
                break
        if not cand:
            skipped_no_slot += 1
            continue

        df_frac = float(np.clip(deploy_fraction, 0.0, 1.0))
        deploy_cash = cash * df_frac
        if deploy_cash <= 0:
            skipped_no_slot += 1
            continue

        ei = dt_to_idx[dt]
        reserved = []
        for code_s in cand:
            tpl = try_plan(code_s, ei)
            if tpl is None:
                continue
            reserved.append(tpl)

        if not reserved:
            continue

        per_stock = deploy_cash / len(reserved)
        cash -= deploy_cash
        payouts_by_idx_tmp: Dict[int, List[float]] = defaultdict(list)

        for code_s, seg1, seg2, r_trade, reason, last_close_idx, cash_avail_idx, _ns in reserved:
            payout = per_stock * (1.0 + float(r_trade))
            exit_dt_vis = td[last_close_idx]
            lots.append(
                OverlayLot(
                    cohort_id=cohort_id,
                    code=code_s,
                    entry_dt=dt,
                    notional=float(per_stock),
                    seg1_ret=float(seg1),
                    seg2_ret=seg2,
                    exit_dt=_normalize_dt(exit_dt_vis),
                    realized_ret=float(r_trade),
                    exit_reason=reason,
                ),
            )
            if cash_avail_idx < len(td):
                payouts_by_idx_tmp[cash_avail_idx].append(payout)
            else:
                cash += payout
            if not allow_same_code_overlap:
                pu = blocked_until.get(code_s, 0)
                blocked_until[code_s] = max(int(pu), int(cash_avail_idx))

        for kix, lst in payouts_by_idx_tmp.items():
            cash_in_schedule[kix].extend(lst)

        cohort_id += 1
        snapshot_after_open[dt] = cash

    for leftovers in cash_in_schedule.values():
        cash += sum(leftovers)

    return OverlaySimResult(
        lots=lots,
        cash_series=pd.Series(snapshot_after_open),
        final_cash=cash,
        n_cohorts_opened=cohort_id,
        skipped_index_up=skipped_index_up,
        skipped_no_slot=skipped_no_slot,
        skipped_no_fwd=skipped_no_fwd,
    )


def normalized_stop_loss_fraction(stop_loss_arg: float) -> float:
    """|x|>1 视为百分点（4 -> -4%）；|x|<=1 视为小数 |-x|（如 0.04 将得到 -4%——不推荐，请直接用 4）。"""
    v = float(stop_loss_arg)
    if abs(v) <= 1.0:
        return -abs(v)
    return -abs(v) / 100.0


def baseline_daily_mean_returns(combined_df: pd.DataFrame) -> Tuple[pd.Series, float]:
    """与 factor_predict 一致：每日 top 组合等权的 future_return 均值"""
    if combined_df is None or combined_df.empty or 'future_return' not in combined_df.columns:
        return pd.Series(dtype=float), float('nan')
    m = combined_df.groupby('dt')['future_return'].mean().sort_index()
    return m, float(np.nanmean(m.values)) if len(m) else float('nan')


def fwd_map_future_return_panel(factor_df: pd.DataFrame) -> Dict[Tuple[str, pd.Timestamp], float]:
    """(代码, dt) -> 次日收益 future_return"""
    lut: Dict[Tuple[str, pd.Timestamp], float] = {}
    cols_req = {'代码', 'dt', 'future_return'}
    if factor_df is None or not cols_req.issubset(factor_df.columns):
        return lut
    sub = factor_df[list(cols_req)].dropna(subset=['future_return'])
    for _, r in sub.iterrows():
        d = _normalize_dt(r['dt'])
        lut[(str(r['代码']), d)] = float(r['future_return'])
    return lut


def index_pct_map(index_series: pd.Series) -> Dict[pd.Timestamp, float]:
    if index_series is None or len(index_series) == 0:
        return {}
    out: Dict[pd.Timestamp, float] = {}
    for dt, val in index_series.items():
        d = _normalize_dt(dt)
        try:
            v = float(val)
        except (TypeError, ValueError):
            continue
        if np.isfinite(v):
            out[d] = v
    return out


def picks_by_dt_from_combined_sorted(combined_df: pd.DataFrame) -> Dict[pd.Timestamp, List[str]]:
    """每日按 predicted_future_return 降序的全部代码序列"""
    out: Dict[pd.Timestamp, List[str]] = {}
    if combined_df is None or combined_df.empty or 'predicted_future_return' not in combined_df.columns:
        return out
    for dt, g in combined_df.groupby('dt'):
        g2 = g.sort_values('predicted_future_return', ascending=False)
        out[_normalize_dt(dt)] = [str(x) for x in g2['代码'].tolist()]
    return out


def summarize_overlay_vs_baseline(combined_df: pd.DataFrame, sim: OverlaySimResult, initial_capital: float) -> Tuple[str, str]:
    baseline_series, baseline_mean_day = baseline_daily_mean_returns(combined_df)
    b_sum = ""
    if len(baseline_series):
        agg = baseline_series.dropna().sum()
        b_sum = (
            f"基准(每日换股 top 等权) 区间内 future_return 简单加总(未扣费): {agg:.4%}; "
            f"日均均值: {baseline_mean_day:.4%}; 交易日={len(baseline_series)}。"
        )
    total_ret_pct = sim.final_cash / float(initial_capital) - 1.0 if initial_capital else float('nan')
    o_sum = (
        f"择时叠加: cohort 开仓 {sim.n_cohorts_opened} 次, "
        f"末端现金={sim.final_cash:.6f} (倍数 {sim.final_cash / initial_capital:.4f}x), "
        f"单笔 lot 数={len(sim.lots)}；"
        f"指数非跌跳过日数={sim.skipped_index_up}, "
        f"无候选跳过={sim.skipped_no_slot}, fwd 缺失跳过={sim.skipped_no_fwd}。"
    )
    return b_sum, o_sum
