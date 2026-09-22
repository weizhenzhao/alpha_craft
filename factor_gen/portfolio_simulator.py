#!/usr/bin/env python3
"""100 万台账级持仓模拟器：回放生产预测 CSV 的每日 top-K 选股。

模式：
- --mode ndays（默认）：N 仓轮动。信号日 T 收盘出预测，T+1 开盘买入，持有 N 个交易日后
  开盘卖出（N=1 → T+2 开盘卖），与生产 --future-days N 口径对齐。
- --mode week：自然周周期。按交易日历的 ISO 日历周分段，每段首日（通常周一，遇节假日顺延
  为节后首个交易日）开盘买入上一交易日信号 top-K；段末（通常周五，遇节假日提前为节前
  最后交易日）收盘价全部清仓。跨节长假会把相邻周切成独立短周期，节前自动清仓规避
  节日隔夜风险。
- --mode timing：个股择时退出。每笔持仓独立应用 止损/止盈/移动止损/LLT/RSRS，
  触发即提前卖；未触发则持有至 max_hold 个交易日到期开盘卖出。

台账（round-trip，每笔完整交易一行，输出 CSV）：
  预测时间(signal_date) / 预测分数
  买入时间 / 买入价 / 手数 / 股数 / 买入金额 / 买入费用
  卖出时间 / 卖出价 / 卖出金额 / 卖出费用
  持有交易日 / 净盈亏(元) / 净收益率(%) / 备注
week 模式额外输出每周期的汇总行（周期标签/信号日/买入日/卖出日/手数/金额/费用/盈亏）。

A 股真实约束：100 股整手、佣金万3(最低5元) + 过户费万0.1(双边)、印花税万5(仅卖出)；
停牌：买入日停牌跳过该票；卖出日停牌顺延至复牌首日开盘卖出。

用法：
  python3 factor_gen/portfolio_simulator.py --universe csi300 --mode ndays --holding-days 1,2,3,5
  python3 factor_gen/portfolio_simulator.py --universe csi300 --mode week --top 5
  python3 factor_gen/portfolio_simulator.py --universe csi300 --mode timing --max-hold 2 --stop-pct 0.05 --take-pct 0.08
  python3 factor_gen/portfolio_simulator.py --universe csi300 --mode timing --timing-sweep
  python3 factor_gen/portfolio_simulator.py --universe csi300 --mode timing --exit-rule llt --max-hold 3
  python3 factor_gen/portfolio_simulator.py --universe csi300 --mode timing --exit-rule rsrs --max-hold 3
  python3 factor_gen/portfolio_simulator.py --universe csi300 --mode timing --exit-rule pct --take-pct 0.05 --index-filter ma20

  VOTE2（换手率+成交额变化率+大盘MA60 投票）。
  python3 factor_gen/portfolio_simulator.py --mode timing --exit-rule llt --max-hold 2 --take-pct 0.05 --top 5 --capital 1000000 --money-flow-diff --composite-diff-period 20 --out-dir data/sim_mb_diff20 2>&1 | tail -40

  python3 factor_gen/portfolio_simulator.py --mode timing --exit-rule pct --max-hold 2 --take-pct 0.05 --top 5 --capital 1000000 --vote2-gate --vote2-vote 2 --out-dir data/sim_vote2_new 2>&1 | tail -40

  python3 factor_gen/portfolio_simulator.py --mode timing --exit-rule pct --max-hold 2 --take-pct 0.05 --top 5 --capital 1000000 --vote2-gate --vote2-vote 2 --out-dir data/sim_vote2_new

  python3 factor_gen/portfolio_simulator.py --mode timing --exit-rule pct --max-hold 2 --take-pct 0.05 --top 5 --capital 1000000 --out-dir data/sim_no_gate_new 
"""
from __future__ import annotations

import os
import sys
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_BASE_DIR = _SCRIPT_DIR
for _up in range(5):
    if os.path.isdir(os.path.join(_BASE_DIR, "factor_gen")):
        break
    _p = os.path.dirname(_BASE_DIR)
    if _p == _BASE_DIR:
        break
    _BASE_DIR = _p

COMMISSION = 3e-4        # 佣金 万分之三
MIN_COMMISSION = 5.0     # 最低佣金 5 元
TRANSFER = 1e-5          # 过户费 万分之零点一（双边，简化为沪深都收）
STAMP = 5e-4             # 印花税 万分之五（仅卖出）
LOT = 100                # 一手 100 股

TRADE_COLS = [
    "trade_id", "period", "slot", "code", "name", "signal_date", "predict_score",
    "buy_date", "buy_price", "lots", "shares", "buy_amount", "buy_fee",
    "sell_date", "sell_price", "sell_amount", "sell_fee", "hold_days",
    "net_pnl", "ret_pct", "note",
]

# 台账 CSV 中文表头（仅写出时重命名，内部逻辑仍用英文 key）
TRADE_COLS_CN = {
    "trade_id": "交易编号", "period": "周期", "slot": "仓位",
    "code": "股票代码", "name": "股票名称",
    "signal_date": "信号日期", "predict_score": "预测分数",
    "buy_date": "买入日期", "buy_price": "买入价格", "lots": "手数",
    "shares": "股数", "buy_amount": "买入金额", "buy_fee": "买入费用",
    "sell_date": "卖出日期", "sell_price": "卖出价格",
    "sell_amount": "卖出金额", "sell_fee": "卖出费用",
    "hold_days": "持有交易日", "net_pnl": "净盈亏",
    "ret_pct": "净收益率(%)", "note": "备注",
}


# ----------------- QuantsPlaybook 研报择时方法（LLT / RSRS / 指数门控） -----------------

def cal_LLT(price: np.ndarray, alpha: float) -> np.ndarray:
    """低延迟趋势线 LLT（广发《低延迟趋势线与交易择时》）。

    二阶 IIR 滤波器，延迟显著低于同阶均线；alpha = 2/(d+1) 由 d 个交易日确定。
    """
    LLT = np.full(len(price), np.nan)
    if len(price) < 3:
        return LLT
    p = np.asarray(price, dtype=float)
    LLT[0], LLT[1] = p[0], p[1]
    a = alpha
    for i in range(2, len(p)):
        LLT[i] = ((a - a * a / 4) * p[i]
                  + (a * a / 2) * p[i - 1]
                  - (a - 3 * a * a / 4) * p[i - 2]
                  + 2 * (1 - a) * LLT[i - 1]
                  - (1 - a) ** 2 * LLT[i - 2])
    return LLT


def calc_llt_turn_series(close_p: pd.DataFrame, d: int) -> pd.DataFrame:
    """个股 LLT 拐头标记（1=向上, -1=向下, 0=数据不足），用截至当日的收盘价（无未来函数）。"""
    alpha = 2.0 / (d + 1)
    out = {}
    for code in close_p.columns:
        p = close_p[code].ffill().values
        n = len(p)
        turn = np.zeros(n, dtype=float)
        if n > d + 2:
            llt = cal_LLT(p, alpha)
            diff = np.diff(llt)
            turn[1:] = np.where(diff > 0, 1.0, np.where(diff < 0, -1.0, 0.0))
            turn[:d + 1] = 0.0
        out[code] = turn
    return pd.DataFrame(out, index=close_p.index)


def calc_rsrs_series(high_p: pd.DataFrame, low_p: pd.DataFrame, window: int = 18,
                     zscore_window: int = 240) -> pd.DataFrame:
    """RSRS（光大《基于阻力支撑相对强度 RSRS 的市场时机选择》/中金 QRS）：
    high = alpha + beta * low 滚动回归 beta 的时序 zscore。
    zscore 显著为负 → 支撑失守/趋势转弱。均用截至当日数据（无未来函数）。
    """
    codes = high_p.columns
    beta_all = pd.DataFrame(index=high_p.index, columns=codes, dtype=float)
    h_arr = high_p.values.astype(float)
    l_arr = low_p.values.astype(float)
    for j, code in enumerate(codes):
        h = h_arr[:, j]
        l = l_arr[:, j]
        beta = np.full(len(h), np.nan)
        for i in range(window - 1, len(h)):
            hh = h[i - window + 1:i + 1]
            ll = l[i - window + 1:i + 1]
            if np.isnan(hh).any() or np.isnan(ll).any():
                continue
            var_l = np.var(ll)
            if var_l == 0:
                continue
            beta[i] = np.cov(ll, hh, bias=True)[0, 1] / var_l
        beta_all[code] = beta
    roll = beta_all.rolling(zscore_window, min_periods=60)
    return (beta_all - roll.mean()) / roll.std()


def index_ma_gate(universe: str, n: int = 20) -> dict:
    """指数均线门控（趋势过滤）：指数收盘 >= MA(n) 允许新开仓，否则 gate=False。"""
    csv = os.path.join(_BASE_DIR, "data", f"{universe}_jq", f"{universe}_jq_index_daily.csv")
    idx = pd.read_csv(csv, encoding="utf-8-sig")
    col = "trade_date" if "trade_date" in idx.columns else idx.columns[0]
    idx[col] = idx[col].astype(str)
    idx = idx.sort_values(col)
    ma = idx["close"].rolling(n).mean()
    gate = pd.Series((idx["close"] >= ma).values, index=idx[col].values)
    return gate.to_dict()


def sentiment_gate(universe: str, threshold: float = 0.8, roll: int = 1000,
                   mode: str = "and") -> dict:
    """大盘情绪门控（减仓）：融资余额 / 100-20动量 处于历史高位 → 禁止开新仓。

    复现 sentiment_timing_study 的两条结论：
      - 融资余额高位 → 未来大盘涨得少（杠杆亢奋见顶信号）
      - 100-20动量高位 → 均值回归（涨太多要歇）
    mode="and"：两个信号同时高位才拦截（保守，少空仓）
    mode="or"：任一信号高位就拦截（激进，多空仓）
    """
    sent_csv = os.path.join(_BASE_DIR, "data", f"{universe}_jq", f"{universe}_sentiment_daily.csv")
    idx_csv = os.path.join(_BASE_DIR, "data", f"{universe}_jq", f"{universe}_jq_index_daily.csv")
    if not os.path.exists(sent_csv):
        raise FileNotFoundError(f"情绪数据不存在: {sent_csv}（目前仅 csi300 有 sentiment_daily.csv）")
    if not os.path.exists(idx_csv):
        raise FileNotFoundError(f"指数数据不存在: {idx_csv}")

    sent = pd.read_csv(sent_csv, encoding="utf-8-sig")
    sent["交易日期"] = pd.to_datetime(sent["交易日期"]).dt.strftime("%Y-%m-%d")
    sent = sent.sort_values("交易日期").reset_index(drop=True)

    idx = pd.read_csv(idx_csv, encoding="utf-8-sig")
    col = "trade_date" if "trade_date" in idx.columns else idx.columns[0]
    idx[col] = idx[col].astype(str)
    idx = idx.sort_values(col).reset_index(drop=True)

    # 融资余额滚动分位（与 sentiment_timing_study.rolling_quantile_bin 同口径）
    margin = pd.to_numeric(sent["融资余额(亿元)"], errors="coerce")
    min_p = int(roll * 0.8)
    margin_q = margin.rolling(roll, min_periods=min_p).apply(
        lambda x: (x.iloc[:-1] < x.iloc[-1]).mean(), raw=False)

    # 100-20 动量 = close.shift(20)/close.shift(100) - 1，再取滚动分位
    close = pd.to_numeric(idx["close"], errors="coerce")
    mom = close.shift(20) / close.shift(100) - 1
    mom_q = mom.rolling(roll, min_periods=min_p).apply(
        lambda x: (x.iloc[:-1] < x.iloc[-1]).mean(), raw=False)

    # 按日期对齐动量分位到 sentiment 时间轴
    mom_map = dict(zip(idx[col], mom_q))
    mom_aligned = sent["交易日期"].map(mom_map)

    gate = {}
    for i, d in enumerate(sent["交易日期"]):
        mq = float(margin_q.iloc[i]) if i < len(margin_q) else np.nan
        tq = float(mom_aligned.iloc[i]) if i < len(mom_aligned) else np.nan
        if pd.isna(mq) or pd.isna(tq):
            gate[d] = True  # 数据不足时不拦截
        else:
            m_hi = mq >= threshold
            t_hi = tq >= threshold
            block = (m_hi and t_hi) if mode == "and" else (m_hi or t_hi)
            gate[d] = not block

    n_block = sum(1 for v in gate.values() if not v)
    print(f"  情绪门控({mode}, {threshold*100:.0f}%): 融资余额+动量 "
          f"{'同时' if mode=='and' else '任一'}高位 → 禁止开仓，"
          f"拦截 {n_block}/{len(gate)} 天 ({100*n_block/len(gate):.1f}%)", flush=True)
    return gate


def money_flow_gate(universe: str, threshold: float = 0.1, roll: int = 1000) -> dict:
    """融资资金流向门控：融资净买入占比趋势下行 → 禁止开仓。

    用融资净买入占比（融资净买入额/成交额）的 MA20-MA60 差值的滚动分位判断趋势：
      diff = MA20(ratio) - MA60(ratio)，再取滚动 roll 日分位
      diff 分位 <= threshold → 融资杠杆资金边际流出，禁止开仓

    依据 sentiment_timing_study 结论：
      - 融资净买入占比均线法 Spearman=0.115（所有指标最高），趋势上行→未来收益高
      - 2026-07 大跌时其 diff 分位精准跌到 0，能拦住大跌（主力净流入占比则滞后在中高位）
    和 sentiment_gate 的区别：
      - sentiment_gate 看融资余额存量高位（长期高位会整年空仓）
      - money_flow_gate 看融资净买入流量趋势（流量会均值回归，不会长期极端）
    """
    sent_csv = os.path.join(_BASE_DIR, "data", f"{universe}_jq", f"{universe}_sentiment_daily.csv")
    if not os.path.exists(sent_csv):
        raise FileNotFoundError(f"情绪数据不存在: {sent_csv}")

    sent = pd.read_csv(sent_csv, encoding="utf-8-sig")
    sent["交易日期"] = pd.to_datetime(sent["交易日期"]).dt.strftime("%Y-%m-%d")
    sent = sent.sort_values("交易日期").reset_index(drop=True)

    # 融资净买入占比 = 融资净买入额(亿元) / 成交额(亿元)
    fin_net = pd.to_numeric(sent.get("融资净买入额(亿元)"), errors="coerce")
    money = pd.to_numeric(sent["成交额(亿元)"], errors="coerce")
    ratio = fin_net / money

    # 均线法：diff = MA20 - MA60（与 sentiment_timing_study.method_ma 同口径）
    diff = ratio.rolling(20).mean() - ratio.rolling(60).mean()

    # diff 滚动分位
    min_p = int(roll * 0.8)
    diff_q = diff.rolling(roll, min_periods=min_p).apply(
        lambda x: (x.iloc[:-1] < x.iloc[-1]).mean(), raw=False)

    gate = {}
    for i, d in enumerate(sent["交易日期"]):
        q = float(diff_q.iloc[i]) if i < len(diff_q) else np.nan
        if pd.isna(q):
            gate[d] = True  # 数据不足时不拦截
        else:
            gate[d] = q >= threshold  # 分位 >= threshold 才允许开仓

    n_block = sum(1 for v in gate.values() if not v)
    print(f"  融资资金门控: 融资净买入占比 MA20-MA60 差值分位 <= {threshold*100:.0f}% → 禁止开仓，"
          f"拦截 {n_block}/{len(gate)} 天 ({100*n_block/len(gate):.1f}%)", flush=True)
    return gate


def money_flow_diff_gate(universe: str, diff_period: int = 1) -> dict:
    """融资资金流向门控（diff变化方向法）：diff(MA20-MA60)的差分判断趋势方向。

    diff = MA20(融资净买入占比) - MA60(融资净买入占比)
    diff_change = diff - diff.shift(diff_period)  ← diff的变化方向（导数）
    diff_change > 0 → diff在上升 → 趋势在改善 → 允许开仓
    diff_change <= 0 → diff在下降 → 趋势在恶化 → 空仓

    diff_period=1: 1日差分（敏感但翻转频繁）
    diff_period=20: 20日差分（稳定，约每月翻转1次）
    """
    sent_csv = os.path.join(_BASE_DIR, "data", f"{universe}_jq", f"{universe}_sentiment_daily.csv")
    if not os.path.exists(sent_csv):
        raise FileNotFoundError(f"情绪数据不存在: {sent_csv}")

    sent = pd.read_csv(sent_csv, encoding="utf-8-sig")
    sent["交易日期"] = pd.to_datetime(sent["交易日期"]).dt.strftime("%Y-%m-%d")
    sent = sent.sort_values("交易日期").reset_index(drop=True)

    fin_net = pd.to_numeric(sent.get("融资净买入额(亿元)"), errors="coerce")
    money = pd.to_numeric(sent["成交额(亿元)"], errors="coerce")
    ratio = fin_net / money
    diff = ratio.rolling(20).mean() - ratio.rolling(60).mean()
    diff_change = diff - diff.shift(diff_period)

    gate = {}
    for i, d in enumerate(sent["交易日期"]):
        v = diff_change.iloc[i]
        gate[d] = (v > 0) if not pd.isna(v) else True

    n_block = sum(1 for v in gate.values() if not v)
    print(f"  融资资金门控(diff变化法, {diff_period}日差分): diff变化 <= 0 → 空仓，"
          f"拦截 {n_block}/{len(gate)} 天 ({100*n_block/len(gate):.1f}%)", flush=True)
    return gate


def index_ma_trend_gate(universe: str, ma: int = 60) -> dict:
    """大盘均线趋势门控：沪深300收盘价 > MA(ma) → 可交易，< MA(ma) → 空仓。

    经典趋势过滤：大盘在均线上方=上升趋势→允许交易；在均线下方=下降趋势→空仓。
    用于过滤融资客抄底导致的误判（如2022年大盘跌但融资净买入上升）。
    """
    idx_csv = os.path.join(_BASE_DIR, "data", f"{universe}_jq", f"{universe}_jq_index_daily.csv")
    if not os.path.exists(idx_csv):
        raise FileNotFoundError(f"指数数据不存在: {idx_csv}")

    idx = pd.read_csv(idx_csv, encoding="utf-8-sig")
    idx["trade_date"] = pd.to_datetime(idx["trade_date"]).dt.strftime("%Y-%m-%d")
    idx = idx.sort_values("trade_date").reset_index(drop=True)
    close = pd.to_numeric(idx["close"], errors="coerce")
    ma_line = close.rolling(ma).mean()

    gate = {}
    for i, d in enumerate(idx["trade_date"]):
        v = close.iloc[i]
        m = ma_line.iloc[i]
        gate[d] = (not pd.isna(v) and not pd.isna(m) and v > m) if not (pd.isna(v) or pd.isna(m)) else True

    n_block = sum(1 for v in gate.values() if not v)
    print(f"  大盘MA{ma}趋势门控: 沪深300 < MA{ma} → 空仓，"
          f"拦截 {n_block}/{len(gate)} 天 ({100*n_block/len(gate):.1f}%)", flush=True)
    return gate


def composite_diff_gate(universe: str, vote_n: int = 2, diff_period: int = 1) -> dict:
    """三指标融合门控（diff变化方向法）：diff(MA20-MA60)的1日差分判断趋势方向。

    对每个指标算 diff = MA20 - MA60，再算 diff 的1日差分（导数）：
      融资净买入占比（正相关）：diff上升 → 开仓
      融资余额（负相关）：    diff下降 → 开仓
      100-20动量（负相关）：  diff下降 → 开仓

    投票 >= vote_n → 可交易，< vote_n → 空仓
    """
    sent_csv = os.path.join(_BASE_DIR, "data", f"{universe}_jq", f"{universe}_sentiment_daily.csv")
    if not os.path.exists(sent_csv):
        raise FileNotFoundError(f"情绪数据不存在: {sent_csv}")

    sent = pd.read_csv(sent_csv, encoding="utf-8-sig")
    sent["交易日期"] = pd.to_datetime(sent["交易日期"]).dt.strftime("%Y-%m-%d")
    sent = sent.sort_values("交易日期").reset_index(drop=True)

    idx_csv = os.path.join(_BASE_DIR, "data", f"{universe}_jq", f"{universe}_jq_index_daily.csv")
    idx = pd.read_csv(idx_csv, encoding="utf-8-sig")
    idx["trade_date"] = pd.to_datetime(idx["trade_date"]).dt.strftime("%Y-%m-%d")
    idx = idx.rename(columns={"trade_date": "交易日期", "close": "指数收盘"})
    sent = sent.merge(idx[["交易日期", "指数收盘"]], on="交易日期", how="inner")

    close = pd.to_numeric(sent["指数收盘"], errors="coerce")
    amt = pd.to_numeric(sent["成交额(亿元)"], errors="coerce")
    fin_net = pd.to_numeric(sent.get("融资净买入额(亿元)"), errors="coerce")
    fin_bal = pd.to_numeric(sent["融资余额(亿元)"], errors="coerce")
    mom = close.shift(20) / close.shift(100) - 1

    # 三个指标的 diff = MA20 - MA60
    diff1 = (fin_net / amt).rolling(20).mean() - (fin_net / amt).rolling(60).mean()
    diff2 = fin_bal.rolling(20).mean() - fin_bal.rolling(60).mean()
    diff3 = mom.rolling(20).mean() - mom.rolling(60).mean()

    # diff 的1日差分（导数）
    dc1 = diff1 - diff1.shift(diff_period)
    dc2 = diff2 - diff2.shift(diff_period)
    dc3 = diff3 - diff3.shift(diff_period)

    # 信号（1=开仓）
    sig1 = (dc1 > 0).astype(int)   # 融资净买入占比：diff上升→开仓
    sig2 = (dc2 < 0).astype(int)   # 融资余额：diff下降→开仓
    sig3 = (dc3 < 0).astype(int)   # 100-20动量：diff下降→开仓

    vote = sig1 + sig2 + sig3

    gate = {}
    for i, d in enumerate(sent["交易日期"]):
        v = int(vote.iloc[i]) if i < len(vote) else 3
        if pd.isna(vote.iloc[i]) if i < len(vote) else False:
            gate[d] = True
        else:
            gate[d] = v >= vote_n

    n_block = sum(1 for v in gate.values() if not v)
    print(f"  三指标融合门控(diff变化法, {diff_period}日差分, 投票>={vote_n}): "
          f"空仓 {n_block}/{len(gate)} 天 ({100*n_block/len(gate):.1f}%)", flush=True)
    return gate


def vote2_gate(universe: str, diff_period: int = 20, ma: int = 60, vote_n: int = 2,
               use_macd: bool = False) -> dict:
    """VOTE2 投票门控：换手率(估) + 成交额变化率 + 大盘MA60 (+ 大盘MACD)，>=vote_n票同意才可交易。

    门控1：换手率(估) diff(MA20-MA60) diff_period日变化 > 0 → 量能趋势改善
    门控2：成交额变化率 diff(MA20-MA60) diff_period日变化 > 0 → 资金趋势改善
    门控3：大盘收盘价 > MA(ma) → 价格在均线上方
    门控4（可选）：大盘MACD DIF > DEA → 金叉，多头趋势

    投票 >= vote_n → 可交易，< vote_n → 空仓
    """
    sent_csv = os.path.join(_BASE_DIR, "data", f"{universe}_jq", f"{universe}_sentiment_daily.csv")
    if not os.path.exists(sent_csv):
        raise FileNotFoundError(f"情绪数据不存在: {sent_csv}")

    sent = pd.read_csv(sent_csv, encoding="utf-8-sig")
    sent["交易日期"] = pd.to_datetime(sent["交易日期"]).dt.strftime("%Y-%m-%d")
    sent = sent.sort_values("交易日期").reset_index(drop=True)

    idx_csv = os.path.join(_BASE_DIR, "data", f"{universe}_jq", f"{universe}_jq_index_daily.csv")
    idx = pd.read_csv(idx_csv, encoding="utf-8-sig")
    idx["trade_date"] = pd.to_datetime(idx["trade_date"]).dt.strftime("%Y-%m-%d")
    idx = idx.rename(columns={"trade_date": "交易日期", "close": "指数收盘"})
    sent = sent.merge(idx[["交易日期", "指数收盘"]], on="交易日期", how="inner")

    close = pd.to_numeric(sent["指数收盘"], errors="coerce")
    amt = pd.to_numeric(sent["成交额(亿元)"], errors="coerce")

    # 换手率(估) = 成交额 / 总市值
    panel_csv = os.path.join(_BASE_DIR, "data", f"{universe}_jq", f"{universe}_jq_stock_daily.csv")
    panel = pd.read_csv(panel_csv, usecols=["dt", "总市值(万元)"], encoding="utf-8-sig")
    panel["dt"] = pd.to_datetime(panel["dt"].astype(str).str[:10]).dt.strftime("%Y-%m-%d")
    mktcap = panel.groupby("dt")["总市值(万元)"].sum() / 1e4  # 亿元
    sent["_mktcap"] = sent["交易日期"].map(mktcap)
    turnover = amt / sent["_mktcap"]

    # 成交额变化率 = 成交额 / 60日均额 - 1
    amt_change = amt / amt.rolling(60).mean() - 1

    # 门控1：换手率 diff(MA20-MA60) diff_period日变化 > 0
    diff1 = turnover.rolling(20).mean() - turnover.rolling(60).mean()
    dc1 = diff1 - diff1.shift(diff_period)
    sig1 = (dc1 > 0).astype(int)

    # 门控2：成交额变化率 diff(MA20-MA60) diff_period日变化 > 0
    diff2 = amt_change.rolling(20).mean() - amt_change.rolling(60).mean()
    dc2 = diff2 - diff2.shift(diff_period)
    sig2 = (dc2 > 0).astype(int)

    # 门控3：大盘 close > MA(ma)
    ma_line = close.rolling(ma).mean()
    sig3 = (close > ma_line).astype(int)

    vote = sig1 + sig2 + sig3

    # 门控4（可选）：大盘MACD DIF > DEA → 金叉
    if use_macd:
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        dif = ema12 - ema26
        dea = dif.ewm(span=9, adjust=False).mean()
        sig4 = (dif > dea).astype(int)
        vote = vote + sig4

    gate = {}
    for i, d in enumerate(sent["交易日期"]):
        v = int(vote.iloc[i]) if i < len(vote) else 3
        if pd.isna(vote.iloc[i]) if i < len(vote) else False:
            gate[d] = True
        else:
            gate[d] = v >= vote_n

    n_block = sum(1 for v in gate.values() if not v)
    ind_list = f"换手率+成交额变化率+大盘MA{ma}" + ("+MACD" if use_macd else "")
    n_total = 4 if use_macd else 3
    print(f"  VOTE2门控({ind_list}, {diff_period}日差分, 投票>={vote_n}/{n_total}): "
          f"空仓 {n_block}/{len(gate)} 天 ({100*n_block/len(gate):.1f}%)", flush=True)
    return gate


def short_selling_gate(universe: str, threshold: float = 0.15, roll: int = 1000) -> dict:
    """融券余量门控：融券余量趋势下行 → 禁止开仓。

    用融券余量(万股) 的 MA20-MA60 差值的滚动分位判断趋势：
      diff = MA20(余量) - MA60(余量)，再取滚动 roll 日分位
      diff 分位 <= threshold → 做空存量趋势下行，禁止开仓

    依据 sentiment_timing_study 结论：
      - 融券余量均线法 Spearman=+0.175（全部 20 组指标里最高），趋势上行→未来收益好
      - 逻辑：做空的人最终要买回平仓（轧空），做空存量增加 = 未来有买盘
      - 和融资相反：融资是流量好（+0.115）存量差（-0.144），融券是存量好（+0.175）流量差（+0.008）
    """
    sent_csv = os.path.join(_BASE_DIR, "data", f"{universe}_jq", f"{universe}_sentiment_daily.csv")
    if not os.path.exists(sent_csv):
        raise FileNotFoundError(f"情绪数据不存在: {sent_csv}")

    sent = pd.read_csv(sent_csv, encoding="utf-8-sig")
    sent["交易日期"] = pd.to_datetime(sent["交易日期"]).dt.strftime("%Y-%m-%d")
    sent = sent.sort_values("交易日期").reset_index(drop=True)

    # 融券余量(万股) 直接用，存量指标不需要除以成交额
    sec_value = pd.to_numeric(sent.get("融券余量(万股)"), errors="coerce")

    # 均线法：diff = MA20 - MA60（与 sentiment_timing_study.method_ma 同口径）
    diff = sec_value.rolling(20).mean() - sec_value.rolling(60).mean()

    # diff 滚动分位
    min_p = int(roll * 0.8)
    diff_q = diff.rolling(roll, min_periods=min_p).apply(
        lambda x: (x.iloc[:-1] < x.iloc[-1]).mean(), raw=False)

    gate = {}
    for i, d in enumerate(sent["交易日期"]):
        q = float(diff_q.iloc[i]) if i < len(diff_q) else np.nan
        if pd.isna(q):
            gate[d] = True  # 数据不足时不拦截
        else:
            gate[d] = q >= threshold  # 分位 >= threshold 才允许开仓

    n_block = sum(1 for v in gate.values() if not v)
    print(f"  融券余量门控: 融券余量 MA20-MA60 差值分位 <= {threshold*100:.0f}% → 禁止开仓，"
          f"拦截 {n_block}/{len(gate)} 天 ({100*n_block/len(gate):.1f}%)", flush=True)
    return gate


def _rolling_quantile(series, roll: int = 1000):
    """滚动分位：今天的值在过去 roll 天里的排名（0~1）。"""
    min_p = int(roll * 0.8)
    return series.rolling(roll, min_periods=min_p).apply(
        lambda x: (x.iloc[:-1] < x.iloc[-1]).mean(), raw=False)


def composite_gate(universe: str, high_threshold: float = 0.8,
                   low_threshold: float = 0.25, roll: int = 1000,
                   mode: str = "vote", vote_n: int = 2) -> dict:
    """组合情绪门控：4 个有效指标投票判断市场行情。

    每个指标用研究中最有效的方法（参见 sentiment_timing_study）：
      高位减仓（负相关，分位 >= high_threshold 时触发）：
        1. 融资余额 均线法（MA20-MA60 diff 分位）  Spearman=-0.144
        2. 100-20动量 均线法（MA20-MA60 diff 分位） Spearman=-0.116
      低位减仓（正相关，分位 <= low_threshold 时触发）：
        3. 融资净买入占比 均线法（MA20-MA60 diff 分位） Spearman=+0.115
        4. 换手率(估) 分位数法（本身滚动分位）       Spearman=+0.100

    组合模式：
      and  : 4 个都触发才禁止开仓（最保守，拦截少）
      or   : 任一触发就禁止开仓（最激进，拦截多）
      vote : >= vote_n 个触发才禁止开仓（折中，默认 2/4）
    """
    base = os.path.join(_BASE_DIR, "data", f"{universe}_jq")
    sent_csv = os.path.join(base, f"{universe}_sentiment_daily.csv")
    idx_csv = os.path.join(base, f"{universe}_jq_index_daily.csv")
    panel_csv = os.path.join(base, f"{universe}_jq_stock_daily.csv")
    for p in (sent_csv, idx_csv, panel_csv):
        if not os.path.exists(p):
            raise FileNotFoundError(f"数据不存在: {p}")

    sent = pd.read_csv(sent_csv, encoding="utf-8-sig")
    sent["交易日期"] = pd.to_datetime(sent["交易日期"]).dt.strftime("%Y-%m-%d")
    sent = sent.sort_values("交易日期").reset_index(drop=True)
    money = pd.to_numeric(sent["成交额(亿元)"], errors="coerce")

    # 指标1: 融资余额 均线法（高位减仓）
    bal = pd.to_numeric(sent["融资余额(亿元)"], errors="coerce")
    bal_q = _rolling_quantile(bal.rolling(20).mean() - bal.rolling(60).mean(), roll)

    # 指标2: 100-20动量 均线法（高位减仓，需指数收盘）
    idx = pd.read_csv(idx_csv, encoding="utf-8-sig")
    idx["trade_date"] = pd.to_datetime(idx["trade_date"]).dt.strftime("%Y-%m-%d")
    idx = idx.sort_values("trade_date").reset_index(drop=True)
    close = pd.to_numeric(idx["close"], errors="coerce")
    mom = close.shift(20) / close.shift(100) - 1
    mom_q = _rolling_quantile(mom.rolling(20).mean() - mom.rolling(60).mean(), roll)
    sent = sent.merge(pd.DataFrame({"交易日期": idx["trade_date"], "mom_q": mom_q}),
                      on="交易日期", how="left")

    # 指标3: 融资净买入占比 均线法（低位减仓）
    fin_net = pd.to_numeric(sent["融资净买入额(亿元)"], errors="coerce")
    fn_ratio = fin_net / money
    fn_q = _rolling_quantile(fn_ratio.rolling(20).mean() - fn_ratio.rolling(60).mean(), roll)

    # 指标4: 换手率(估) 分位数法（低位减仓，需 panel 总市值）
    panel = pd.read_csv(panel_csv, usecols=["dt", "总市值(万元)"], encoding="utf-8-sig")
    panel["dt"] = pd.to_datetime(panel["dt"].astype(str).str[:10]).dt.strftime("%Y-%m-%d")
    mkt = panel.groupby("dt")["总市值(万元)"].sum() / 1e4  # 亿元
    sent = sent.merge(mkt.rename("总市值亿"), left_on="交易日期", right_index=True, how="left")
    turnover = money / sent["总市值亿"]
    turn_q = _rolling_quantile(turnover, roll)

    # 4 个触发信号（True = 禁止开仓）
    t1 = bal_q >= high_threshold       # 融资余额高位
    t2 = sent["mom_q"] >= high_threshold  # 动量高位
    t3 = fn_q <= low_threshold          # 融资净买入低位
    t4 = turn_q <= low_threshold         # 换手率低位

    triggers = pd.DataFrame({"融资余额高位": t1, "动量高位": t2,
                             "融资净买入低位": t3, "换手率低位": t4})
    if mode == "and":
        block = triggers.all(axis=1)
    elif mode == "or":
        block = triggers.any(axis=1)
    else:  # vote
        block = triggers.sum(axis=1) >= vote_n

    gate = {}
    for i, d in enumerate(sent["交易日期"]):
        if pd.isna(bal_q.iloc[i]) or pd.isna(sent["mom_q"].iloc[i]) or \
           pd.isna(fn_q.iloc[i]) or pd.isna(turn_q.iloc[i]):
            gate[d] = True  # 数据不足时不拦截
        else:
            gate[d] = not bool(block.iloc[i])

    n_block = sum(1 for v in gate.values() if not v)
    print(f"  组合门控(4指标 {mode}{'/'+str(vote_n) if mode=='vote' else ''}): "
          f"高位阈值>={high_threshold*100:.0f}% 低位阈值<={low_threshold*100:.0f}%，"
          f"拦截 {n_block}/{len(gate)} 天 ({100*n_block/len(gate):.1f}%)", flush=True)
    return gate


def buy_fee(amount: float) -> float:
    return max(amount * COMMISSION, MIN_COMMISSION) + amount * TRANSFER


def sell_fee(amount: float) -> float:
    return max(amount * COMMISSION, MIN_COMMISSION) + amount * TRANSFER + amount * STAMP


def load_price_panel(universe: str):
    """读取股票日行情，返回开/高/低/收透视板（高/低供个股择时盘中触发判断）。"""
    csv = os.path.join(_BASE_DIR, "data", f"{universe}_jq", f"{universe}_jq_stock_daily.csv")
    if not os.path.exists(csv):
        raise FileNotFoundError(csv)
    px = pd.read_csv(csv, usecols=["代码", "时间", "开盘价(元)", "最高价(元)", "最低价(元)", "收盘价(元)"],
                     encoding="utf-8-sig", low_memory=False)
    px.columns = ["code", "dt", "open", "high", "low", "close"]
    open_p = px.pivot(index="dt", columns="code", values="open").sort_index()
    high_p = px.pivot(index="dt", columns="code", values="high").sort_index()
    low_p = px.pivot(index="dt", columns="code", values="low").sort_index()
    close_p = px.pivot(index="dt", columns="code", values="close").sort_index()
    return open_p, high_p, low_p, close_p


def load_daily_picks(universe: str, model: str, top: int):
    """读取预测 CSV，按日取 predicted_future_return 前 top。"""
    csv = os.path.join(_BASE_DIR, "data", "predict", f"predict_{universe}_{model}.csv")
    if not os.path.exists(csv):
        raise FileNotFoundError(csv)
    df = pd.read_csv(csv, encoding="utf-8-sig", low_memory=False)
    need = {"dt", "代码", "predicted_future_return"}
    if not need.issubset(df.columns):
        raise ValueError(f"预测 CSV 缺列: {need - set(df.columns)}")
    if "股票名称" not in df.columns:
        df["股票名称"] = ""
    df = df[["dt", "代码", "股票名称", "predicted_future_return"]].dropna(
        subset=["predicted_future_return"])
    picks = {}
    for dt, g in df.groupby("dt"):
        g = g.sort_values("predicted_future_return", ascending=False).head(top)
        picks[str(dt)] = list(zip(g["代码"].astype(str),
                                  g["股票名称"].astype(str),
                                  g["predicted_future_return"]))
    return picks


def _close_position(pos: dict, dt: str, day_i: int, price: float, stats: dict, done: list):
    """按给定价格平仓：回填卖出字段并计算净盈亏，移入已完成台账。"""
    amount = pos["shares"] * float(price)
    fee = sell_fee(amount)
    cost = pos["buy_amount"] + pos["buy_fee"]
    net = (amount - fee) - cost
    pos.update(
        sell_date=dt, sell_price=round(float(price), 4),
        sell_amount=round(amount, 2), sell_fee=round(fee, 2),
        hold_days=day_i - pos["buy_idx"],
        net_pnl=round(net, 2),
        ret_pct=round(net / cost * 100, 3) if cost > 0 else 0.0,
    )
    done.append(pos)
    stats["total_sell_amount"] += amount
    stats["total_fee"] += fee


def _finalize(open_positions: list, done: list, close_ff: pd.DataFrame, last_dt: str,
              last_i: int, stats: dict):
    """期末仍未平仓的持仓：按最后收盘价估值记账（note 标注，不计入卖出统计）。"""
    for pos in open_positions:
        c = close_ff.at[last_dt, pos["code"]] if pos["code"] in close_ff.columns else np.nan
        if pd.isna(c):
            c, note = 0.0, "期末停牌未平仓"
        else:
            note = "期末持仓(收盘估值)"
        amount = pos["shares"] * float(c)
        cost = pos["buy_amount"] + pos["buy_fee"]
        pos.update(
            sell_date=last_dt, sell_price=round(float(c), 4),
            sell_amount=round(amount, 2), sell_fee=0.0,
            hold_days=last_i - pos["buy_idx"],
            net_pnl=round((amount - cost), 2),
            ret_pct=round((amount - cost) / cost * 100, 3) if cost > 0 else 0.0,
            note=note,
        )
        done.append(pos)


def _print_detailed_report(eq: pd.DataFrame, trades_df: pd.DataFrame, capital: float,
                           label: str = "", show_monthly: bool = True):
    """factor_predict.py 同风格的详细指标 + 分月评测指标输出（基于台账净值曲线与逐笔台账）。"""
    if eq.empty or len(eq) < 2:
        return
    nav = eq.set_index(pd.to_datetime(eq["dt"]))["nav"]
    ret = nav.pct_change().dropna()
    print("\n" + "=" * 60)
    print("模拟组合评测指标（台账净值曲线，费用已含在逐笔盈亏中）")
    print("=" * 60)
    n_days = len(ret)
    mean_daily = float(ret.mean())
    std_daily = float(ret.std())
    total_return = float(nav.iloc[-1] - 1)
    years = n_days / 252
    annual = float(nav.iloc[-1] ** (1 / years) - 1)
    sharpe = mean_daily / std_daily * np.sqrt(252) if std_daily > 0 else 0.0
    cum = nav.cummax()
    dd = nav / cum - 1
    max_dd = float(dd.min())
    trough_date = dd.idxmin()
    peak_date = nav.loc[:trough_date].idxmax()
    calmar = annual / abs(max_dd) if max_dd < 0 else float("inf")

    print(f"回测区间: {nav.index[0].date()} ~ {nav.index[-1].date()}（{n_days} 个交易日，{years:.2f} 年）")
    print(f"期末净值: {nav.iloc[-1]:.4f}（{capital:,.0f} → {nav.iloc[-1]*capital:,.0f} 元）")
    print(f"策略日收益: {n_days} 个交易日, 日均 {mean_daily:.4%}, 日收益标准差 {std_daily:.4%}")
    print(f"期间累计收益（净值口径，已扣手续费）: {total_return:.4%} | 年化: {annual:.4%}")
    print(f"夏普比率 (Sharpe, rf=0): {sharpe:.4f}")
    print(f"最大回撤: {max_dd:.4%}  （{peak_date.date()} 峰值 → {trough_date.date()} 谷底）")
    min_daily = float(ret.min())
    print(f"单日组合最大跌幅: {min_daily:.4%}  （{ret.idxmin().date()}）")
    print(f"卡玛比率 (Calmar): {calmar:.4f}")

    # ---- 手续费对照（毛收益 = 把逐笔费用按发生日加回权益，重建未扣费净值） ----
    if trades_df is not None and not trades_df.empty:
        fees = []
        for _, t in trades_df.iterrows():
            bf = float(t.get("买入费用") or 0)
            sf = float(t.get("卖出费用") or 0)
            if bf:
                fees.append((str(t.get("买入日期") or "")[:10], bf))
            if sf:
                fees.append((str(t.get("卖出日期") or "")[:10], sf))
        fee_s = pd.Series(dtype=float)
        if fees:
            fee_df = pd.DataFrame(fees, columns=["dt", "fee"])
            fee_s = fee_df.groupby("dt")["fee"].sum().sort_index()
            fee_s.index = pd.to_datetime(fee_s.index)
        if not fee_s.empty:
            fee_cum = fee_s.cumsum().reindex(nav.index, method="ffill").fillna(0.0)
            gross_nav = (nav * capital + fee_cum) / capital
            gross_ret_total = float(gross_nav.iloc[-1] - 1)
            gross_dd = float((gross_nav / gross_nav.cummax() - 1).min())
            gross_years = len(gross_nav) / 252
            gross_annual = float(gross_nav.iloc[-1] ** (1 / gross_years) - 1)
            total_fee = float(fee_s.sum())
            fee_pct = total_fee / capital
            gross_calmar = gross_annual / abs(gross_dd) if gross_dd < 0 else float("inf")
            print(f"\n交易手续费: 期间累计 {total_fee:,.0f} 元（占本金 {fee_pct:.4%}）")
            print(f"扣除手续费后: 累计收益 {total_return:.4%}, 年化 {annual:.4%}, "
                  f"最大回撤 {max_dd:.4%}, 卡玛 {calmar:.4f}")
            print(f"（对照 未扣手续费: 累计收益 {gross_ret_total:.4%}, 年化 {gross_annual:.4%}, "
                  f"最大回撤 {gross_dd:.4%}, 卡玛 {gross_calmar:.4f}）")

    # ---- 逐笔交易统计（基于台账） ----
    if trades_df is not None and not trades_df.empty:
        closed = trades_df[~trades_df["备注"].isin(["期末持仓(收盘估值)", "期末停牌未平仓"])]
        if not closed.empty:
            win_rate_daily = float((ret > 0).mean())
            rets = closed["净收益率(%)"] / 100.0
            win_rate_stock = float((rets > 0).mean())
            wins = rets[rets > 0]
            losses = rets[rets < 0]
            avg_win = float(wins.mean()) if len(wins) else 0.0
            avg_loss = float(losses.mean()) if len(losses) else 0.0
            plr = (avg_win / abs(avg_loss)) if avg_loss != 0 else float("inf")
            plr_str = "∞" if np.isinf(plr) else f"{plr:.2f}"
            print(f"交易胜率: 日胜率 {win_rate_daily:.2%}（{int((ret > 0).sum())}/{n_days} 天为正）, 个股胜率 {win_rate_stock:.2%}（{int((rets > 0).sum())}/{len(closed)} 笔）")
            print(f"盈亏比: {plr_str} （盈利单均 {avg_win:.4%} / 亏损单均 {abs(avg_loss):.4%}）")
            ex = closed.groupby("备注")["净收益率(%)"].agg(["count", "mean"])
            print("退出原因分布: " + " | ".join(f"{k} {int(v['count'])}笔 均{v['mean']:+.2f}%" for k, v in ex.iterrows()))

    if not show_monthly:
        return
    # ---- 分月评测 ----
    m_last = nav.resample("ME").last()
    m_ret = m_last.pct_change()
    m_ret.iloc[0] = m_last.iloc[0] - 1.0
    months_ret = ret.index.to_period("M").astype(str)
    months_nav = nav.index.to_period("M").astype(str)
    print("\n" + "=" * 60)
    print("分月评测指标")
    print("=" * 60)
    for month in sorted(set(months_ret)):
        r_m = ret[months_ret == month]
        mr = float(m_ret.loc[pd.Period(month, "M").to_timestamp("M") + pd.offsets.MonthEnd(0)])
        n_m = len(r_m)
        if n_m < 1:
            continue
        sharpe_m = float(r_m.mean() / r_m.std() * np.sqrt(252)) if n_m > 1 and r_m.std() > 0 else 0.0
        nav_m = nav[months_nav == month]
        dd_m = float((nav_m / nav_m.cummax() - 1).min())
        calmar_m = mr / abs(dd_m) if dd_m < 0 else (mr if mr <= 0 else float("inf"))
        wr_d = float((r_m > 0).mean())
        line = (f"\n  {month}: {n_m} 个交易日\n"
                f"    累计收益: {mr:.4%}, 日均: {float(r_m.mean()):.4%}, 夏普: {sharpe_m:.4f}, "
                f"最大回撤: {dd_m:.4%}, 卡玛: {calmar_m:.4f}\n"
                f"    日胜率: {wr_d:.2%}")
        if trades_df is not None and not trades_df.empty:
            sold_m = closed[pd.to_datetime(closed["卖出日期"]).dt.strftime("%Y-%m") == month]
            if not sold_m.empty:
                rets_m = sold_m["净收益率(%)"] / 100.0
                w_m = rets_m[rets_m > 0]
                l_m = rets_m[rets_m < 0]
                aw = float(w_m.mean()) if len(w_m) else 0.0
                al = float(l_m.mean()) if len(l_m) else 0.0
                plr_m = aw / abs(al) if al != 0 else float("inf")
                plr_str = "∞" if np.isinf(plr_m) else f"{plr_m:.2f}"
                line += f", 个股胜率: {float((rets_m > 0).mean()):.2%}（{len(sold_m)} 笔）, 盈亏比: {plr_str}"
        print(line)


def _metrics(eq: pd.DataFrame, stats: dict, **extra) -> dict:
    nav = eq["nav"]
    ret = nav.pct_change().dropna()
    n_days = len(eq)
    total_ret = nav.iloc[-1] - 1
    annual = nav.iloc[-1] ** (252 / max(n_days, 1)) - 1
    dd = (nav / nav.cummax() - 1).min()
    sharpe = float(ret.mean() / ret.std() * np.sqrt(252)) if len(ret) > 1 and ret.std() > 0 else 0.0
    closed = stats.get("closed_trades", 0)
    wins = stats.get("win_trades", 0)
    summary = dict(
        start=eq["dt"].iloc[0], end=eq["dt"].iloc[-1], days=n_days,
        final_nav=float(nav.iloc[-1]), total_return=total_ret,
        annualized=annual, max_drawdown=float(dd), sharpe=sharpe,
        buy_orders=stats["buy_orders"], skipped_lots=stats["skipped_lots"],
        skipped_signal=stats["skipped_busy"], delayed_sells=stats["delayed_sells"],
        total_buy_amount=stats["total_buy_amount"],
        total_sell_amount=stats["total_sell_amount"],
        total_fee=stats["total_fee"],
        win_rate=(wins / closed if closed else None),
        closed_trades=closed,
        skipped_limit_up=stats.get("skipped_limit_up", 0),
    )
    summary.update(extra)
    return summary


def _write_outputs(out_dir: str, universe: str, tag: str, trades_done: list,
                   eq: pd.DataFrame, period_rows: list | None = None):
    os.makedirs(out_dir, exist_ok=True)
    trades_df = pd.DataFrame(trades_done, columns=TRADE_COLS)
    trades_df = trades_df.rename(columns=TRADE_COLS_CN)
    trades_df.to_csv(os.path.join(out_dir, f"portfolio_sim_{universe}_{tag}_trades.csv"),
                     index=False, encoding="utf-8-sig")
    eq.to_csv(os.path.join(out_dir, f"portfolio_sim_{universe}_{tag}_equity.csv"),
              index=False, encoding="utf-8-sig")
    if period_rows is not None:
        pd.DataFrame(period_rows).to_csv(
            os.path.join(out_dir, f"portfolio_sim_{universe}_{tag}_periods.csv"),
            index=False, encoding="utf-8-sig")


# ---------------------------------------------------------------- ndays 模式

def simulate_ndays(open_p: pd.DataFrame, close_p: pd.DataFrame, picks: dict,
                   holding_days: int, capital: float, top: int, out_dir: str,
                   universe: str, model: str):
    """N 仓轮动：持有 N 个交易日后开盘卖出。返回汇总指标 dict。"""
    cal = list(open_p.index)
    cal_idx = {d: i for i, d in enumerate(cal)}
    start_i = cal_idx.get(min(picks), 0) if picks else 0
    close_ff = close_p.ffill()
    n_slots = holding_days
    slot_cash = [capital / n_slots for _ in range(n_slots)]
    positions: list[dict] = []   # 持仓（round-trip 记录）
    done: list[dict] = []        # 已平仓台账
    equity_rows = []
    sig_counter = 0
    trade_id = 0
    stats = dict(buy_orders=0, skipped_lots=0, skipped_busy=0, delayed_sells=0,
                 total_buy_amount=0.0, total_sell_amount=0.0, total_fee=0.0,
                 closed_trades=0, win_trades=0)

    for day_i, dt in enumerate(cal[start_i:], start=start_i):
        # ---- 1) 开盘：卖出到期持仓（顺延：停牌则 sell_idx+1）----
        for pos in list(positions):
            if pos["sell_idx"] > day_i:
                continue
            price = open_p.at[dt, pos["code"]] if pos["code"] in open_p.columns else np.nan
            if pd.isna(price):
                pos["sell_idx"] += 1
                stats["delayed_sells"] += 1
                continue
            _close_position(pos, dt, day_i, price, stats, done)
            slot_cash[pos["slot"]] += pos["sell_amount"] - pos["sell_fee"]
            stats["closed_trades"] += 1
            if pos["net_pnl"] > 0:
                stats["win_trades"] += 1
            positions.remove(pos)

        # ---- 2) 开盘：执行昨日信号的买入（slot 轮转）----
        sig_dt = cal[day_i - 1] if day_i >= 1 else None
        if sig_dt in picks:
            slot = sig_counter % n_slots
            sig_counter += 1
            if any(p["slot"] == slot for p in positions) or slot_cash[slot] < LOT * 10:
                stats["skipped_busy"] += 1
            else:
                remaining = len(picks[sig_dt])
                for code, name, score in picks[sig_dt]:
                    price = open_p.at[dt, code] if code in open_p.columns else np.nan
                    if pd.isna(price):
                        stats["skipped_lots"] += 1
                        remaining -= 1
                        continue
                    target_cash = slot_cash[slot] / max(remaining, 1)
                    shares = int(target_cash / float(price) / LOT) * LOT
                    if shares <= 0:
                        stats["skipped_lots"] += 1
                        remaining -= 1
                        continue
                    amount = shares * float(price)
                    fee = buy_fee(amount)
                    if amount + fee > slot_cash[slot]:
                        stats["skipped_lots"] += 1
                        remaining -= 1
                        continue
                    slot_cash[slot] -= amount + fee
                    trade_id += 1
                    positions.append(dict(
                        trade_id=trade_id, period="", slot=slot, code=code, name=name,
                        signal_date=sig_dt,
                        predict_score=round(float(score), 6),
                        buy_date=dt, buy_price=round(float(price), 4),
                        lots=shares // LOT, shares=shares,
                        buy_amount=round(amount, 2), buy_fee=round(fee, 2),
                        buy_idx=day_i, sell_idx=day_i + holding_days,
                        sell_date="", sell_price=np.nan, sell_amount=0.0, sell_fee=0.0,
                        hold_days=0, net_pnl=0.0, ret_pct=0.0, note="",
                    ))
                    stats["buy_orders"] += 1
                    stats["total_buy_amount"] += amount
                    stats["total_fee"] += fee
                    remaining -= 1

        # ---- 3) 收盘：mark-to-market ----
        mv = 0.0
        for pos in positions:
            c = close_ff.at[dt, pos["code"]] if pos["code"] in close_ff.columns else np.nan
            mv += pos["shares"] * (0.0 if pd.isna(c) else float(c))
        equity = sum(slot_cash) + mv
        equity_rows.append(dict(dt=dt, cash=round(sum(slot_cash), 2),
                                market_value=round(mv, 2),
                                equity=round(equity, 2), nav=round(equity / capital, 6)))

    eq = pd.DataFrame(equity_rows)
    _finalize(positions, done, close_ff, eq["dt"].iloc[-1],
              cal.index(eq["dt"].iloc[-1]), stats)
    _write_outputs(out_dir, universe, f"{holding_days}d", done, eq)
    return _metrics(eq, stats, holding_days=holding_days, top=top, capital=capital,
                    mode="ndays")


# ----------------------------------------------------------------- week 模式

def _week_periods(cal: list):
    """按 ISO 日历周把交易日索引分组。返回 (period_days, labels, first_of, last_of)。"""
    iso = pd.to_datetime(pd.Series(cal)).dt.isocalendar()
    keys = list(zip(iso["year"].astype(int), iso["week"].astype(int)))
    period_days: list[list[int]] = []
    labels: list[str] = []
    cur_key = None
    for i, k in enumerate(keys):
        if k != cur_key:
            period_days.append([])
            labels.append(f"{k[0]}-W{k[1]:02d}")
            cur_key = k
        period_days[-1].append(i)
    first_of = {days[0]: p for p, days in enumerate(period_days)}
    last_of = {days[-1]: p for p, days in enumerate(period_days)}
    period_of = {i: p for p, days in enumerate(period_days) for i in days}
    return period_days, labels, first_of, last_of, period_of


def simulate_week(open_p: pd.DataFrame, close_p: pd.DataFrame, picks: dict,
                  capital: float, top: int, out_dir: str, universe: str, model: str):
    """自然周周期：段首开盘买入 T-1 信号，段末收盘全平；停牌顺延复牌首日开盘卖。"""
    cal = list(open_p.index)
    cal_idx = {d: i for i, d in enumerate(cal)}
    start_i = cal_idx.get(min(picks), 0) if picks else 0
    close_ff = close_p.ffill()
    period_days, labels, first_of, last_of, period_of = _week_periods(cal)

    cash = capital
    positions: list[dict] = []
    done: list[dict] = []
    equity_rows = []
    trade_id = 0
    stats = dict(buy_orders=0, skipped_lots=0, skipped_busy=0, delayed_sells=0,
                 total_buy_amount=0.0, total_sell_amount=0.0, total_fee=0.0,
                 closed_trades=0, win_trades=0)
    # 周期聚合（按买入周期归属）
    pstat = defaultdict(lambda: dict(signal_date="", first_day="", last_day="",
                                     buy_orders=0, lots=0, buy_amount=0.0, sell_amount=0.0,
                                     fee=0.0, net_pnl=0.0, open_trades=0))

    for day_i, dt in enumerate(cal[start_i:], start=start_i):
        pno = period_of[day_i]
        ps = pstat[pno]
        ps["first_day"] = ps["first_day"] or dt
        ps["last_day"] = dt

        # ---- 1) 开盘：卖出上一周期末停牌顺延的持仓 ----
        for pos in list(positions):
            if not pos.get("pending_sell"):
                continue
            price = open_p.at[dt, pos["code"]] if pos["code"] in open_p.columns else np.nan
            if pd.isna(price):
                stats["delayed_sells"] += 1
                continue
            _close_position(pos, dt, day_i, price, stats, done)
            cash += pos["sell_amount"] - pos["sell_fee"]
            ps["sell_amount"] += pos["sell_amount"]
            ps["fee"] += pos["sell_fee"]
            ps["net_pnl"] += pos["net_pnl"]
            stats["closed_trades"] += 1
            if pos["net_pnl"] > 0:
                stats["win_trades"] += 1
            positions.remove(pos)

        # ---- 2) 开盘：周期首日买入上一交易日信号 top-K（用当前可用现金等分）----
        if day_i in first_of and day_i >= 1:
            sig_dt = cal[day_i - 1]
            ps["signal_date"] = sig_dt
            if sig_dt in picks:
                remaining = len(picks[sig_dt])
                for code, name, score in picks[sig_dt]:
                    price = open_p.at[dt, code] if code in open_p.columns else np.nan
                    if pd.isna(price):
                        stats["skipped_lots"] += 1
                        remaining -= 1
                        continue
                    target_cash = cash / max(remaining, 1)
                    shares = int(target_cash / float(price) / LOT) * LOT
                    if shares <= 0:
                        stats["skipped_lots"] += 1
                        remaining -= 1
                        continue
                    amount = shares * float(price)
                    fee = buy_fee(amount)
                    if amount + fee > cash:
                        stats["skipped_lots"] += 1
                        remaining -= 1
                        continue
                    cash -= amount + fee
                    trade_id += 1
                    positions.append(dict(
                        trade_id=trade_id, period=labels[pno], slot="", code=code, name=name,
                        signal_date=sig_dt,
                        predict_score=round(float(score), 6),
                        buy_date=dt, buy_price=round(float(price), 4),
                        lots=shares // LOT, shares=shares,
                        buy_amount=round(amount, 2), buy_fee=round(fee, 2),
                        buy_idx=day_i, sell_idx=-1,
                        sell_date="", sell_price=np.nan, sell_amount=0.0, sell_fee=0.0,
                        hold_days=0, net_pnl=0.0, ret_pct=0.0, note="",
                        pending_sell=False,
                    ))
                    stats["buy_orders"] += 1
                    stats["total_buy_amount"] += amount
                    stats["total_fee"] += fee
                    ps["buy_orders"] += 1
                    ps["lots"] += shares // LOT
                    ps["buy_amount"] += amount
                    ps["fee"] += fee
                    remaining -= 1

        # ---- 3) 收盘：周期末日全平（收盘价）；停牌 → 标记顺延 ----
        if day_i in last_of:
            for pos in list(positions):
                price = close_p.at[dt, pos["code"]] if pos["code"] in close_p.columns else np.nan
                if pd.isna(price):
                    pos["pending_sell"] = True   # 顺延至复牌首日开盘卖出
                    stats["delayed_sells"] += 1
                    continue
                _close_position(pos, dt, day_i, price, stats, done)
                cash += pos["sell_amount"] - pos["sell_fee"]
                pstat[period_of[pos["buy_idx"]]]["sell_amount"] += pos["sell_amount"]
                pstat[period_of[pos["buy_idx"]]]["fee"] += pos["sell_fee"]
                pstat[period_of[pos["buy_idx"]]]["net_pnl"] += pos["net_pnl"]
                stats["closed_trades"] += 1
                if pos["net_pnl"] > 0:
                    stats["win_trades"] += 1
                positions.remove(pos)

        # ---- 4) mark-to-market ----
        mv = 0.0
        for pos in positions:
            c = close_ff.at[dt, pos["code"]] if pos["code"] in close_ff.columns else np.nan
            mv += pos["shares"] * (0.0 if pd.isna(c) else float(c))
        equity = cash + mv
        equity_rows.append(dict(dt=dt, cash=round(cash, 2),
                                market_value=round(mv, 2),
                                equity=round(equity, 2), nav=round(equity / capital, 6)))

    eq = pd.DataFrame(equity_rows)
    _finalize(positions, done, close_ff, eq["dt"].iloc[-1],
              cal.index(eq["dt"].iloc[-1]), stats)

    period_rows = []
    for pno in sorted(pstat):
        ps = pstat[pno]
        period_rows.append(dict(
            period=labels[pno], signal_date=ps["signal_date"],
            first_day=ps["first_day"], last_day=ps["last_day"],
            buy_orders=ps["buy_orders"], lots=ps["lots"],
            buy_amount=round(ps["buy_amount"], 2), sell_amount=round(ps["sell_amount"], 2),
            fee=round(ps["fee"], 2), net_pnl=round(ps["net_pnl"], 2),
            ret_pct=round(ps["net_pnl"] / ps["buy_amount"] * 100, 3) if ps["buy_amount"] > 0 else 0.0,
        ))
    _write_outputs(out_dir, universe, "week", done, eq, period_rows)
    n_full = len([p for p in period_rows if p["buy_orders"] > 0])
    return _metrics(eq, stats, top=top, capital=capital, mode="week",
                    n_periods=len(period_rows), n_traded_periods=n_full)


# --------------------------------------------------------------- timing 模式

def simulate_dual_timing(open_p: pd.DataFrame, high_p: pd.DataFrame, low_p: pd.DataFrame,
                         close_p: pd.DataFrame, picks: dict, take_pct: float,
                         max_hold: int, capital: float, top: int,
                         out_dir: str, universe: str, model: str, tag: str | None = None,
                         gate: dict | None = None, dual_skip_overlap: bool = True):
    """双仓轮动模拟：资金分成2份各50%，交替运作。

    第一份：T日信号 → T+1开盘买入top-K → 最长持有max_hold天后卖出
    第二份：T+1日信号 → T+2开盘买入top-K → 最长持有max_hold天后卖出
    重复标的：第二份买入时跳过第一份还在持仓的标的，该标的继续持有（"转移"到第二份）

    退出规则：止盈take_pct + 最长持有max_hold天（无LLT、无止损、无移动止损）

    门控（gate）：信号日门控不通过 → 不买入（只影响买入，不影响退出）
    """
    cal = list(open_p.index)
    cal_idx = {d: i for i, d in enumerate(cal)}
    start_i = cal_idx.get(min(picks), 0) if picks else 0
    close_ff = close_p.ffill()
    half_cap = capital / 2.0
    cash = [half_cap, half_cap]  # 两份资金各自独立
    positions: list[dict] = []   # 所有持仓（含 slot 字段标记属于哪份：0或1）
    done: list[dict] = []
    equity_rows = []
    trade_id = 0
    stats = dict(buy_orders=0, skipped_lots=0, skipped_busy=0, skipped_limit_up=0,
                 added_overlap=0, total_buy_amount=0.0, total_sell_amount=0.0,
                 total_fee=0.0, closed_trades=0, win_trades=0)

    def _px(panel, dt, code):
        return panel.at[dt, code] if code in panel.columns else np.nan

    for day_i, dt in enumerate(cal[start_i:], start=start_i):
        # ---- 1) 持仓退出检查（T+1：买入当日跳过）----
        for pos in list(positions):
            if day_i == pos["buy_idx"]:
                continue
            code = pos["code"]
            o = _px(open_p, dt, code)
            h = _px(high_p, dt, code)
            if pd.isna(o):
                continue
            price, reason = None, ""
            # 到期卖出
            if day_i - pos["buy_idx"] >= max_hold:
                price, reason = float(o), "到期"
            # 止盈
            if price is None and take_pct > 0:
                line = pos["buy_price"] * (1 + take_pct)
                if o >= line:
                    price, reason = float(o), "跳空止盈"
                elif not pd.isna(h) and h >= line:
                    price, reason = float(line), "止盈"
            if price is None:
                continue
            _close_position(pos, dt, day_i, price, stats, done)
            pos["note"] = reason
            cash[pos["slot"]] += pos["sell_amount"] - pos["sell_fee"]
            stats["closed_trades"] += 1
            if pos["net_pnl"] > 0:
                stats["win_trades"] += 1
            positions.remove(pos)

        # ---- 2) 开盘买入：执行前一天信号 ----
        sig_dt = cal[day_i - 1] if day_i >= 1 else None
        # 确定这份资金是第几份（交替：偶数天=第一份slot0，奇数天=第二份slot1）
        slot = (day_i - start_i) % 2
        if gate is not None and sig_dt is not None:
            gv = gate.get(str(sig_dt)[:10], True)
            if not gv:
                sig_dt = None  # 门控不通过，跳过买入
        if sig_dt is not None and sig_dt in picks:
            # 重复标的跳过（v1）或加仓（v2）
            if dual_skip_overlap:
                held = {p["code"] for p in positions}
                cand = [(c, n, s) for c, n, s in picks[sig_dt] if c not in held]
            else:
                cand = picks[sig_dt]
            remaining = len(cand)
            for code, name, score in cand:
                price = _px(open_p, dt, code)
                if pd.isna(price):
                    stats["skipped_lots"] += 1
                    remaining -= 1
                    continue
                # 涨停检查
                prev_close = _px(close_ff, sig_dt, code)
                if not pd.isna(prev_close) and prev_close > 0:
                    limit_pct = 0.1997 if code.startswith(("300", "688")) else 0.0997
                    if float(price) >= float(prev_close) * (1 + limit_pct):
                        stats["skipped_limit_up"] += 1
                        remaining -= 1
                        continue
                # 检查是否和另一份持仓重复（加仓标记）
                is_overlap = any(p["code"] == code for p in positions if p["slot"] != slot)
                target_cash = cash[slot] / max(remaining, 1)
                shares = int(target_cash / float(price) / LOT) * LOT
                if shares <= 0:
                    stats["skipped_lots"] += 1
                    remaining -= 1
                    continue
                amount = shares * float(price)
                fee = buy_fee(amount)
                if amount + fee > cash[slot]:
                    stats["skipped_lots"] += 1
                    remaining -= 1
                    continue
                cash[slot] -= amount + fee
                trade_id += 1
                positions.append(dict(
                    trade_id=trade_id, period="", slot=slot, code=code, name=name,
                    signal_date=sig_dt,
                    predict_score=round(float(score), 6),
                    buy_date=dt, buy_price=round(float(price), 4),
                    lots=shares // LOT, shares=shares,
                    buy_amount=round(amount, 2), buy_fee=round(fee, 2),
                    buy_idx=day_i, sell_idx=-1,
                    sell_date="", sell_price=np.nan, sell_amount=0.0, sell_fee=0.0,
                    hold_days=0, net_pnl=0.0, ret_pct=0.0, note="",
                ))
                stats["buy_orders"] += 1
                stats["total_buy_amount"] += amount
                stats["total_fee"] += fee
                remaining -= 1
                if is_overlap:
                    stats["added_overlap"] += 1

        # ---- 3) mark-to-market ----
        mv = 0.0
        for pos in positions:
            c = close_ff.at[dt, pos["code"]] if pos["code"] in close_ff.columns else np.nan
            mv += pos["shares"] * (0.0 if pd.isna(c) else float(c))
        equity = sum(cash) + mv
        equity_rows.append(dict(dt=dt, cash0=round(cash[0], 2), cash1=round(cash[1], 2),
                                market_value=round(mv, 2),
                                equity=round(equity, 2), nav=round(equity / capital, 6)))

    # ---- 期末平仓 ----
    _finalize(positions, done, close_ff, cal[-1], len(cal) - 1, stats)

    eq = pd.DataFrame(equity_rows).set_index("dt")
    eq.index = pd.to_datetime(eq.index)
    ret = eq["nav"].pct_change().dropna()
    n_days = len(eq)
    total_ret = eq["nav"].iloc[-1] - 1
    annual = eq["nav"].iloc[-1] ** (252 / max(n_days, 1)) - 1
    dd = (eq["nav"] / eq["nav"].cummax() - 1).min()
    sharpe = float(ret.mean() / ret.std() * np.sqrt(252)) if len(ret) > 1 and ret.std() > 0 else 0.0
    win_rate = stats["win_trades"] / max(stats["closed_trades"], 1)

    print(f"\n  双仓轮动模式（资金{capital:.0f}，各{half_cap:.0f}，top{top}，止盈{take_pct*100:.0f}%，"
          f"最长持有{max_hold}天）")
    print(f"  累计收益: {total_ret:.4%}, 年化: {annual:.4%}, 最大回撤: {dd:.4%}, 夏普: {sharpe:.4f}")
    print(f"  买入{stats['buy_orders']}笔（其中重复加仓{stats['added_overlap']}笔），涨停跳过{stats['skipped_limit_up']}，"
          f"平仓{stats['closed_trades']}笔，胜率{win_rate:.2%}")
    print(f"  期末现金: slot0={cash[0]:.0f}, slot1={cash[1]:.0f}")

    if tag:
        trades_df = pd.DataFrame(done + positions)
        if not trades_df.empty:
            trades_df.to_csv(os.path.join(out_dir, f"portfolio_sim_{universe}_{model}_{tag}_trades.csv"),
                             index=False, encoding="utf-8-sig")
        eq.to_csv(os.path.join(out_dir, f"portfolio_sim_{universe}_{model}_{tag}_equity.csv"),
                  encoding="utf-8-sig")

    return dict(mode="dual", final_nav=float(eq["nav"].iloc[-1]),
                total_return=total_ret, annualized=annual,
                max_drawdown=float(dd), sharpe=sharpe,
                buy_orders=stats["buy_orders"], closed_trades=stats["closed_trades"],
                win_rate=win_rate, total_fee=stats["total_fee"],
                skipped_limit_up=stats["skipped_limit_up"],
                max_hold=max_hold, take_pct=take_pct)


def simulate_timing(open_p: pd.DataFrame, high_p: pd.DataFrame, low_p: pd.DataFrame,
                    close_p: pd.DataFrame, picks: dict, stop_pct: float, take_pct: float,
                    trail_pct: float, max_hold: int, capital: float, top: int,
                    out_dir: str, universe: str, model: str, tag: str | None = None,
                    write_trades: bool = True, exit_rule: str = "pct",
                    llt_turn: pd.DataFrame | None = None,
                    rsrs_z: pd.DataFrame | None = None, rsrs_th: float = -1.0,
                    gate: dict | None = None):
    """个股择时退出：每笔持仓独立应用 止损/止盈/移动止损，触发即提前卖；
    未触发则持有至 max_hold 个交易日到期开盘卖出（1/2/3/5 = 单笔最长持有期封顶，
    而非组合横截面统一轮动）。

    日线触发口径（与分钟级回测一致）：
      - 跳空破线（开盘已过线）→ 开盘价成交；盘中触及 → 线价成交。
      - 同日止损/止盈均可触发时，保守按止损处理（日线无法分辨盘中先后）。
      - A股 T+1：买入当日不检查退出，规则自次日起生效。
      - 移动止损峰值 = max(买入价, 持有期内每日最高价)，触发日不更新峰值。
      - 卖出日停牌顺延至复牌首日按当日规则处理。

    研报退出规则（exit_rule，可与百分比规则叠加，优先级在百分比规则之后）：
      - llt：前一日 LLT（低延迟趋势线，广发）拐头向下 → 当日开盘卖出。
      - rsrs：前一日 RSRS beta zscore（光大/中金）跌破阈值 → 当日开盘卖出。
      - pct：仅百分比止盈/止损/移动止损。

    指数门控（gate）：信号日指数收盘 < MA(n) 时，次日不开新仓（只影响买入，不影响退出）。

    资金管理：每日信号用当前可用现金等分买入未持仓的 top-K（复利滚动）。
    """
    cal = list(open_p.index)
    cal_idx = {d: i for i, d in enumerate(cal)}
    start_i = cal_idx.get(min(picks), 0) if picks else 0
    close_ff = close_p.ffill()
    cash = capital
    positions: list[dict] = []
    done: list[dict] = []
    equity_rows = []
    trade_id = 0
    stats = dict(buy_orders=0, skipped_lots=0, skipped_busy=0, delayed_sells=0,
                 total_buy_amount=0.0, total_sell_amount=0.0, total_fee=0.0,
                 closed_trades=0, win_trades=0, skipped_limit_up=0)
    exits: dict[str, int] = defaultdict(int)

    def _px(panel: pd.DataFrame, dt: str, code: str) -> float:
        return panel.at[dt, code] if code in panel.columns else np.nan

    for day_i, dt in enumerate(cal[start_i:], start=start_i):
        # ---- 1) 持仓退出检查（T+1：买入当日跳过）----
        for pos in list(positions):
            if day_i == pos["buy_idx"]:
                continue
            code = pos["code"]
            o = _px(open_p, dt, code)
            h = _px(high_p, dt, code)
            l = _px(low_p, dt, code)
            if pd.isna(o):
                stats["delayed_sells"] += 1
                continue
            if day_i - pos["buy_idx"] >= max_hold:
                price, reason = float(o), "到期"
            else:
                price, reason = None, ""
                # 固定止损（先判，保守：同日双触发按止损）
                if stop_pct > 0:
                    line = pos["buy_price"] * (1 - stop_pct)
                    if o <= line:
                        price, reason = float(o), "跳空止损"
                    elif not pd.isna(l) and l <= line:
                        price, reason = float(line), "止损"
                # 固定止盈
                if price is None and take_pct > 0:
                    line = pos["buy_price"] * (1 + take_pct)
                    if o >= line:
                        price, reason = float(o), "跳空止盈"
                    elif not pd.isna(h) and h >= line:
                        price, reason = float(line), "止盈"
                # 移动止损（峰值=买入价与持有期各日最高价的最大值）
                if price is None and trail_pct > 0:
                    peak = max(pos.get("peak", pos["buy_price"]), pos["buy_price"])
                    line = peak * (1 - trail_pct)
                    if o <= line:
                        price, reason = float(o), "跳空移动止损"
                    elif not pd.isna(l) and l <= line:
                        price, reason = float(line), "移动止损"
                # LLT 拐头退出（前一日 LLT 向下拐头 → 今日开盘卖出）
                if price is None and exit_rule == "llt" and llt_turn is not None and day_i >= 1:
                    t = llt_turn.at[cal[day_i - 1], code] if code in llt_turn.columns else np.nan
                    if not pd.isna(t) and t < 0:
                        price, reason = float(o), "LLT拐头"
                # RSRS 弱势退出（前一日 beta zscore 跌破阈值 → 今日开盘卖出）
                if price is None and exit_rule == "rsrs" and rsrs_z is not None and day_i >= 1:
                    z = rsrs_z.at[cal[day_i - 1], code] if code in rsrs_z.columns else np.nan
                    if not pd.isna(z) and z < rsrs_th:
                        price, reason = float(o), "RSRS弱势"
                if price is None:
                    if trail_pct > 0 and not pd.isna(h):
                        pos["peak"] = max(pos.get("peak", pos["buy_price"]), float(h))
                    continue
            _close_position(pos, dt, day_i, price, stats, done)
            pos["note"] = reason
            exits[reason] += 1
            cash += pos["sell_amount"] - pos["sell_fee"]
            stats["closed_trades"] += 1
            if pos["net_pnl"] > 0:
                stats["win_trades"] += 1
            positions.remove(pos)

        # ---- 2) 开盘：执行昨日信号买入（现金等分，跳过已持仓/停牌）----
        sig_dt = cal[day_i - 1] if day_i >= 1 else None
        gate_ratio = 1.0   # 默认满仓；软门控时为 0~1 的仓位比例
        if gate is not None and sig_dt is not None:
            gv = gate.get(str(sig_dt)[:10], True)
            # 兼容 bool gate（True→1.0, False→0.0）和 float gate（仓位比例）
            gate_ratio = float(gv) if not isinstance(gv, bool) else (1.0 if gv else 0.0)
            if gate_ratio <= 0:
                stats["skipped_busy"] += 1   # 指数门控：信号日收于均线下方，禁止新开仓
                sig_dt = None
        if sig_dt in picks:
            held = {p["code"] for p in positions}
            cand = [(c, n, s) for c, n, s in picks[sig_dt] if c not in held]
            remaining = len(cand)
            for code, name, score in cand:
                price = _px(open_p, dt, code)
                if pd.isna(price):
                    stats["skipped_lots"] += 1
                    remaining -= 1
                    continue
                # 涨停检查：当日开盘价 >= 前一日收盘价 * (1 + 涨停幅度) → 跳过
                # 主板 10%（300/688 开头为创业板/科创板 20%），留 0.03% 余量防四舍五入
                if sig_dt is not None:
                    prev_close = _px(close_ff, sig_dt, code)
                    if not pd.isna(prev_close) and prev_close > 0:
                        limit_pct = 0.1997 if code.startswith(("300", "688")) else 0.0997
                        if float(price) >= float(prev_close) * (1 + limit_pct):
                            stats["skipped_limit_up"] += 1
                            remaining -= 1
                            continue
                target_cash = cash * gate_ratio / max(remaining, 1)
                shares = int(target_cash / float(price) / LOT) * LOT
                if shares <= 0:
                    stats["skipped_lots"] += 1
                    remaining -= 1
                    continue
                amount = shares * float(price)
                fee = buy_fee(amount)
                if amount + fee > cash:
                    stats["skipped_lots"] += 1
                    remaining -= 1
                    continue
                cash -= amount + fee
                trade_id += 1
                positions.append(dict(
                    trade_id=trade_id, period="", slot="", code=code, name=name,
                    signal_date=sig_dt,
                    predict_score=round(float(score), 6),
                    buy_date=dt, buy_price=round(float(price), 4),
                    lots=shares // LOT, shares=shares,
                    buy_amount=round(amount, 2), buy_fee=round(fee, 2),
                    buy_idx=day_i, sell_idx=-1, peak=round(float(price), 4),
                    sell_date="", sell_price=np.nan, sell_amount=0.0, sell_fee=0.0,
                    hold_days=0, net_pnl=0.0, ret_pct=0.0, note="",
                ))
                stats["buy_orders"] += 1
                stats["total_buy_amount"] += amount
                stats["total_fee"] += fee
                remaining -= 1

        # ---- 3) mark-to-market ----
        mv = 0.0
        for pos in positions:
            c = close_ff.at[dt, pos["code"]] if pos["code"] in close_ff.columns else np.nan
            mv += pos["shares"] * (0.0 if pd.isna(c) else float(c))
        equity = cash + mv
        equity_rows.append(dict(dt=dt, cash=round(cash, 2),
                                market_value=round(mv, 2),
                                equity=round(equity, 2), nav=round(equity / capital, 6)))

    eq = pd.DataFrame(equity_rows)
    _finalize(positions, done, close_ff, eq["dt"].iloc[-1],
              cal.index(eq["dt"].iloc[-1]), stats)
    tag = tag or f"timing_h{max_hold}_s{round(stop_pct*100)}_t{round(take_pct*100)}_r{round(trail_pct*100)}"
    if write_trades:
        _write_outputs(out_dir, universe, tag, done, eq)
    summary = _metrics(eq, stats, mode="timing", max_hold=max_hold,
                       stop_pct=stop_pct, take_pct=take_pct, trail_pct=trail_pct,
                       top=top, capital=capital, exit_rule=exit_rule)
    summary["exits"] = dict(exits)
    summary["tag"] = tag
    return summary


def index_benchmark(universe: str, start: str, end: str):
    """同期指数收益基准。"""
    csv = os.path.join(_BASE_DIR, "data", f"{universe}_jq", f"{universe}_jq_index_daily.csv")
    if not os.path.exists(csv):
        return None
    idx = pd.read_csv(csv, encoding="utf-8-sig")
    col = "trade_date" if "trade_date" in idx.columns else idx.columns[0]
    idx[col] = idx[col].astype(str)
    idx = idx[(idx[col] >= start) & (idx[col] <= end)].sort_values(col)
    if len(idx) < 2 or "close" not in idx.columns:
        return None
    return float(idx["close"].iloc[-1] / idx["close"].iloc[0] - 1)


def _print_summary_row(label: str, s: dict):
    win = f"{s['win_rate']*100:.1f}%" if s.get("win_rate") is not None else "-"
    print(f"{label:>14} {s['final_nav']:>8.4f} {s['total_return']*100:>8.2f} "
          f"{s['annualized']*100:>7.2f} {s['max_drawdown']*100:>7.2f} {s['sharpe']:>5.2f} "
          f"{s['total_fee']:>9.0f} {s['buy_orders']:>6} {win:>6}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="100 万台账级持仓模拟器（回放生产预测选股）")
    ap.add_argument("--universe", default="csi300", choices=["csi300", "csi500", "csi1000"])
    ap.add_argument("--model", default="linear", help="预测 CSV 后缀: predict_<u>_<model>.csv")
    ap.add_argument("--mode", default="ndays", choices=["ndays", "week", "timing"],
                    help="ndays=N日轮动（默认）; week=自然周周期（周一买/周五或节前收盘清仓）; "
                         "timing=个股择时退出（止损/止盈/移动止损 + 最长持有期封顶）")
    ap.add_argument("--holding-days", default="1,2,3,5",
                    help="（ndays 模式）逗号分隔的持仓交易日数")
    ap.add_argument("--stop-pct", type=float, default=0.0,
                    help="（timing 模式）个股固定止损比例，如 0.03；0=不启用")
    ap.add_argument("--take-pct", type=float, default=0.0,
                    help="（timing 模式）个股固定止盈比例，如 0.05；0=不启用")
    ap.add_argument("--trail-pct", type=float, default=0.0,
                    help="（timing 模式）移动止损回撤比例（自持有期最高价），如 0.03；0=不启用")
    ap.add_argument("--max-hold", type=int, default=2,
                    help="（timing 模式）单笔最长持有交易日，到期开盘卖出")
    ap.add_argument("--timing-sweep", action="store_true",
                    help="（timing 模式）扫描 max_hold{1,2,3,5}×止损{0,3%,5%}×止盈{0,5%,8%} 网格")
    ap.add_argument("--exit-rule", default="pct", choices=["pct", "llt", "rsrs"],
                    help="（timing 模式）研报退出规则: pct=百分比止盈止损(默认); "
                         "llt=低延迟趋势线拐头退出(广发); rsrs=阻力支撑相对强度弱势退出(光大/中金)")
    ap.add_argument("--llt-d", type=int, default=10,
                    help="（exit-rule llt）LLT 趋势线日数 d，alpha=2/(d+1)，默认 10")
    ap.add_argument("--rsrs-window", type=int, default=18,
                    help="（exit-rule rsrs）回归窗口 N，默认 18")
    ap.add_argument("--rsrs-zwin", type=int, default=240,
                    help="（exit-rule rsrs）zscore 窗口 M，默认 240")
    ap.add_argument("--rsrs-th", type=float, default=-1.0,
                    help="（exit-rule rsrs）zscore 卖出阈值，低于即退出，默认 -1.0")
    ap.add_argument("--index-filter", default="none", choices=["none", "ma20", "ma60"],
                    help="（timing 模式）指数均线门控: 信号日指数收盘低于 MA(n) 则当日不开新仓")
    ap.add_argument("--sentiment-gate", type=float, default=None,
                    help="（timing 模式）大盘情绪门控阈值(0-1)：融资余额+100-20动量同时>=该分位时禁止开仓，如 0.8。"
                         "复现 sentiment_timing_study 结论：两信号同时高位→大盘未来偏弱")
    ap.add_argument("--sentiment-roll", type=int, default=1000,
                    help="（--sentiment-gate）滚动分位窗口(交易日)，默认 1000")
    ap.add_argument("--sentiment-mode", default="and", choices=["and", "or"],
                    help="（--sentiment-gate）and=两信号同时高位才拦截(保守); or=任一高位就拦截(激进)")
    ap.add_argument("--money-flow-gate", type=float, default=None,
                    help="（timing 模式）融资资金流向门控阈值(0-1)：融资净买入占比 MA20-MA60 差值"
                         "滚动分位 <= 该值时禁止开仓（趋势下行减仓），如 0.1。"
                         "流量指标，大跌时精准归零，不会像融资余额存量那样长期高位导致空仓")
    ap.add_argument("--short-selling-gate", type=float, default=None,
                    help="（timing 模式）融券余量门控阈值(0-1)：融券余量 MA20-MA60 差值"
                         "滚动分位 <= 该值时禁止开仓（做空存量趋势下行减仓），如 0.15。"
                         "Spearman=0.175 全部指标最高，正相关（趋势上行→未来好）")
    ap.add_argument("--money-flow-diff", action="store_true",
                    help="（timing 模式）融资净买入占比 diff 直接法门控：diff(MA20-MA60) <= 0 → 空仓。"
                         "不取分位，直接用 diff 正负判断趋势。不滞后但拦截约50%时间")
    ap.add_argument("--index-ma-trend", type=int, default=None,
                    help="（timing 模式）大盘均线趋势门控：沪深300 < MA(N) → 空仓。"
                         "用于过滤融资客抄底误判。如 60 表示 MA60。"
                         "建议与 --money-flow-diff 配合使用（双重确认）")
    ap.add_argument("--soft-gate", default=None,
                    help="（timing 模式）软门控权重，格式 'w1,w2'：门控1(--money-flow-diff)权重w1，"
                         "门控2(--index-ma-trend)权重w2。仓位=门控1同意*w1+门控2同意*w2(上限1.0)。"
                         "如 '0.8,0.2' 表示门控1同意给80%仓位，门控2同意额外给20%。"
                         "非0/1硬门控，而是仓位平滑过渡。需同时指定 --money-flow-diff 和 --index-ma-trend")
    ap.add_argument("--composite-diff-gate", action="store_true",
                    help="（timing 模式）三指标融合 diff变化法门控：融资净买入占比+融资余额+100-20动量，"
                         "用 diff(MA20-MA60) 的1日差分判断趋势方向，投票>=2 可交易")
    ap.add_argument("--composite-diff-vote", type=int, default=2,
                    help="（--composite-diff-gate）投票阈值，默认 2（即 2/3 同意才可交易）")
    ap.add_argument("--composite-diff-period", type=int, default=1,
                    help="（--composite-diff-gate）差分天数，默认 1（1日差分）")
    ap.add_argument("--vote2-gate", action="store_true",
                    help="（timing 模式）VOTE2三指标投票门控：换手率(估)+成交额变化率+大盘MA60，"
                         "用 diff(MA20-MA60) 的20日差分判断趋势方向，投票>=2 可交易。"
                         "大盘择时最终选定策略（+55.09%总收益，2021-2026最优）")
    ap.add_argument("--vote2-diff-period", type=int, default=20,
                    help="（--vote2-gate）差分天数，默认 20（20日差分）")
    ap.add_argument("--vote2-ma", type=int, default=60,
                    help="（--vote2-gate）大盘均线天数，默认 60（MA60）")
    ap.add_argument("--vote2-vote", type=int, default=2,
                    help="（--vote2-gate）投票阈值，默认 2（即 2/3 同意才可交易）")
    ap.add_argument("--vote2-macd", action="store_true",
                    help="（--vote2-gate）加入大盘MACD作为第4个投票指标：DIF>DEA(金叉)→同意。"
                         "4指标投票，建议 --vote2-vote 2 或 3")
    ap.add_argument("--dual-mode", action="store_true",
                    help="（timing 模式）双仓轮动模式：资金分成2份各50%%，交替运作。"
                         "第一份T日信号→T+1买→T+2卖；第二份T+1信号→T+2买→T+3卖。"
                         "重复标的跳过买入并继续持有。退出规则：止盈+最长持有天数，不用LLT")
    ap.add_argument("--dual-add-overlap", action="store_true",
                    help="（--dual-mode）重复标的不跳过而是加仓（v2），默认跳过（v1）")
    ap.add_argument("--composite-gate", action="store_true",
                    help="（timing 模式）启用 4 指标组合门控：融资余额+100-20动量(高位减仓) "
                         "+ 融资净买入占比+换手率(低位减仓)，投票判断市场行情")
    ap.add_argument("--composite-high", type=float, default=0.8,
                    help="（--composite-gate）高位减仓阈值：融资余额/动量均线分位 >= 该值触发，默认 0.8")
    ap.add_argument("--composite-low", type=float, default=0.25,
                    help="（--composite-gate）低位减仓阈值：融资净买入/换手率分位 <= 该值触发，默认 0.25")
    ap.add_argument("--composite-mode", default="vote", choices=["and", "or", "vote"],
                    help="（--composite-gate）and=4个全触发才拦(保守); or=任一触发就拦(激进); "
                         "vote=>=N个触发才拦(折中)，默认 vote")
    ap.add_argument("--composite-vote", type=int, default=2,
                    help="（--composite-gate --composite-mode vote）触发数阈值，默认 2（即 2/4 触发才拦）")
    ap.add_argument("--capital", type=float, default=1_000_000.0, help="总资金（元），默认 100 万")
    ap.add_argument("--top", type=int, default=5, help="每日买入前 K 只")
    ap.add_argument("--start-date", default=None, help="回放起始信号日（含），默认全部")
    ap.add_argument("--end-date", default=None, help="回放结束信号日（含），默认全部")
    ap.add_argument("--out-dir", default=None, help="输出目录，默认 data/sim")
    ap.add_argument("--print-periods", action="store_true",
                    help="（week 模式）控制台打印每周期的买卖明细摘要")
    args = ap.parse_args()

    out_dir = args.out_dir or os.path.join(_BASE_DIR, "data", "sim")
    print(f"加载行情面板 ({args.universe}) ...", flush=True)
    open_p, high_p, low_p, close_p = load_price_panel(args.universe)
    print(f"加载预测选股: data/predict/predict_{args.universe}_{args.model}.csv ...", flush=True)
    picks = load_daily_picks(args.universe, args.model, args.top)
    if args.start_date:
        picks = {d: v for d, v in picks.items() if d >= args.start_date}
    if args.end_date:
        picks = {d: v for d, v in picks.items() if d <= args.end_date}
    if not picks:
        print("无有效信号日。")
        return
    print(f"信号日 {len(picks)} 天: {min(picks)} ~ {max(picks)}", flush=True)

    summaries = []
    if args.mode == "timing":
        if args.timing_sweep:
            print("\n=== 个股择时网格扫描: max_hold{1,2,3,5} × 止损{0,3%,5%} × 止盈{0,5%,8%} ===",
                  flush=True)
            print(f"{'参数':>14} {'期末净值':>8} {'总收益%':>8} {'年化%':>7} {'回撤%':>7} "
                  f"{'夏普':>5} {'费用(元)':>9} {'买笔数':>6} {'胜率':>6}", flush=True)
            rows = []
            for mh in (1, 2, 3, 5):
                for sp in (0.0, 0.03, 0.05):
                    for tp in (0.0, 0.05, 0.08):
                        s = simulate_timing(open_p, high_p, low_p, close_p, picks,
                                            sp, tp, args.trail_pct, mh,
                                            args.capital, args.top, out_dir,
                                            args.universe, args.model,
                                            write_trades=False)
                        rows.append(s)
                        _print_summary_row(
                            f"h{mh}s{round(sp*100)}t{round(tp*100)}", s)
            flat = []
            for s in rows:
                d = {k: v for k, v in s.items() if k != "exits"}
                d["exit_breakdown"] = "; ".join(f"{k}x{v}" for k, v in s["exits"].items())
                flat.append(d)
            os.makedirs(out_dir, exist_ok=True)
            pd.DataFrame(flat).to_csv(
                os.path.join(out_dir, f"portfolio_sim_{args.universe}_timing_sweep.csv"),
                index=False, encoding="utf-8-sig")
            print(f"\n网格汇总已写入 {out_dir}/portfolio_sim_{args.universe}_timing_sweep.csv",
                  flush=True)
        else:
            llt_turn = rsrs_z = gate = None
            if args.exit_rule == "llt":
                print(f"计算 LLT 拐头序列 (d={args.llt_d}) ...", flush=True)
                llt_turn = calc_llt_turn_series(close_p, args.llt_d)
            if args.exit_rule == "rsrs":
                print(f"计算 RSRS 序列 (N={args.rsrs_window}, M={args.rsrs_zwin}) ...",
                      flush=True)
                rsrs_z = calc_rsrs_series(high_p, low_p, args.rsrs_window, args.rsrs_zwin)
            if args.index_filter != "none":
                n_ma = int(args.index_filter[2:])
                print(f"计算指数 MA{n_ma} 门控 ...", flush=True)
                gate = index_ma_gate(args.universe, n_ma)
            if args.sentiment_gate is not None:
                print(f"计算大盘情绪门控 (阈值={args.sentiment_gate}, 窗口={args.sentiment_roll}) ...",
                      flush=True)
                s_gate = sentiment_gate(args.universe, args.sentiment_gate, args.sentiment_roll,
                                        args.sentiment_mode)
                if gate is not None:
                    # 与 index gate 合并：两个都允许才允许
                    gate = {d: (gate.get(d, True) and s_gate.get(d, True))
                            for d in set(gate) | set(s_gate)}
                else:
                    gate = s_gate
            if args.money_flow_gate is not None:
                print(f"计算主力资金门控 (阈值={args.money_flow_gate}) ...", flush=True)
                mf_gate = money_flow_gate(args.universe, args.money_flow_gate)
                if gate is not None:
                    gate = {d: (gate.get(d, True) and mf_gate.get(d, True))
                            for d in set(gate) | set(mf_gate)}
                else:
                    gate = mf_gate
            if args.money_flow_diff:
                print(f"计算融资资金门控 (diff变化法, {args.composite_diff_period}日差分) ...", flush=True)
                mfd_gate = money_flow_diff_gate(args.universe, args.composite_diff_period)
                if args.soft_gate is not None:
                    # 软门控模式：保留 mfd_gate 作为门控1，稍后与 ima_gate 合并成仓位
                    gate1 = mfd_gate
                elif gate is not None:
                    gate = {d: (gate.get(d, True) and mfd_gate.get(d, True))
                            for d in set(gate) | set(mfd_gate)}
                else:
                    gate = mfd_gate
            if args.index_ma_trend is not None:
                print(f"计算大盘MA{args.index_ma_trend}趋势门控 ...", flush=True)
                ima_gate = index_ma_trend_gate(args.universe, args.index_ma_trend)
                if args.soft_gate is not None:
                    # 软门控模式：保留 ima_gate 作为门控2，稍后与 mfd_gate 合并成仓位
                    gate2 = ima_gate
                elif gate is not None:
                    gate = {d: (gate.get(d, True) and ima_gate.get(d, True))
                            for d in set(gate) | set(ima_gate)}
                else:
                    gate = ima_gate
            if args.soft_gate is not None:
                # 软门控：仓位 = 门控1同意*w1 + 门控2同意*w2，上限1.0
                parts = [float(x) for x in args.soft_gate.split(",")]
                w1, w2 = parts[0], parts[1]
                g1 = gate1 if 'gate1' in dir() else {}
                g2 = gate2 if 'gate2' in dir() else {}
                all_dates = set(g1) | set(g2)
                gate = {}
                for d in all_dates:
                    v1 = 1.0 if g1.get(d, True) else 0.0
                    v2 = 1.0 if g2.get(d, True) else 0.0
                    gate[d] = min(v1 * w1 + v2 * w2, 1.0)
                print(f"软门控: 门控1权重={w1}, 门控2权重={w2}, 仓位=门控1*{w1}+门控2*{w2}(上限1.0)", flush=True)
                # 统计仓位分布
                pos_vals = list(gate.values())
                full_days = sum(1 for v in pos_vals if v >= 0.99)
                partial_days = sum(1 for v in pos_vals if 0.01 < v < 0.99)
                empty_days = sum(1 for v in pos_vals if v <= 0.01)
                print(f"  满仓{full_days}天 / 部分仓{partial_days}天 / 空仓{empty_days}天", flush=True)
            if args.short_selling_gate is not None:
                print(f"计算融券余量门控 (阈值={args.short_selling_gate}) ...", flush=True)
                ss_gate = short_selling_gate(args.universe, args.short_selling_gate)
                if gate is not None:
                    gate = {d: (gate.get(d, True) and ss_gate.get(d, True))
                            for d in set(gate) | set(ss_gate)}
                else:
                    gate = ss_gate
            if args.composite_gate:
                print(f"计算组合门控 (4指标 {args.composite_mode} "
                      f"high={args.composite_high} low={args.composite_low}) ...", flush=True)
                c_gate = composite_gate(args.universe, args.composite_high,
                                         args.composite_low, 1000,
                                         args.composite_mode, args.composite_vote)
                if gate is not None:
                    gate = {d: (gate.get(d, True) and c_gate.get(d, True))
                            for d in set(gate) | set(c_gate)}
                else:
                    gate = c_gate
            if args.composite_diff_gate:
                print(f"计算三指标融合门控 (diff变化法, {args.composite_diff_period}日差分, "
                      f"投票>={args.composite_diff_vote}) ...", flush=True)
                cd_gate = composite_diff_gate(args.universe, args.composite_diff_vote,
                                               args.composite_diff_period)
                if gate is not None:
                    gate = {d: (gate.get(d, True) and cd_gate.get(d, True))
                            for d in set(gate) | set(cd_gate)}
                else:
                    gate = cd_gate
            if args.vote2_gate:
                macd_str = "+MACD" if args.vote2_macd else ""
                print(f"计算VOTE2门控 (换手率+成交额变化率+大盘MA{args.vote2_ma}{macd_str}, "
                      f"{args.vote2_diff_period}日差分, 投票>={args.vote2_vote}) ...", flush=True)
                v2_gate = vote2_gate(args.universe, args.vote2_diff_period,
                                     args.vote2_ma, args.vote2_vote, args.vote2_macd)
                if gate is not None:
                    gate = {d: (gate.get(d, True) and v2_gate.get(d, True))
                            for d in set(gate) | set(v2_gate)}
                else:
                    gate = v2_gate
            gate_desc = args.index_filter if args.index_filter != "none" else "none"
            if args.sentiment_gate is not None:
                gate_desc += f"+sent{args.sentiment_gate}"
            if args.money_flow_gate is not None:
                gate_desc += f"+mf{args.money_flow_gate}"
            if args.money_flow_diff:
                gate_desc += f"+mfdiff{args.composite_diff_period}d"
            if args.index_ma_trend is not None:
                gate_desc += f"+ima{args.index_ma_trend}"
            if args.soft_gate is not None:
                gate_desc += f"+soft{args.soft_gate}"
            if args.short_selling_gate is not None:
                gate_desc += f"+ss{args.short_selling_gate}"
            if args.composite_gate:
                gate_desc += f"+comp{args.composite_mode}{args.composite_vote}" \
                            f"h{int(args.composite_high*100)}l{int(args.composite_low*100)}"
            if args.composite_diff_gate:
                gate_desc += f"+cdiff{args.composite_diff_period}d v{args.composite_diff_vote}"
            if args.vote2_gate:
                gate_desc += f"+vote2(d{args.vote2_diff_period}ma{args.vote2_ma}v{args.vote2_vote})"
            print(f"\n=== 模拟 个股择时（退出规则 {args.exit_rule} / 最长持有 {args.max_hold} 日 / 止损 "
                  f"{args.stop_pct or '无'} / 止盈 {args.take_pct or '无'} / "
                  f"移动止损 {args.trail_pct or '无'} / 门控 {gate_desc}）===",
                  flush=True)
            tag = (f"timing_{args.exit_rule}_h{args.max_hold}"
                   f"_s{round(args.stop_pct*100)}t{round(args.take_pct*100)}"
                   f"r{round(args.trail_pct*100)}")
            if args.index_filter != "none":
                tag += f"_{args.index_filter}"
            if args.sentiment_gate is not None:
                tag += f"_sent{int(args.sentiment_gate*100)}{args.sentiment_mode}"
            if args.money_flow_gate is not None:
                tag += f"_mf{int(args.money_flow_gate*100)}"
            if args.money_flow_diff:
                tag += f"_mfdiff{args.composite_diff_period}d"
            if args.index_ma_trend is not None:
                tag += f"_ima{args.index_ma_trend}"
            if args.soft_gate is not None:
                tag += f"_soft{args.soft_gate.replace(',','x')}"
            if args.short_selling_gate is not None:
                tag += f"_ss{int(args.short_selling_gate*100)}"
            if args.composite_gate:
                tag += f"_comp{args.composite_mode}{args.composite_vote}" \
                       f"h{int(args.composite_high*100)}l{int(args.composite_low*100)}"
            if args.composite_diff_gate:
                tag += f"_cdiff{args.composite_diff_period}dv{args.composite_diff_vote}"
            if args.vote2_gate:
                tag += f"_vote2d{args.vote2_diff_period}ma{args.vote2_ma}v{args.vote2_vote}"
            if args.dual_mode:
                # 双仓轮动模式
                tag += "_dual"
                if not args.dual_add_overlap:
                    tag += "_skip"
                s = simulate_dual_timing(open_p, high_p, low_p, close_p, picks,
                                         args.take_pct, args.max_hold,
                                         args.capital, args.top,
                                         out_dir, args.universe, args.model, tag=tag, gate=gate,
                                         dual_skip_overlap=not args.dual_add_overlap)
            else:
                s = simulate_timing(open_p, high_p, low_p, close_p, picks,
                                    args.stop_pct, args.take_pct, args.trail_pct,
                                    args.max_hold, args.capital, args.top,
                                    out_dir, args.universe, args.model, tag=tag,
                                    exit_rule=args.exit_rule, llt_turn=llt_turn,
                                    rsrs_z=rsrs_z, rsrs_th=args.rsrs_th, gate=gate)
            summaries.append(s)
    elif args.mode == "ndays":
        for n in [int(x) for x in str(args.holding_days).split(",") if x.strip()]:
            print(f"\n=== 模拟 N={n} 仓 / 持有 {n} 日 ===", flush=True)
            s = simulate_ndays(open_p, close_p, picks, n, args.capital, args.top,
                               out_dir, args.universe, args.model)
            summaries.append(s)
    else:
        print("\n=== 模拟 自然周周期（周一开盘买 / 周五或节前收盘卖）===", flush=True)
        s = simulate_week(open_p, close_p, picks, args.capital, args.top,
                          out_dir, args.universe, args.model)
        summaries.append(s)
        if args.print_periods:
            print("\n---- 周期明细 ----", flush=True)
            rows = pd.read_csv(os.path.join(out_dir, f"portfolio_sim_{args.universe}_week_periods.csv"),
                               encoding="utf-8-sig")
            for _, p in rows.iterrows():
                print(f"  周期 {p['period']} | 预测 {p['signal_date'] or '-':>10} | "
                      f"买 {p['first_day']} 卖 {p['last_day']} | "
                      f"{int(p['buy_orders'])} 笔/{int(p['lots'])} 手 | "
                      f"买 {p['buy_amount']:>9.0f} 卖 {p['sell_amount']:>9.0f} | "
                      f"费 {p['fee']:>6.0f} | 净 {p['net_pnl']:>+8.0f} ({p['ret_pct']:+.2f}%)",
                      flush=True)

    bench = index_benchmark(args.universe, min(picks), max(picks))
    print(f"\n==== 对照表（资金 {args.capital:.0f} 元，top{args.top}） ====", flush=True)
    print(f"{'模式':>14} {'期末净值':>8} {'总收益%':>8} {'年化%':>7} {'回撤%':>7} "
          f"{'夏普':>5} {'费用(元)':>9} {'买笔数':>6} {'胜率':>6}", flush=True)
    for s in summaries:
        if s["mode"] == "timing":
            label = (f"{s.get('exit_rule', 'pct')}-h{s['max_hold']}"
                     f"s{round(s['stop_pct']*100)}t{round(s['take_pct']*100)}")
        elif s["mode"] == "dual":
            label = f"dual-h{s['max_hold']}t{round(s['take_pct']*100)}"
        elif s["mode"] == "week":
            label = "week"
        else:
            label = str(s["holding_days"])
        _print_summary_row(label, s)
    for s in summaries:
        print(f"[{s['mode']}{s.get('holding_days', '')}] 买入 {s['buy_orders']} 笔 | "
              f"弃单 {s.get('skipped_lots', 0)} | 弃信号 {s.get('skipped_signal', 0)} | 涨停跳过 {s.get('skipped_limit_up', 0)} | "
              f"已平仓 {s.get('closed_trades', 0)} 笔 | 总费用 {s.get('total_fee', 0):.0f} 元", flush=True)
        if s["mode"] == "timing" and s.get("exits"):
            print("    退出原因:", " | ".join(f"{k} {v} 笔" for k, v in s["exits"].items()),
                  flush=True)
    if bench is not None:
        print(f"同期 {args.universe} 指数收益: {bench*100:.2f}%", flush=True)

    # 详细指标 + 分月评测（factor_predict.py 同风格；逐笔台账从输出目录回读）
    if len(summaries) == 1:
        s = summaries[0]
        if s["mode"] == "timing":
            label = s.get("tag") or (f"timing_{s.get('exit_rule', 'pct')}_h{s['max_hold']}"
                                     f"_s{round(s['stop_pct']*100)}t{round(s['take_pct']*100)}"
                                     f"r{round(s['trail_pct']*100)}")
        elif s["mode"] == "dual":
            label = s.get("tag") or f"dual_h{s['max_hold']}t{round(s['take_pct']*100)}"
        elif s["mode"] == "week":
            label = "week"
        else:
            label = f"{s['holding_days']}d"
        trades_csv = os.path.join(out_dir, f"portfolio_sim_{args.universe}_{label}_trades.csv")
        if os.path.exists(trades_csv):
            trades_df = pd.read_csv(trades_csv, encoding="utf-8-sig", low_memory=False)
            eq_csv = os.path.join(out_dir, f"portfolio_sim_{args.universe}_{label}_equity.csv")
            eq_df = pd.read_csv(eq_csv, encoding="utf-8-sig") if os.path.exists(eq_csv) else None
            if eq_df is not None:
                _print_detailed_report(eq_df, trades_df, args.capital)
        else:
            print(f"\n（未找到台账文件 {trades_csv}，跳过详细指标）", flush=True)

    print(f"\n台账（逐笔: 预测/买入/卖出时间·手数·金额·费用·净盈亏）已写入 {out_dir}/", flush=True)


if __name__ == "__main__":
    main()