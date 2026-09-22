# -*- coding: utf-8 -*-
"""
日内做T策略复现引擎（单票版, 基于B站视频【机器学习框架06】截图还原）
================================================================================
机制: 先卖后买做T —— 底仓先在冲高时卖出, 回落后买回, 赚差价给底仓降成本。

  卖出: 分钟收盘价 >= 日内累计VWAP + k_sell*ATR 时, 下一分钟开盘卖出底仓
  买回: 价格回落至 VWAP - k_buy*ATR 时, 下一分钟开盘买回
  保护: 14:55 无条件强平; 涨停不卖/跌停不买(顺延); 强势日(>=5%)不做
  改进链: 基线(对称0.3/0.3) -> +快买(k_buy=0.1)+涨停约束
          -> +强势日过滤 + 尾盘放宽(14:30后回到卖价附近即保本接回)

无未来函数: 信号看当分钟收盘, 下一分钟开盘成交;
           ATR 用前 min(14, 可得) 日 TR 均值(含跳空), 再 shift(1)。

批量版（中证800全市场）: scripts/test_intraday_csi800.py
"""
import pandas as pd, numpy as np


def load_data(min_csv, day_csv):
    """读单票分钟/日频CSV（宽聚导出格式: Date列带时区）。
    日频前置算好 ATR14 与 前收: ATR = TR的14日均值再shift(1), 当日只用T-1及以前信息。"""
    m = pd.read_csv(min_csv, parse_dates=['Date'])
    m['dt'] = m['Date'].dt.tz_convert('Asia/Shanghai').dt.tz_localize(None)  # 转北京时间去时区
    m['date'] = m['dt'].dt.date
    m = m[m['Volume'] > 0].copy()  # 剔除停牌/无成交bar
    d = pd.read_csv(day_csv, parse_dates=['Date'])
    d['date'] = d['Date'].dt.tz_convert('Asia/Shanghai').dt.tz_localize(None).dt.date
    d = d.sort_values('date').reset_index(drop=True)
    pc = d['Close'].shift(1)  # 前收盘
    # TR = max(高-低, |高-昨收|, |低-昨收|), 含跳空缺口
    tr = pd.concat([d['High']-d['Low'], (d['High']-pc).abs(), (d['Low']-pc).abs()], axis=1).max(axis=1)
    d['ATR'] = tr.rolling(14, min_periods=1).mean().shift(1)  # shift(1): 当日ATR不含当日
    d['prev_close'] = pc
    return m, d


def fee_sell(amount):
    """卖出费用: 佣金万3(最低5元) + 印花税万5 + 过户费十万1"""
    return max(amount*3e-4, 5) + amount*5e-4 + amount*1e-5


def fee_buy(amount):
    """买入费用: 佣金万3(最低5元) + 过户费十万1"""
    return max(amount*3e-4, 5) + amount*1e-5


def backtest(m, d, k_sell=0.3, k_buy=0.1, limit_guard=True, strong_filter=True,
             tail_relax=True, shares=100, up_lim=0.095, dn_lim=-0.095, eps=0.001):
    """逐日逐bar回测。参数:
      k_sell       卖出阈值: VWAP上方 k_sell*ATR 触发卖出
      k_buy        买回阈值: VWAP下方 k_buy*ATR 触发买回(0.1=快买, 比卖价回落少也接)
      limit_guard  涨跌停保护: 涨幅>=up_lim不卖(封板卖不出/卖飞), 跌幅<=dn_lim不买
      strong_filter 强势日过滤: 涨幅>=5%的票当日不做T(趋势股容易卖飞)
      tail_relax   尾盘放宽: 14:30后价格回到卖价±eps内即保本接回, 防止强平吃亏
      shares       每笔股数(底仓单位)
    返回 (成交明细DataFrame, 汇总dict)。"""
    atr_map = dict(zip(d['date'], d['ATR'])); pc_map = dict(zip(d['date'], d['prev_close']))
    trades = []
    for day, g in m.groupby('date'):
        atr, pc = atr_map.get(day), pc_map.get(day)
        if atr is None or np.isnan(atr) or pc is None or pc <= 0: continue  # 无ATR(上市首日等)跳过
        g = g.sort_values('dt').reset_index(drop=True)
        tp = (g['High']+g['Low']+g['Close'])/3                 # 典型价(高+低+收)/3
        cv = (tp*g['Volume']).cumsum() / g['Volume'].cumsum()   # 日内累计VWAP, 当日公允价锚
        pos, sell_px, sell_i = 0, 0.0, -1                       # pos=1表示持有T腿(已卖待买回)
        for i in range(len(g)-1):
            c, nxt_o = g.loc[i,'Close'], g.loc[i+1,'Open']     # 信号看当分钟收盘, 下一分钟开盘成交
            chg, t = c/pc - 1, g.loc[i,'dt'].time()             # chg=相对昨收涨幅
            if pos == 0:
                # ---- 持底仓状态: 找卖点 ----
                if strong_filter and chg >= 0.05: continue      # 强势日不做T
                if c >= cv[i] + k_sell*atr:                     # 冲破VWAP+k_sell*ATR → 卖
                    if limit_guard and chg >= up_lim: continue  # 涨停附近不卖
                    sell_px, sell_i = nxt_o, i+1; pos = 1
            else:
                # ---- 持T腿状态: 找买回点 ----
                done = False
                if tail_relax and t >= pd.Timestamp('14:30').time() and c <= sell_px*(1+eps):
                    px, done = nxt_o, True                      # 尾盘回到卖价附近 → 保本接回
                elif c <= cv[i] - k_buy*atr:                    # 回落到VWAP-k_buy*ATR → 获利买回
                    if chg <= dn_lim: continue                  # 跌停不买(接飞刀)
                    px, done = nxt_o, True
                if done:
                    gp = (sell_px-px)*shares                    # 毛利 = 卖价-买价 (先卖后买)
                    f  = fee_sell(sell_px*shares) + fee_buy(px*shares)
                    trades.append(dict(day=day, sell=sell_px, buy=px, gross=gp, fee=f, net=gp-f,
                                       forced=False, sell_t=str(g.loc[sell_i,'dt'].time())[:5],
                                       buy_t=str(g.loc[i+1,'dt'].time())[:5]))
                    pos = 0
        if pos == 1:
            # 14:55 无条件强平（最后一根bar收盘价近似）: 未等到回落, 尾盘必须接回
            last = g.iloc[-1]
            gp = (sell_px-last['Close'])*shares
            f  = fee_sell(sell_px*shares) + fee_buy(last['Close']*shares)
            trades.append(dict(day=day, sell=sell_px, buy=last['Close'], gross=gp, fee=f, net=gp-f,
                               forced=True, sell_t=str(g.loc[sell_i,'dt'].time())[:5], buy_t='14:55'))
    t = pd.DataFrame(trades)
    if t.empty: return t, {}
    # ---- 汇总指标 ----
    win, los = t[t.net>0], t[t.net<=0]
    pf = win.net.sum()/abs(los.net.sum()) if los.net.sum() != 0 else np.inf
    summ = dict(交易笔数=len(t), 触发天数=t.day.nunique(), 总盈亏=round(t.net.sum(),0),
                胜率=f"{len(win)/len(t)*100:.1f}%", PF=round(pf,2), 强平笔数=int(t.forced.sum()),
                强平亏损=round(t[t.forced].net.sum(),0), 日均盈亏=round(t.net.sum()/t.day.nunique(),0),
                最大单笔亏损=round(t.net.min(),0))
    return t, summ


def backtest_screened(m, d, min_amp=0.04, **kw):
    """候选筛选版: 仅当昨日振幅 (昨高-昨低)/昨收 >= min_amp 的日子才做T ——
    波动太小的日子做T差价覆盖不了费用。需要日频先算好 amp_y 列。"""
    keep = set(d.loc[d['amp_y']>=min_amp, 'date'])
    return backtest(m[m['date'].isin(keep)], d, **kw)


if __name__ == '__main__':
    m, d = load_data('002594_5m.csv', '002594_1d.csv')
    trades, summary = backtest(m, d)   # 最终版默认参数
    print(summary); print(trades)
