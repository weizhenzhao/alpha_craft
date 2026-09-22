#!/usr/bin/env python3
"""backtrader 生产版骨架：复用 alpha_craft 的预测 + 日线，跑 top5/take5%/maxhold2/VOTE2。
目的：和 portfolio_simulator.py 的 sim_vote2_new (NAV 2.0972) 对比，评估迁移成本。

生产版 = 零未来数据：所有决策在成交日开盘做出（next_open + cheat-on-open），
sizing 用下单那一刻已知的开盘价 open[0]，涨停判断用 open[0] vs close[-1]（昨收）。
与 simulator 的残余差异只有两类，均为框架固有：
  1) 盘中止盈的卖出款开盘时不可用（simulator 按天回放，当日卖出款当日开盘即可花，
     含轻微前视；生产版开盘时不知道盘中能否止盈，只能不计入）
  2) 路径分叉：一边持仓/现金轨迹不同 → 后续候选集与仓位不同，噪声会复利放大。
"""
from __future__ import annotations
import sys, json, datetime
from pathlib import Path
import pandas as pd
import backtrader as bt

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
UNIVERSE = "csi300"
CAPITAL = 1_000_000.0
TOP = 5
TAKE_PCT = 0.05
MAX_HOLD = 2
PRED_START = "2025-01-01"   # 回测信号区间起点（对齐原 predict CSV 的范围）
PRED_END = None             # None = 因子缓存最后一天

# ---- 1. 内存直算预测（串联预测流程，不读 CSV）→ picks: {signal_date: [(code, score, name), ...]} ----
def load_picks():
    try:
        from factor_predict import predict_range      # 脚本方式运行（factor_gen/ 在 sys.path）
    except ImportError:
        from factor_gen.factor_predict import predict_range  # 包方式导入
    df = predict_range(start_date=PRED_START, end_date=PRED_END,
                       universe=UNIVERSE, top=TOP)
    picks = {}
    for dt, g in df.groupby(pd.to_datetime(df["dt"]).dt.strftime("%Y-%m-%d")):
        picks[dt] = [(str(r["代码"]), float(r["predicted_future_return"]), str(r["股票名称"]))
                    for _, r in g.iterrows()]
    return picks

# ---- 2. VOTE2 门控（复用 simulator 的算法，inline 避免依赖 qmt_client）----
def vote2_gate():
    sc = DATA / f"{UNIVERSE}_jq" / f"{UNIVERSE}_sentiment_daily.csv"
    if not sc.exists():
        return {}
    s = pd.read_csv(sc, encoding="utf-8-sig")
    s["交易日期"] = pd.to_datetime(s["交易日期"]).dt.strftime("%Y-%m-%d")
    s = s.sort_values("交易日期").reset_index(drop=True)
    ic = DATA / f"{UNIVERSE}_jq" / f"{UNIVERSE}_jq_index_daily.csv"
    idx = pd.read_csv(ic, encoding="utf-8-sig")
    idx["trade_date"] = pd.to_datetime(idx["trade_date"]).dt.strftime("%Y-%m-%d")
    idx = idx.rename(columns={"trade_date": "交易日期", "close": "指数收盘"})
    s = s.merge(idx[["交易日期", "指数收盘"]], on="交易日期", how="inner")
    close = pd.to_numeric(s["指数收盘"], errors="coerce")
    amt = pd.to_numeric(s["成交额(亿元)"], errors="coerce")
    pc = DATA / f"{UNIVERSE}_jq" / f"{UNIVERSE}_jq_stock_daily.csv"
    p = pd.read_csv(pc, usecols=["dt", "总市值(万元)"], encoding="utf-8-sig")
    p["dt"] = pd.to_datetime(p["dt"].astype(str).str[:10]).dt.strftime("%Y-%m-%d")
    mc = p.groupby("dt")["总市值(万元)"].sum() / 1e4
    s["_mc"] = s["交易日期"].map(mc)
    tr = amt / s["_mc"]
    ac = amt / amt.rolling(60).mean() - 1
    d1 = tr.rolling(20).mean() - tr.rolling(60).mean()
    g1 = ((d1 - d1.shift(20)) > 0).astype(int)
    d2 = ac.rolling(20).mean() - ac.rolling(60).mean()
    g2 = ((d2 - d2.shift(20)) > 0).astype(int)
    g3 = (close > close.rolling(60).mean()).astype(int)
    v = g1 + g2 + g3
    gate = {}
    for i, d in enumerate(s["交易日期"]):
        gate[d] = True if i >= len(v) or pd.isna(v.iloc[i]) else int(v.iloc[i]) >= 2
    return gate

# ---- 3. A 股手续费：佣金万3最低5 + 过户费万0.1双边 + 印花税万5仅卖出 ----
class AShareCommInfo(bt.CommInfoBase):
    # percabs=True 必须加：否则 backtrader 把 commission 当"百分数"再 /100（万3 变万0.03）
    params = dict(commission=3e-4, min_commission=5.0, transfer=1e-5, stamp=5e-4,
                  percabs=True)
    def getcommission(self, size, price):
        # backtrader 用 size 正负区分买卖：>0 买，<0 卖
        gross = abs(size) * price
        comm = max(gross * self.p.commission, self.p.min_commission)
        fee = comm + gross * self.p.transfer
        if size < 0:  # 卖出收印花税
            fee += gross * self.p.stamp
        return fee

# ---- 4. 策略（生产版，零未来数据）----
# 时序（对齐 portfolio_simulator.simulate_timing）：
#   信号日 S 收盘出预测 → S+1 开盘买入 → 持有 max_hold 个交易日后开盘卖出（到期）
#   止盈线 = 成交价*(1+take_pct)，跳空按开盘、盘中触及按线价（sitting limit 单自动成交，
#   买入成交后才挂出 → 从持有第 2 天起生效，与 simulator 的 T+1 跳过一致）
# cheat-on-open（set_coo(True)）下，next_open() 在每根 bar 开盘前调用，此处下的单在
# 【本 bar 开盘】成交——所以决策放在成交日当天早上，全部价格均为下单那一刻已知：
#   sizing 用 open[0]（市价单的成交价）；涨停判断 open[0] vs close[-1]（昨收=信号日收盘）
# 同日卖买资金释放：同一开盘内卖单先下先成交、回笼现金买单可用；下单时把"开盘必成交的
#   卖出"（到期 + 跳空止盈 open>=线）按 open[0] 精确计入可用资金，不多不少。
#   盘中止盈（open<线）开盘时不知能否成交 → 不计入回笼、不从 held 排除（诚实口径；
#   这是与 simulator 唯一的系统性口径差：simulator 按天回放，盘中止盈款当日开盘即可花）。
# 递增分配：per = 可用现金/remaining 逐笔重算，跳过的候选释放额度给后面的票
#   （simulator 的 cash/remaining 同款）。
class AlphaCraft(bt.Strategy):
    params = dict(picks=None, gate=None, cal=None, real_days=None,
                  take_pct=0.05, max_hold=2, top=5)

    def __init__(self):
        self.order_refs = {}      # data -> buy_idx（成交日在 cal 中的索引）
        self.tp_orders = {}       # data -> 止盈 limit 订单
        self.pending_buy = {}     # order.ref -> (data, buy_idx) 买单未成交前
        # 逐笔台账（对账用）
        self.tp_lines = {}        # data -> 止盈线（判定跳空/盘中）
        self.exit_reason = {}     # data -> "到期"（到期卖单标记）
        self.open_entries = {}     # data -> entry dict
        self.closed_trades = []    # 已平仓台账
        self.skipped = []          # 被拒/弃单诊断
        self.limit_up_skips = 0    # 开盘涨停跳过计数（对齐 simulator 的 skipped_limit_up）
        self.equity_curve = []     # 每日 (日期, 期末权益, 期末现金)，供净值导出/报表

    def next(self):
        # 每根 bar 收盘后记录权益与现金（next_open 是开盘前，这里不影响任何下单逻辑）
        self.equity_curve.append((self._curdate(), self.broker.getvalue(), self.broker.getcash()))

    def _trade_id(self):
        return len(self.closed_trades) + 1

    def _curdate(self):
        return self.data.datetime.date(0).strftime("%Y-%m-%d")

    def _cal_idx(self, date_str):
        try:
            return self.p.cal.index(date_str)
        except ValueError:
            return -1

    @staticmethod
    def _sell_cost(gross):
        # 卖方费用口径同 AShareCommInfo：佣金万3最低5 + 过户费万0.1 + 印花税万5
        return max(gross * 3e-4, 5.0) + gross * 1e-5 + gross * 5e-4

    def next_open(self):
        cur = self._curdate()
        if cur not in self.p.cal:
            return
        idx = self._cal_idx(cur)

        # ---- 卖出 + 统计"开盘即成交"的回笼现金（到期市价卖 / 跳空止盈自动成交）----
        avail = self.broker.getcash()
        tp_fill_names = set()
        for d in list(self.order_refs):
            buy_idx = self.order_refs[d]
            pos = self.getposition(d)
            if pos.size <= 0:
                continue
            # 停牌日（ffill 幻影 bar）：到期卖顺延到下一个真实交易日；
            # 同时撤掉 TP 限价单——broker 不知道今天停牌，会拿幻影价格自动成交（复牌日重挂）
            if self.p.real_days is not None and cur not in self.p.real_days.get(d._name, set()):
                self._cancel_tp(d)
                continue
            o = d.open[0]   # 本 bar 开盘价：市价单/可成交限价单的成交价，此刻已知
            if o <= 0 or pd.isna(o):
                continue
            if idx - buy_idx >= self.p.max_hold:
                # 到期：撤止盈，市价卖在开盘
                self._cancel_tp(d)
                self.exit_reason[d] = "到期"
                self.sell(data=d, size=pos.size)
                self.order_refs.pop(d, None)
                avail += pos.size * o - self._sell_cost(pos.size * o)
            else:
                line = self.tp_lines.get(d)
                # 停牌期间被撤的 TP 在复牌日重挂（本开盘跳空过线仍按开盘价成交）
                if line is not None and d not in self.tp_orders:
                    self.tp_orders[d] = self.sell(
                        data=d, size=pos.size, exectype=bt.Order.Limit,
                        price=line, valid=datetime.datetime.max)
                # 跳空止盈：开盘 >= 线 → 止盈限价单本开盘自动成交，回笼可计入、当日可再买
                if line is not None and o >= line:
                    avail += pos.size * o - self._sell_cost(pos.size * o)
                    tp_fill_names.add(d._name)
                # 盘中止盈（open < 线）：开盘时不知能否成交，不计入、不排除（诚实口径）

        # ---- 买入：信号来自昨日（S）收盘，今日（S+1）开盘成交 ----
        sig = self.p.cal[idx - 1] if idx >= 1 else None
        if sig is None or sig not in self.p.picks:
            return
        if self.p.gate is not None and not self.p.gate.get(sig, True):
            return
        # 预计本开盘止盈成交的票从 held 排除（simulator 当日卖完可再买）
        held = {d._name for d in self.order_refs} - tp_fill_names
        cands = [c for c in self.p.picks[sig] if c[0] not in held]
        if not cands:
            return
        cash = avail
        remaining = len(cands)
        for code, score, name in cands:
            d = self.datas_by_name.get(code)
            if d is None:
                remaining -= 1
                continue
            # 今日必须是该股真实交易日，否则停牌幻影 bar，跳过
            if self.p.real_days is not None and cur not in self.p.real_days.get(code, set()):
                remaining -= 1
                continue
            o = d.open[0]
            if o <= 0 or pd.isna(o):
                remaining -= 1
                continue
            # 涨停跳过：今开 >= 昨收（=信号日收盘）* (1 + 9.97%/19.97%)
            pc = d.close[-1]
            if pc > 0 and not pd.isna(pc):
                lp = 0.1997 if code.startswith(("300", "688")) else 0.0997
                if o >= pc * (1 + lp):
                    self.limit_up_skips += 1
                    remaining -= 1
                    continue
            per = cash / max(remaining, 1)
            size = int(per / o / 100) * 100
            if size < 100:
                remaining -= 1
                continue
            # 金额+费用（买方口径同 AShareCommInfo），逐笔扣减可用现金
            amount = size * o
            fee = max(amount * 3e-4, 5.0) + amount * 1e-5
            if amount + fee > cash:
                remaining -= 1
                continue
            cash -= amount + fee
            remaining -= 1
            order = self.buy(data=d, size=size)
            self.pending_buy[order.ref] = (d, idx)   # 成交日 = 今日；notify_order 登记 + 挂止盈

    def _cancel_tp(self, d):
        tp = self.tp_orders.pop(d, None)
        if tp is not None:
            self.broker.cancel(tp)

    def notify_order(self, order):
        ref = order.ref
        # ---- 买单成交：登记持仓 + 挂止盈限价单 + 记 entry ----
        if order.status == order.Completed and order.isbuy():
            data, buy_idx = self.pending_buy.pop(ref, (order.data, -1))
            self.order_refs[data] = buy_idx
            price = order.executed.price
            line = price * (1 + self.p.take_pct)
            tp = self.sell(data=data, size=order.executed.size,
                           exectype=bt.Order.Limit, price=line,
                           valid=datetime.datetime.max)
            self.tp_orders[data] = tp
            self.tp_lines[data] = line
            size = abs(order.executed.size)
            amount = size * price
            fee = abs(order.executed.comm)
            self.open_entries[data] = dict(
                trade_id=self._trade_id(), code=data._name,
                signal_date=self.p.cal[buy_idx - 1] if buy_idx >= 1 else "",
                buy_date=self.p.cal[buy_idx], buy_price=price, size=size,
                buy_amount=amount, buy_fee=fee, buy_idx=buy_idx,
            )
            return
        # ---- 卖单成交（到期市价 或 止盈限价）：配对 entry，记 exit ----
        if order.status == order.Completed and order.issell():
            data = order.data
            entry = self.open_entries.pop(data, None)
            if entry is None:
                return
            price = order.executed.price
            size = abs(order.executed.size)   # 卖单 executed.size 为负，取绝对值
            amount = size * price
            fee = abs(order.executed.comm)
            # 卖出日 = 当前 bar 在 cal 中的索引
            cur = data.datetime.date(0).strftime("%Y-%m-%d")
            sell_idx = self._cal_idx(cur)
            # 退出原因
            if order.exectype == bt.Order.Limit:
                line = self.tp_lines.get(data, price)
                reason = "跳空止盈" if price > line * (1 + 1e-9) else "止盈"
            else:
                reason = self.exit_reason.pop(data, "到期")
            self.tp_lines.pop(data, None)
            self.tp_orders.pop(data, None)
            self.order_refs.pop(data, None)
            cost = entry["buy_amount"] + entry["buy_fee"]
            net = (amount - fee) - cost
            self.closed_trades.append(dict(
                trade_id=entry["trade_id"], code=entry["code"],
                signal_date=entry["signal_date"],
                buy_date=entry["buy_date"], buy_price=entry["buy_price"],
                size=size, buy_amount=entry["buy_amount"], buy_fee=entry["buy_fee"],
                sell_date=cur, sell_price=price, sell_amount=amount, sell_fee=fee,
                hold_days=sell_idx - entry["buy_idx"] if sell_idx >= 0 else 0,
                net_pnl=net, ret_pct=net / cost * 100 if cost > 0 else 0.0,
                reason=reason,
            ))
            return
        # ---- 止盈限价单被撤（到期时主动撤）：清理 tp 引用 ----
        if order.status in (order.Canceled, order.Margin, order.Rejected) and order.exectype == bt.Order.Limit:
            for d, tp in list(self.tp_orders.items()):
                if tp is order:
                    self.tp_orders.pop(d, None)
                    self.tp_lines.pop(d, None)
            return
        # ---- 买单被拒/撤/保证金不足：清理 pending + 记诊断 ----
        if order.status in (order.Rejected, order.Margin, order.Canceled) and order.isbuy():
            self.pending_buy.pop(ref, None)
            self.skipped.append(dict(code=order.data._name,
                                     status=order.getstatusname(),
                                     size=order.created.size))
            return


def main():
    print(f"内存直算预测（{PRED_START} ~ 因子缓存末日，串联预测流程，不读 CSV）...")
    picks = load_picks()
    print(f"  信号日 {len(picks)} 天: {min(picks)} ~ {max(picks)}")
    print("计算 VOTE2 门控...")
    gate = vote2_gate()

    # 只加载出现在 picks 里的股票，减少 DataFeed 数量
    codes = sorted({c for pl in picks.values() for c, _, _ in pl})
    print(f"  需要加载 {len(codes)} 只股票的 DataFeed")

    print("加载日线面板...")
    df = pd.read_csv(DATA / f"{UNIVERSE}_jq" / f"{UNIVERSE}_jq_stock_daily.csv",
                     encoding="utf-8-sig",
                     usecols=["代码", "dt", "开盘价(元)", "最高价(元)", "最低价(元)", "收盘价(元)", "成交量(万股)"])
    df["dt"] = pd.to_datetime(df["dt"].astype(str).str[:10])
    df = df[df["代码"].isin(codes)]
    # 限定回测区间到 picks 范围
    start = pd.to_datetime(min(picks)) - pd.Timedelta(days=10)
    end = pd.to_datetime(max(picks)) + pd.Timedelta(days=20)
    df = df[(df["dt"] >= start) & (df["dt"] <= end)]

    # 统一交易日历（用 picks 的信号日 + 区间内所有出现过的日期的并集）
    cal_dates_dt = sorted(df["dt"].unique())
    cal_dates = [d.strftime("%Y-%m-%d") for d in cal_dates_dt]  # 字符串版，给策略用

    # cheat_on_open=True 是 next_open() 被调用的总开关（cerebro 参数），
    # broker_coo=True（默认）会自动调 broker.set_coo(True) 让订单在本 bar 开盘成交。
    cerebro = bt.Cerebro(stdstats=False, cheat_on_open=True)
    cerebro.broker.setcash(CAPITAL)
    cerebro.broker.addcommissioninfo(AShareCommInfo())
    cerebro.broker.set_coc(False)
    # 关掉"提交时伪执行现金预检"：它把跳空止盈的限价卖单按止盈线价（而非实际跳空开盘价）
    # 估算回款，导致现金够的买单被误 Margin 拒单。正式成交时仍有真实现金检查，不会透支。
    cerebro.broker.set_checksubmit(False)

    datas_by_name = {}
    real_days = {}   # code -> set(真实交易日字符串)，用于过滤 ffill 造的停牌幻影 bar
    for code, g in df.groupby("代码"):
        real_days[code] = set(g["dt"].dt.strftime("%Y-%m-%d"))
        g = g.sort_values("dt").set_index("dt")
        g = g.rename(columns={"开盘价(元)": "open", "最高价(元)": "high",
                              "最低价(元)": "low", "收盘价(元)": "close",
                              "成交量(万股)": "volume"})
        # reindex 到统一日历并 ffill，让所有 feed 对齐（停牌日填昨收，驱动主时钟）
        g = g.reindex(cal_dates_dt).ffill()
        feed = bt.feeds.PandasData(dataname=g[["open", "high", "low", "close", "volume"]],
                                   name=code, plot=False)
        cerebro.adddata(feed, name=code)
        datas_by_name[code] = feed

    cerebro.addstrategy(AlphaCraft, picks=picks, gate=gate, cal=cal_dates,
                        real_days=real_days,
                        take_pct=TAKE_PCT, max_hold=MAX_HOLD, top=TOP)
    # 给策略挂 datas_by_name（通过 cerebro 的 _datas 在策略里可访问，这里用全局 hack）
    AlphaCraft.datas_by_name = datas_by_name  # 简化：类属性注入

    # 分析器
    cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name="sharpe", timeframe=bt.TimeFrame.Days)
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name="dd")
    cerebro.addanalyzer(bt.analyzers.Returns, _name="ret")
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="ta")

    print("运行回测（事件驱动，可能要几分钟）...")
    results = cerebro.run()
    strat = results[0]
    final = cerebro.broker.getvalue()
    print("\n" + "=" * 50)
    print("backtrader 结果")
    print("=" * 50)
    print(f"  期末权益: {final:,.0f} 元")
    print(f"  期末净值: {final/CAPITAL:.4f}")
    print(f"  累计收益: {(final/CAPITAL-1)*100:.2f}%")
    try:
        sh = strat.analyzers.sharpe.get_analysis()
        print(f"  夏普: {sh.get('sharperatio', float('nan'))}")
    except Exception as e:
        print(f"  夏普: N/A ({e})")
    try:
        dd = strat.analyzers.dd.get_analysis()
        print(f"  最大回撤: {dd.max.drawdown:.2f}%")
    except Exception:
        print("  最大回撤: N/A")
    try:
        ta = strat.analyzers.ta.get_analysis()
        print(f"  总交易: {ta.get('total', {}).get('total', 0)} 笔")
    except Exception:
        pass
    print(f"\n  对比 portfolio_simulator sim_vote2_new: NAV 2.0972 (+109.72%)")

    # ---- 导出逐笔台账（对账用，与 simulator 同格式子集）----
    out_dir = DATA / "sim_bt_demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    trades = strat.closed_trades
    if trades:
        tdf = pd.DataFrame(trades)
        tdf = tdf.rename(columns={
            "trade_id": "交易编号", "code": "股票代码",
            "signal_date": "信号日期", "buy_date": "买入日期",
            "buy_price": "买入价格", "size": "股数",
            "buy_amount": "买入金额", "buy_fee": "买入费用",
            "sell_date": "卖出日期", "sell_price": "卖出价格",
            "sell_amount": "卖出金额", "sell_fee": "卖出费用",
            "hold_days": "持有交易日", "net_pnl": "净盈亏",
            "ret_pct": "净收益率(%)", "reason": "备注",
        })
        tdf.to_csv(out_dir / f"bt_demo_{UNIVERSE}_trades.csv",
                   index=False, encoding="utf-8-sig")
        print(f"\n  逐笔台账: {len(trades)} 笔 → {out_dir / f'bt_demo_{UNIVERSE}_trades.csv'}")
        print(f"  涨停跳过: {strat.limit_up_skips} 笔（对齐 simulator 的 skipped_limit_up）")
        print(f"  弃单诊断: {len(strat.skipped)} 笔 → {out_dir / f'bt_demo_{UNIVERSE}_skipped.csv'}")
        if strat.skipped:
            pd.DataFrame(strat.skipped).to_csv(
                out_dir / f"bt_demo_{UNIVERSE}_skipped.csv",
                index=False, encoding="utf-8-sig")
        # 退出原因分布
        reason_dist = tdf["备注"].value_counts().to_dict()
        print("  退出原因: " + " | ".join(f"{k} {v}笔" for k, v in reason_dist.items()))

    # ---- 每日净值导出 + QMT 风格报表（主）+ quantstats tearsheet（辅）----
    eq = pd.DataFrame(strat.equity_curve, columns=["dt", "equity", "cash"])
    eq["dt"] = pd.to_datetime(eq["dt"])
    eq = eq.set_index("dt")
    eq["nav"] = eq["equity"] / CAPITAL
    nav_csv = out_dir / f"bt_demo_{UNIVERSE}_nav.csv"
    eq.to_csv(nav_csv, encoding="utf-8-sig")
    print(f"  每日净值: {len(eq)} 天 → {nav_csv}")
    trades_csv = out_dir / f"bt_demo_{UNIVERSE}_trades.csv"
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "qmt_style_report", BASE / "scripts" / "qmt_style_report.py")
        qsr = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(qsr)
        qmt_rep = out_dir / f"bt_demo_{UNIVERSE}_report.html"
        qsr.write_report(
            nav_csv=nav_csv, trades_csv=trades_csv,
            index_csv=DATA / f"{UNIVERSE}_jq" / f"{UNIVERSE}_jq_index_daily.csv",
            stock_csv=DATA / f"{UNIVERSE}_jq" / f"{UNIVERSE}_jq_stock_daily.csv",
            out_html=qmt_rep,
            title=f"沪深300 top{TOP} 止盈{int(TAKE_PCT*100)}% 持有{MAX_HOLD}日 VOTE2",
            capital=CAPITAL,
        )
        print(f"  QMT风格报表 → {qmt_rep}")
    except Exception as e:
        print(f"  QMT风格报表失败: {e}")
    try:
        import quantstats as qs
        rets = eq["equity"].pct_change().dropna()
        idx_df = pd.read_csv(DATA / f"{UNIVERSE}_jq" / f"{UNIVERSE}_jq_index_daily.csv",
                             encoding="utf-8-sig", usecols=["trade_date", "close"])
        idx_df["trade_date"] = pd.to_datetime(idx_df["trade_date"])
        bench = idx_df.set_index("trade_date")["close"].pct_change().reindex(rets.index)
        qs_rep = out_dir / f"bt_demo_{UNIVERSE}_quantstats.html"
        qs.reports.html(rets, benchmark=bench, output=str(qs_rep),
                        title=f"bt_demo {UNIVERSE} top{TOP} take{int(TAKE_PCT*100)}% "
                              f"hold{MAX_HOLD} VOTE2 (基准=沪深300)")
        print(f"  quantstats 报表 → {qs_rep}")
    except ImportError:
        print("  (未安装 quantstats，跳过辅报表：pip install quantstats)")


if __name__ == "__main__":
    main()
