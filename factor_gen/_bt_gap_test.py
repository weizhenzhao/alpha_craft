"""验证 backtrader 限价卖单在跳空高开时按什么价成交。"""
import datetime
import pandas as pd
import backtrader as bt

# 构造一只股票：第0天收10，第1天跳空高开到10.6（过10.5的止盈线）
df = pd.DataFrame({
    "open":  [10.0, 10.6, 11.0],
    "high":  [10.2, 10.8, 11.2],
    "low":   [9.8,  10.5, 10.8],
    "close": [10.0, 10.7, 11.0],
}, index=pd.date_range("2025-01-02", periods=3))

class TestStrat(bt.Strategy):
    def __init__(self): self.filled = []
    def next(self):
        # 第0天买入100股（市价，次日开盘成交=第1天开盘10.6）
        if len(self) == 1:
            self.buy(data=self.data0, size=100)
        # 第0天同时挂止盈限价卖单在 10.5
        if len(self) == 1:
            self.sell(data=self.data0, size=100, exectype=bt.Order.Limit,
                      price=10.5, valid=datetime.datetime.max)
    def notify_order(self, order):
        if order.status == order.Completed:
            self.filled.append((self.data0.datetime.date(0), order.executed.price, order.exectype))

cerebro = bt.Cerebro(stdstats=False)
cerebro.broker.setcash(100000)
cerebro.broker.set_coo(True)  # cheat-on-open
cerebro.adddata(bt.feeds.PandasData(dataname=df, name="x"))
cerebro.addstrategy(TestStrat)
strat = cerebro.run()[0]
print("成交记录 (日期, 成交价, 单类型):")
for f in strat.filled:
    print("  ", f, "  Limit类型=", bt.Order.Limit)
print(f"\n期末现金: {cerebro.broker.getcash():.2f}")
print("如果跳空按开盘10.6成交，卖100股应得约1060；按限价10.5成交应得约1050")
