"""T+1 分钟卖点策略：开盘止损 → 首个新高 → cutoff 整点。"""

from __future__ import annotations

import backtrader as bt


class MinutePeakStrategy(bt.Strategy):
    """
    T 日已在 buy_close 建仓（虚拟入场价）；本 feed 仅 T+1 分钟线。

    规则与 data_daily/link_predict_first_peak_return.py 一致：
    1. 首 bar 开盘相对 buy_close 低开 >= open_stop_pct → 开盘价卖
    2. 截止 before 前，首个 high 严格高于此前 session high → 该 bar high 卖
    3. 否则在 before 整点 bar 的 high 卖
    """

    params = (
        ("buy_close", 0.0),
        ("before_time", "10:30"),
        ("open_stop_pct", 3.0),
        ("cash_alloc", 100_000.0),
    )

    def __init__(self):
        self.bar_idx = 0
        self.prev_max_high: float | None = None
        self.sold = False
        self.sell_price: float | None = None
        self.sell_type: str | None = None
        self.sell_dt = None
        from datetime import datetime

        self._cutoff_time = datetime.strptime(self.p.before_time, "%H:%M").time()

    def start(self):
        if self.p.buy_close <= 0:
            raise ValueError("buy_close must be positive")

    def _sell_at(self, price: float, sell_type: str):
        """记录卖点（T 日收盘买入价为 buy_close，不在本 feed 内下单）。"""
        self.sold = True
        self.sell_price = float(price)
        self.sell_type = sell_type
        self.sell_dt = self.data.datetime.datetime(0)

    def next(self):
        if self.sold:
            return

        bar_time = self.data.datetime.time(0)
        high = float(self.data.high[0])
        open_px = float(self.data.open[0])

        if self.bar_idx == 0:
            if self.p.open_stop_pct > 0:
                if open_px / self.p.buy_close - 1 <= -self.p.open_stop_pct / 100:
                    self._sell_at(open_px, "open_stop")
                    self.bar_idx += 1
                    return
            self.prev_max_high = high
            self.bar_idx += 1
            return

        if bar_time < self._cutoff_time:
            if self.prev_max_high is not None and high > self.prev_max_high:
                self._sell_at(high, "new_high")
                return
            self.prev_max_high = max(self.prev_max_high or high, high)
            self.bar_idx += 1
            return

        if bar_time == self._cutoff_time:
            self._sell_at(high, "cutoff")
            return

    @property
    def return_pct(self) -> float | None:
        if self.sell_price is None or self.p.buy_close <= 0:
            return None
        return self.sell_price / self.p.buy_close - 1.0
