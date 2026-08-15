"""单笔交易：滑点 + 佣金/过户费/印花税。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TradeCostConfig:
    commission: float = 0.0003       # 佣金（买卖双向）
    transfer_fee: float = 0.00001    # 过户费（买卖双向）
    stamp_tax: float = 0.0005        # 印花税（仅卖出）
    slippage_bps: float = 5.0        # 滑点 bps：买加价、卖减价
    lot_size: int = 100              # A 股最小交易单位

    @property
    def buy_fee_rate(self) -> float:
        return self.commission + self.transfer_fee

    @property
    def sell_fee_rate(self) -> float:
        return self.commission + self.transfer_fee + self.stamp_tax


def execution_prices(
    buy_close: float,
    sell_price: float,
    cfg: TradeCostConfig,
) -> tuple[float, float]:
    slip = cfg.slippage_bps / 10_000.0
    buy_exec = buy_close * (1.0 + slip)
    sell_exec = sell_price * (1.0 - slip)
    return buy_exec, sell_exec


def net_trade_return(
    buy_close: float,
    sell_price: float,
    cash_alloc: float,
    cfg: TradeCostConfig,
) -> dict | None:
    """
    按等权分配资金计算单笔净收益率（含滑点与费用）。

    买入：shares × buy_exec + 买入费用
    卖出：shares × sell_exec - 卖出费用
    净收益 = 净利润 / 买入总成本
    """
    if buy_close <= 0 or sell_price <= 0 or cash_alloc <= 0:
        return None

    buy_exec, sell_exec = execution_prices(buy_close, sell_price, cfg)
    shares = int(cash_alloc / buy_exec / cfg.lot_size) * cfg.lot_size
    if shares <= 0:
        return None

    buy_notional = shares * buy_exec
    sell_notional = shares * sell_exec
    buy_fees = buy_notional * cfg.buy_fee_rate
    sell_fees = sell_notional * cfg.sell_fee_rate
    buy_cost = buy_notional + buy_fees
    sell_proceeds = sell_notional - sell_fees
    gross_return = sell_price / buy_close - 1.0
    net_return = sell_proceeds / buy_cost - 1.0

    return {
        "shares": shares,
        "buy_exec": buy_exec,
        "sell_exec": sell_exec,
        "sell_price_raw": sell_price,
        "buy_fees": buy_fees,
        "sell_fees": sell_fees,
        "total_fees": buy_fees + sell_fees,
        "bt_return_gross": gross_return,
        "bt_return_net": net_return,
    }
