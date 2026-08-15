#!/usr/bin/env python3
"""FIFO 因子表达式池：用于交叉等；不再参与 reward / coef 计算。"""

from __future__ import annotations

from typing import List

import numpy as np

from .expression import FactorExpression


class AlphaFactorPool:
    """FIFO 因子池；episode 结束后可按 IC 门槛入池。"""

    def __init__(self, max_size: int = 50):
        self.max_size = max(max_size, 1)
        self._items: List[FactorExpression] = []

    def __len__(self) -> int:
        return len(self._items)

    def expressions(self) -> List[FactorExpression]:
        out: List[FactorExpression] = []
        for e in self._items:
            c = FactorExpression()
            c.from_prefix(e.to_prefix())
            out.append(c)
        return out

    def add(self, expr: FactorExpression) -> None:
        if expr is None or expr.root is None:
            return
        c = FactorExpression()
        c.from_prefix(expr.to_prefix())
        self._items.append(c)
        while len(self._items) > self.max_size:
            self._items.pop(0)

    def add_if_good(
        self,
        expr: FactorExpression,
        ic: float,
        threshold: float = 0.02,
    ) -> bool:
        try:
            v = float(ic)
        except (TypeError, ValueError):
            return False
        if not np.isfinite(v) or v <= threshold:
            return False
        self.add(expr)
        return True
