#!/usr/bin/env python3
"""
批量表达式评估器 - 支持并行计算多个因子的 IC
使用多进程池加速 PPO 训练

支持长生命周期进程池：panel/returns 在 worker 启动时通过 initializer 注入，
evaluate_batch 仅 pickle 表达式，避免每批重复序列化大表。
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Optional
from multiprocessing import Pool, cpu_count
import warnings
warnings.filterwarnings('ignore')

from .expression import FactorExpression, ExpressionEvaluator
from .expression_semantics import validate_alpha_semantics

# —— 子进程全局（由 initializer 设置，每个 worker 各一份）——
_W_PANEL: Optional[pd.DataFrame] = None
_W_RETURNS: Optional[pd.DataFrame] = None
_W_MIN_STOCKS: int = 50


def _init_eval_worker(
    panel_data: pd.DataFrame,
    returns_data: pd.DataFrame,
    min_stocks_per_day: int,
) -> None:
    """Pool initializer：每个子进程启动时调用一次，缓存只读面板。"""
    global _W_PANEL, _W_RETURNS, _W_MIN_STOCKS
    _W_PANEL = panel_data
    _W_RETURNS = returns_data
    _W_MIN_STOCKS = int(min_stocks_per_day)


def _eval_expression_impl(
    expr: FactorExpression,
    panel_data: pd.DataFrame,
    returns_data: pd.DataFrame,
    min_stocks_per_day: int,
) -> Dict:
    """单表达式评估核心逻辑（可在主进程串行调用，也可在子进程用全局表调用）。"""
    try:
        sem_ok, sem_reason = validate_alpha_semantics(expr.root)
        if not sem_ok:
            return {
                'ic': 0.0,
                'icir': 0.0,
                'formula': expr.to_formula(),
                'nan_ratio': 1.0,
                'nan_count': 0,
                'total_count': 0,
                'factor_max_abs': 0.0,
                'semantic_ok': False,
                'semantic_error': sem_reason,
                'error': None,
            }

        evaluator = ExpressionEvaluator(panel_data)
        evaluator.cache = {}

        factor_values = evaluator.evaluate_expression(expr)

        ic_mean, icir = _calculate_ic_single(
            factor_values, returns_data, min_stocks_per_day
        )

        total_count = factor_values.size
        nan_count = factor_values.isna().sum().sum()
        nan_ratio = nan_count / total_count if total_count > 0 else 1.0

        factor_flat = factor_values.stack().dropna()
        factor_max_abs = float(np.abs(factor_flat).max()) if len(factor_flat) > 0 else 0.0

        return {
            'ic': ic_mean,
            'icir': icir,
            'formula': expr.to_formula(),
            'nan_ratio': nan_ratio,
            'nan_count': int(nan_count),
            'total_count': total_count,
            'factor_max_abs': factor_max_abs,
            'semantic_ok': True,
            'semantic_error': None,
            'error': None
        }
    except Exception as e:
        import traceback
        return {
            'ic': 0.0,
            'icir': 0.0,
            'formula': expr.to_formula() if expr else "",
            'nan_ratio': 1.0,
            'nan_count': 0,
            'total_count': 0,
            'factor_max_abs': 1e10,
            'semantic_ok': False,
            'semantic_error': None,
            'error': f"{str(e)}\n{traceback.format_exc()[:200]}"
        }


def _eval_worker_task(expr: FactorExpression) -> Dict:
    """子进程入口：仅接收表达式，面板来自 initializer。"""
    return _eval_expression_impl(expr, _W_PANEL, _W_RETURNS, _W_MIN_STOCKS)


def _eval_single_expression(args: Tuple) -> Dict:
    """
    兼容旧接口：(expr, panel, returns, min_stocks) 元组。
    """
    expr, panel_data, returns_data, min_stocks_per_day = args
    return _eval_expression_impl(expr, panel_data, returns_data, min_stocks_per_day)


def _calculate_ic_single(factor_values: pd.DataFrame, returns_df: pd.DataFrame,
                         min_observations: int = 5) -> Tuple[float, float]:
    """
    计算单个因子的 IC（简化版，用于并行）
    """
    factor_flat = factor_values.stack()
    returns_flat = returns_df.stack()

    common_idx = factor_flat.index.intersection(returns_flat.index)
    if len(common_idx) < 100:
        return 0.0, 0.0

    factor_aligned = factor_flat.loc[common_idx]
    returns_aligned = returns_flat.loc[common_idx]

    dates = factor_aligned.index.get_level_values(0)
    unique_dates = np.unique(dates)

    ic_list = []
    for dt in unique_dates:
        mask = dates == dt
        f_day = factor_aligned[mask]
        r_day = returns_aligned[mask]

        if len(f_day) < min_observations:
            continue

        try:
            f_rank = f_day.rank()
            r_rank = r_day.rank()
            ic = f_rank.corr(r_rank, method='spearman')
            if not np.isnan(ic):
                ic_list.append(ic)
        except Exception:
            continue

    if len(ic_list) < 10:
        return 0.0, 0.0

    ic_mean = np.mean(ic_list)
    ic_std = np.std(ic_list)
    icir = ic_mean / (ic_std + 1e-6)

    return ic_mean, icir


class BatchEvaluator:
    """
    批量评估器 - 并行评估多个表达式

    reuse_pool=True（默认）时进程池长驻，panel/returns 经 initializer 注入各 worker，
    每批只传输表达式对象。

    使用方法:
        evaluator = BatchEvaluator(panel_data, returns_data, n_workers=15)
        results = evaluator.evaluate_batch(expressions)
        evaluator.close()  # 训练结束或换数据时释放子进程
    """

    def __init__(self, panel_data: pd.DataFrame, returns_data: pd.DataFrame,
                 n_workers: int = None, min_stocks_per_day: int = 50,
                 reuse_pool: bool = True):
        """
        Args:
            panel_data: 面板数据
            returns_data: 未来收益率数据
            n_workers: 并行进程数（默认 CPU 核心数，上限 16）
            min_stocks_per_day: 每天最少股票数
            reuse_pool: True 时复用进程池；False 时每批 evaluate_batch 临时建池（适合一次性脚本）
        """
        self.panel_data = panel_data
        self.returns_data = returns_data
        self.n_workers = n_workers or min(cpu_count(), 16)
        self.min_stocks_per_day = min_stocks_per_day
        self.reuse_pool = bool(reuse_pool)
        self._pool: Optional[Pool] = None

    def evaluate_batch(self, expressions: List[FactorExpression]) -> List[Dict]:
        """
        批量评估多个表达式
        """
        if not expressions:
            return []

        if self.n_workers <= 1:
            return [
                _eval_expression_impl(
                    e, self.panel_data, self.returns_data, self.min_stocks_per_day
                )
                for e in expressions
            ]

        if not self.reuse_pool:
            with Pool(
                processes=self.n_workers,
                initializer=_init_eval_worker,
                initargs=(
                    self.panel_data,
                    self.returns_data,
                    self.min_stocks_per_day,
                ),
            ) as pool:
                return pool.map(_eval_worker_task, expressions)

        if self._pool is None:
            self._pool = Pool(
                processes=self.n_workers,
                initializer=_init_eval_worker,
                initargs=(
                    self.panel_data,
                    self.returns_data,
                    self.min_stocks_per_day,
                ),
            )
        return self._pool.map(_eval_worker_task, expressions)

    def evaluate_single(self, expression: FactorExpression) -> Dict:
        """
        评估单个表达式（串行，用于快速测试）
        """
        return _eval_expression_impl(
            expression,
            self.panel_data,
            self.returns_data,
            self.min_stocks_per_day,
        )

    def close(self) -> None:
        """关闭长驻进程池（换 panel / 训练结束时应调用）。"""
        if self._pool is not None:
            self._pool.close()
            self._pool.join()
            self._pool = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def evaluate_expressions_parallel(expressions: List[FactorExpression],
                                   panel_data: pd.DataFrame,
                                   returns_data: pd.DataFrame,
                                   n_workers: int = None) -> List[Dict]:
    """
    便捷函数：并行评估多个表达式（每调用一次使用临时进程池，避免泄漏）
    """
    evaluator = BatchEvaluator(
        panel_data, returns_data, n_workers, reuse_pool=False,
    )
    return evaluator.evaluate_batch(expressions)
