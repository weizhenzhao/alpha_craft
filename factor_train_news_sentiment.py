#!/usr/bin/env python3
"""因子训练 + 新闻情感三特征（2020~2024 训练 / 2025~2026 测试）。"""
import os
import runpy
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, 'factor_gen'))
runpy.run_path(os.path.join(_ROOT, 'factor_gen', 'factor_train_news_sentiment.py'), run_name='__main__')
