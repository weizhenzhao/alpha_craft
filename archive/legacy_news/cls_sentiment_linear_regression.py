#!/usr/bin/env python3
"""情感特征线性回归入口（2025 训练 / 2026 测试）。"""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
runpy.run_path(
    str(Path(__file__).parent / "cls_news" / "sentiment_linear_regression.py"),
    run_name="__main__",
)
