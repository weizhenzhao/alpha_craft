#!/usr/bin/env python3
"""宏观海外新闻分析流水线（scope=宏观海外）。"""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
if "--flow" not in sys.argv:
    sys.argv[1:1] = ["--flow", "macro"]
runpy.run_path(str(Path(__file__).parent / "cls_news" / "pipeline.py"), run_name="__main__")
