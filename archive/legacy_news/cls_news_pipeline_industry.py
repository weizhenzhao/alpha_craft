#!/usr/bin/env python3
"""行业政策新闻分析流水线（scope=行业政策）。"""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
if "--flow" not in sys.argv:
    sys.argv[1:1] = ["--flow", "industry"]
runpy.run_path(str(Path(__file__).parent / "cls_news" / "pipeline.py"), run_name="__main__")
