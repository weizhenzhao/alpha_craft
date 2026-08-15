#!/usr/bin/env python3
"""财联社新闻三合一流水线：个股 + 行业政策 + 宏观海外。"""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
if "--flow" not in sys.argv:
    sys.argv[1:1] = ["--flow", "all"]
runpy.run_path(str(Path(__file__).parent / "cls_news" / "pipeline.py"), run_name="__main__")
