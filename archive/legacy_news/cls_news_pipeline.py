#!/usr/bin/env python3
"""兼容入口：已迁移至 cls_news/pipeline.py"""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
runpy.run_path(str(Path(__file__).parent / "cls_news" / "pipeline.py"), run_name="__main__")
