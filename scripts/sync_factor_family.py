"""把 build_factor_category_map.py 的新分类同步到各缓存目录与 viz。

1. 各 factor_cache_<index>/alpha_expressions.json 的 primary_family 按 ALPHA_CATEGORY/AUX_CATEGORY 重写
2. factor_cache/factor_category_map.csv 复制到各 factor_cache_<index>/
3. 重新生成 viz/data/factors.json（只重写元数据，不动 ic_cache）
"""
import csv
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from factor_gen.build_factor_category_map import ALPHA_CATEGORY, AUX_CATEGORY  # noqa: E402

UNIVERSES = ["csi300", "csi500", "csi1000"]
VIZ_DATA = os.path.join(ROOT, "viz", "data")


def patch_alpha_expressions(index: str) -> int:
    path = os.path.join(ROOT, f"factor_cache_{index}", "alpha_expressions.json")
    if not os.path.exists(path):
        print(f"[{index}] 跳过：无 {path}")
        return 0
    with open(path, encoding="utf-8") as f:
        exprs = json.load(f)
    changed = 0
    for e in exprs:
        name = e["expression"]
        cat = ALPHA_CATEGORY.get(name) or AUX_CATEGORY.get(name)
        if cat and e.get("primary_family") != cat:
            e["primary_family"] = cat
            e["family"] = [cat]
            changed += 1
    with open(path, "w", encoding="utf-8") as f:
        json.dump(exprs, f, ensure_ascii=False, indent=2)
    print(f"[{index}] alpha_expressions.json: {changed}/{len(exprs)} 条 primary_family 已更新")
    return changed


def copy_category_map(index: str) -> None:
    src = os.path.join(ROOT, "factor_cache", "factor_category_map.csv")
    dst = os.path.join(ROOT, f"factor_cache_{index}", "factor_category_map.csv")
    shutil.copyfile(src, dst)
    print(f"[{index}] factor_category_map.csv 已复制")


def rebuild_factors_json() -> None:
    sys.path.insert(0, os.path.join(ROOT, "viz"))
    import build_data  # noqa: E402

    os.makedirs(VIZ_DATA, exist_ok=True)
    build_data.build_factors_meta(["csi300"])
    print("viz/data/factors.json 已重建")


def main() -> None:
    total = 0
    for index in UNIVERSES:
        total += patch_alpha_expressions(index)
        copy_category_map(index)
    rebuild_factors_json()
    print(f"\n完成：共更新 {total} 条 primary_family")


if __name__ == "__main__":
    main()
