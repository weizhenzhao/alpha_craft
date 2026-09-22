"""neutralize_batch_by_industry_and_mcap 与单列版 neutralize_by_industry_and_mcap 的等价性测试。

覆盖分支：
- 多行业 + 市值（主路径）
- 多行业 + 无市值
- 单行业/无行业 + 市值（仅 log_mcap 回归）
- 单行业/无行业 + 无市值（纯去均值）
- NaN 行业（哑变量行全 0，与最小行业同桶）
- 因子值 NaN（列按有效行模式分桶）
- 有效样本 < 2（保留原值）
- 全 NaN 列
- 市值全 0（退化为纯行业）
- 每日行业集合变动（行业进出入池）
"""
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, "/Volumes/Elements/alpha_craft")
sys.path.insert(0, "/Volumes/Elements/alpha_craft/factor_gen")
from industry_neutralize import (
    neutralize_by_industry_and_mcap,
    neutralize_batch_by_industry_and_mcap,
)

TOL = 1e-8
# clip 后 |y| 可达 1e10，OLS 残差经 gelsd（SVD）不同舍入路径，机器精度级相对差
# 会放大为 ~1e-5 绝对差；等价标准按"相对残差"判定
REL_TOL = 1e-12
Y_SCALE = 1e10


def run_case(df, cols, label, industry_col="行业类型", mcap_col="总市值(万元)"):
    ref = {}
    for c in cols:
        d = df.copy()
        d["_val"] = d[c].values
        ref[c] = neutralize_by_industry_and_mcap(d, "_val", industry_col, mcap_col, "dt").values
    batch = neutralize_batch_by_industry_and_mcap(df, cols, industry_col, mcap_col, "dt")
    for c in cols:
        a, b = ref[c], batch[c].values
        assert a.shape == b.shape, f"{label}/{c}: shape {a.shape} vs {b.shape}"
        na_a, na_b = np.isnan(a), np.isnan(b)
        assert (na_a == na_b).all(), f"{label}/{c}: NaN 布尔不一致，diff {int((na_a != na_b).sum())} 处"
        both = ~na_a
        if both.any():
            diff = np.abs(a[both] - b[both])
            assert diff.max() < TOL, f"{label}/{c}: max|diff|={diff.max():.2e} 超容差 {TOL}"
    print(f"  PASS {label}")


def run_case_rel(df, cols, label, industry_col="行业类型", mcap_col="总市值(万元)"):
    """含 1e10 极值场景：按相对差异判定（分母为该列 y 的最大量级）。"""
    ref = {}
    for c in cols:
        d = df.copy()
        d["_val"] = d[c].values
        ref[c] = neutralize_by_industry_and_mcap(d, "_val", industry_col, mcap_col, "dt").values
    batch = neutralize_batch_by_industry_and_mcap(df, cols, industry_col, mcap_col, "dt")
    for c in cols:
        a, b = ref[c], batch[c].values
        na_a, na_b = np.isnan(a), np.isnan(b)
        assert (na_a == na_b).all(), f"{label}/{c}: NaN 布尔不一致"
        both = ~na_a
        if both.any():
            scale = max(np.nanmax(np.abs(df[c].values)), 1.0)
            rel = np.abs(a[both] - b[both]).max() / scale
            assert rel < REL_TOL, f"{label}/{c}: 相对差 {rel:.2e} 超 {REL_TOL}"


def main():
    rng = np.random.default_rng(11)
    dates = pd.date_range("2024-01-01", periods=40, freq="B")
    n = len(dates) * 30
    ind_pool = ["电子", "银行", "医药", "食品饮料", "钢铁"]

    base = pd.DataFrame({
        "dt": np.repeat(dates.values, 30),
        "代码": [f"S{i % 30:03d}" for i in range(n)],
        "行业类型": rng.choice(ind_pool, n),
        "总市值(万元)": rng.lognormal(10, 1.2, n),
    })
    cols = [f"alpha_{i}" for i in range(12)]
    for c in cols:
        base[c] = rng.standard_normal(n) * 0.05

    print("[1] 基础等价（多行业+市值，12 列）")
    run_case(base, cols, "基础")

    print("[2] 部分因子值 NaN（分桶路径）")
    df = base.copy()
    for c in ["alpha_0", "alpha_3", "alpha_7"]:
        m = rng.random(n) < 0.15
        df.loc[m, c] = np.nan
    run_case(df, cols, "部分NaN")

    print("[3] 单列全 NaN")
    df = base.copy()
    df["alpha_5"] = np.nan
    run_case(df, cols, "全NaN列")

    print("[4] NaN 行业")
    df = base.copy()
    m = rng.random(n) < 0.1
    df.loc[m, "行业类型"] = np.nan
    df.loc[df.index[5], "行业类型"] = None
    run_case(df, cols, "NaN行业")

    print("[5] 当日单行业 + 市值")
    df = base.copy()
    df["行业类型"] = "电子"
    run_case(df, cols, "单行业+市值")

    print("[6] 当日单行业 + 无市值（纯去均值）")
    df = base.copy()
    df["行业类型"] = "电子"
    df["总市值(万元)"] = 0.0
    run_case(df, cols, "单行业+无市值")

    print("[7] 多行业 + 无市值")
    df = base.copy()
    df["总市值(万元)"] = 0.0
    run_case(df, cols, "多行业+无市值")

    print("[8] mcap_col=None")
    ref = {}
    for c in cols[:3]:
        d = base.copy()
        d["_val"] = d[c].values
        ref[c] = neutralize_by_industry_and_mcap(d, "_val", "行业类型", None, "dt").values
    batch = neutralize_batch_by_industry_and_mcap(base, cols[:3], "行业类型", None, "dt")
    for c in cols[:3]:
        assert np.allclose(ref[c], batch[c].values, atol=TOL, equal_nan=True), c
    print("  PASS mcap=None")

    print("[9] 部分日有效样本 < 2")
    df = base.copy()
    # 第 0、5、20 日只留 1 行有限值
    d0 = dates[0]
    m0 = (df["dt"] == d0)
    df.loc[m0, cols] = np.nan
    df.loc[df.index[m0][0], cols] = 1.0
    run_case(df, cols, "样本<2")

    print("[10] 每日行业集合变动")
    df = base.copy()
    # 前 20 日只有 2 个行业，后 20 日 5 个
    early = df["dt"] < dates[20]
    other = early & ~df["行业类型"].isin(["电子", "银行"])
    df.loc[other, "行业类型"] = rng.choice(["电子", "银行"], int(other.sum()))
    run_case(df, cols, "行业变动")

    print("[11] 含 inf / 1e12 极值（按相对差异判定）")
    df = base.copy()
    df.loc[3, "alpha_2"] = np.inf
    df.loc[7, "alpha_2"] = -np.inf
    df.loc[11, "alpha_9"] = 1e12
    run_case_rel(df, cols, "inf值")

    print("[12] 指数索引（非默认 RangeIndex，对齐 get_indexer 路径）")
    df = base.copy()
    df.index = pd.Index(np.arange(1000, 1000 + n))
    for c in ["alpha_1", "alpha_4"]:
        m = rng.random(n) < 0.1
        df.loc[df.index[m], c] = np.nan
    run_case(df, cols, "非RangeIndex")

    print("\n全部 12 组等价性测试通过 ✓")


if __name__ == "__main__":
    main()
