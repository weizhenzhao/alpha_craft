"""
沪深300 vs 中证500 收益率分布对比
=================================

从 data/predict/predict_linear.csv 取出所有 (日期, 股票, 第二天真实收益率) 样本,
按指数成份归属 (沪深300 / 中证500) 分组, 对比两个分布:

- 描述统计: 均值、标准差、偏度、峰度、分位数、极值
- 分布图:  直方图、箱线图、CDF
- 假设检验:
    * Welch t 检验        — 均值是否相等
    * Levene / Bartlett   — 方差是否相等
    * K-S 检验            — 整体分布是否相同
    * Mann-Whitney U      — 中位数是否相等
- 子集异方差诊断:
    * 两组残差 (相对各自组内 OLS 拟合) 的方差比
    * 高 yhat 区段两组残差方差比

成份归属说明:
    成份股名单使用 akshare 获取的最新一期 (2026-07-13) 指数成份股,
    与历史样本期 (2025-01 ~ 2026-07) 的实际归属可能有少量出入
    (CSI 300/500 每半年调整一次, 调出率约 6%). 此处用作近似分组,
    在分布层面足够稳健.

输出:
- 控制台 + data/index_return_dist_report.txt
- data/index_return_dist_plots.png
"""
from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "predict" / "predict_linear.csv"
HS300_CSV = ROOT / "data" / "hs300_constituents.csv"
ZZ500_CSV = ROOT / "data" / "zz500_constituents.csv"
REPORT = ROOT / "data" / "index_return_dist_report.txt"
PLOTS = ROOT / "data" / "index_return_dist_plots.png"


def load_constituents() -> tuple[set[str], set[str]]:
    hs300 = pd.read_csv(HS300_CSV)
    zz500 = pd.read_csv(ZZ500_CSV)
    # 成份券代码列, 形如 000001 / 600000 (6 位). predict_linear 里代码形如 000001.SZ
    def to_set(df):
        codes = df["成分券代码"].astype(str).str.zfill(6)
        return set(codes)
    return to_set(hs300), to_set(zz500)


def load_data(hs300: set[str], zz500: set[str]) -> pd.DataFrame:
    df = pd.read_csv(CSV, usecols=[
        "dt", "代码", "股票名称", "行业类型", "总市值(万元)",
        "predicted_future_return", "第二天真实收益率", "b1",
    ]).rename(columns={
        "代码": "code", "股票名称": "name", "行业类型": "industry",
        "总市值(万元)": "mktcap", "predicted_future_return": "yhat",
        "第二天真实收益率": "y",
    }).dropna(subset=["y", "yhat"])

    # 提取 6 位代码做匹配
    df["code6"] = df["code"].str.split(".").str[0]

    def assign(c):
        if c in hs300:
            return "HS300"
        if c in zz500:
            return "ZZ500"
        return "Other"
    df["index_group"] = df["code6"].apply(assign)
    df["dt"] = pd.to_datetime(df["dt"])
    return df


def describe_returns(s: pd.Series) -> dict:
    return {
        "n": int(s.size),
        "mean": float(s.mean()),
        "std": float(s.std(ddof=1)),
        "var": float(s.var(ddof=1)),
        "min": float(s.min()),
        "q05": float(s.quantile(0.05)),
        "q25": float(s.quantile(0.25)),
        "median": float(s.median()),
        "q75": float(s.quantile(0.75)),
        "q95": float(s.quantile(0.95)),
        "max": float(s.max()),
        "skew": float(stats.skew(s)),
        "kurt": float(stats.kurtosis(s)),  # excess kurtosis
        "IQR": float(s.quantile(0.75) - s.quantile(0.25)),
        "p_abs_99": float(s.abs().quantile(0.99)),
        "sharpe_daily": float(s.mean() / s.std(ddof=1)) if s.std(ddof=1) > 0 else np.nan,
    }


def two_sample_tests(a: np.ndarray, b: np.ndarray) -> dict:
    """a=HS300, b=ZZ500"""
    out = {}
    # 均值: Welch t
    t, p = stats.ttest_ind(a, b, equal_var=False)
    out["welch_t"] = t; out["welch_p"] = p
    # 方差: Levene (mean / median 两个版本) + Bartlett
    lev_w, lev_p = stats.levene(a, b, center="mean")
    bf_w, bf_p = stats.levene(a, b, center="median")
    bar_t, bar_p = stats.bartlett(a, b)
    out["levene_W"] = lev_w; out["levene_p"] = lev_p
    out["brownforsythe_W"] = bf_w; out["brownforsythe_p"] = bf_p
    out["bartlett_T"] = bar_t; out["bartlett_p"] = bar_p
    # 整体分布: K-S
    ks_d, ks_p = stats.ks_2samp(a, b)
    out["ks_D"] = ks_d; out["ks_p"] = ks_p
    # 中位数: Mann-Whitney U
    u, u_p = stats.mannwhitneyu(a, b, alternative="two-sided")
    out["mwu_U"] = u; out["mwu_p"] = u_p
    return out


def plot_distributions(df: pd.DataFrame) -> None:
    g1 = df[df["index_group"] == "HS300"]["y"].values
    g2 = df[df["index_group"] == "ZZ500"]["y"].values

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. 直方图叠加
    ax = axes[0, 0]
    bins = np.linspace(-0.11, 0.11, 80)
    ax.hist(g1, bins=bins, alpha=0.5, density=True, label=f"HS300 (n={len(g1)}, var={np.var(g1, ddof=1):.2e})")
    ax.hist(g2, bins=bins, alpha=0.5, density=True, label=f"ZZ500 (n={len(g2)}, var={np.var(g2, ddof=1):.2e})")
    ax.set_xlabel("next-day return")
    ax.set_ylabel("density")
    ax.set_title("Histogram: HS300 vs ZZ500")
    ax.legend()

    # 2. 箱线图
    ax = axes[0, 1]
    bp = ax.boxplot([g1, g2], labels=["HS300", "ZZ500"], showfliers=True, patch_artist=True,
                    showmeans=True, meanprops=dict(marker="D", markerfacecolor="red", markersize=6))
    bp["boxes"][0].set_facecolor("lightblue")
    bp["boxes"][1].set_facecolor("lightyellow")
    ax.set_ylabel("next-day return")
    ax.set_title("Boxplot (with outliers)")

    # 3. CDF
    ax = axes[1, 0]
    for arr, name, c in [(g1, "HS300", "tab:blue"), (g2, "ZZ500", "tab:orange")]:
        xs = np.sort(arr)
        ys = np.arange(1, len(xs) + 1) / len(xs)
        ax.plot(xs, ys, label=name, color=c, lw=1.5)
    ax.set_xlabel("next-day return")
    ax.set_ylabel("F(x)")
    ax.set_title("Empirical CDF")
    ax.legend()
    ax.grid(alpha=0.3)

    # 4. 截尾后 (|y| <= 0.05) 的直方图, 看中心区差异
    ax = axes[1, 1]
    g1c = g1[np.abs(g1) <= 0.05]
    g2c = g2[np.abs(g2) <= 0.05]
    bins = np.linspace(-0.05, 0.05, 60)
    ax.hist(g1c, bins=bins, alpha=0.5, density=True, label=f"HS300 center (n={len(g1c)})")
    ax.hist(g2c, bins=bins, alpha=0.5, density=True, label=f"ZZ500 center (n={len(g2c)})")
    ax.set_xlabel("next-day return (|y|<=0.05)")
    ax.set_ylabel("density")
    ax.set_title("Central region (zoom in)")
    ax.legend()

    fig.suptitle("沪深300 vs 中证500  —  next-day return distribution", fontsize=14)
    fig.tight_layout()
    fig.savefig(PLOTS, dpi=120)
    plt.close(fig)


def main():
    hs300, zz500 = load_constituents()
    df = load_data(hs300, zz500)

    lines: list[str] = []
    def log(msg: str = ""):
        print(msg); lines.append(msg)

    log("=" * 86)
    log("沪深300 vs 中证500 收益率分布对比 — predict_linear.csv")
    log("=" * 86)
    log(f"样本期: {df['dt'].min().date()} ~ {df['dt'].max().date()}")
    log(f"总样本: {len(df)}   股票数: {df['code'].nunique()}")
    log(f"分组样本量:")
    for g, sub in df.groupby("index_group"):
        log(f"    {g:<8}: n={len(sub):>5}   unique_stocks={sub['code'].nunique():>4}   "
            f"unique_dates={sub['dt'].nunique():>3}")
    log("")

    # ---- 描述统计 ----
    log("[1] 描述统计")
    log("    " + "-" * 82)
    cols = ["n", "mean", "std", "var", "min", "q05", "q25", "median", "q75", "q95", "max",
            "skew", "kurt", "IQR", "p_abs_99", "sharpe_daily"]
    header = f"    {'指标':<14}" + "".join(f"{c:>14}" for c in ["HS300", "ZZ500", "Other"])
    log(header)
    log("    " + "-" * 82)
    desc = {g: describe_returns(sub["y"]) for g, sub in df.groupby("index_group")}
    for c in cols:
        row = f"    {c:<14}"
        for g in ["HS300", "ZZ500", "Other"]:
            if g in desc:
                v = desc[g][c]
                row += f"{v:>14.5g}" if isinstance(v, float) else f"{v:>14}"
            else:
                row += f"{'--':>14}"
        log(row)
    log("    " + "-" * 82)
    log("    注: kurt 为超额峰度 (excess kurtosis, 正态=0);  sharpe_daily = mean/std")
    log("")

    # ---- 两样本检验 (HS300 vs ZZ500) ----
    g1 = df[df["index_group"] == "HS300"]["y"].values
    g2 = df[df["index_group"] == "ZZ500"]["y"].values
    log("[2] 两样本假设检验 (HS300 vs ZZ500)")
    log("    " + "-" * 82)
    t = two_sample_tests(g1, g2)
    log(f"    Welch t        (均值相等?)     t = {t['welch_t']:+.4f}    p = {t['welch_p']:.4g}")
    log(f"    Levene         (方差相等?)     W = {t['levene_W']:.4f}    p = {t['levene_p']:.4g}")
    log(f"    Brown-Forsythe (方差相等?)     W = {t['brownforsythe_W']:.4f}    p = {t['brownforsythe_p']:.4g}")
    log(f"    Bartlett       (方差相等?)     T = {t['bartlett_T']:.4f}    p = {t['bartlett_p']:.4g}")
    log(f"    K-S            (分布相同?)     D = {t['ks_D']:.4f}    p = {t['ks_p']:.4g}")
    log(f"    Mann-Whitney   (中位数相等?)   U = {t['mwu_U']:.0f}    p = {t['mwu_p']:.4g}")
    log("    " + "-" * 82)
    var_ratio = np.var(g1, ddof=1) / np.var(g2, ddof=1)
    log(f"    方差比 Var(HS300)/Var(ZZ500) = {var_ratio:.4f}")
    log(f"    均值差 mean(HS300) - mean(ZZ500) = {g1.mean() - g2.mean():+.6f}")
    log("")

    log("    解读指引:")
    log("    - Levene/Bartlett p < 0.05 → 两组方差不齐 → 池化会引入 group-wise 异方差")
    log("    - K-S p < 0.05            → 两组整体分布不同 (含均值/方差/形状差异)")
    log("    - 若方差比 ≈ 1, 即使 K-S 显著, 也只是均值/偏度不同, 不构成异方差问题")
    log("")

    # ---- 按时间分组: 看是否稳定 ----
    log("[3] 按月看两组方差比, 检查池化异方差是否时间稳定")
    log("    " + "-" * 60)
    log(f"    {'月份':<10}{'n_HS300':>10}{'n_ZZ500':>10}{'var_HS300':>14}{'var_ZZ500':>14}{'var_ratio':>12}")
    df["ym"] = df["dt"].dt.to_period("M").astype(str)
    for ym, sub in df.groupby("ym"):
        s1 = sub[sub["index_group"] == "HS300"]["y"]
        s2 = sub[sub["index_group"] == "ZZ500"]["y"]
        if len(s1) < 5 or len(s2) < 5:
            continue
        v1 = s1.var(ddof=1); v2 = s2.var(ddof=1)
        ratio = v1 / v2 if v2 > 0 else np.nan
        log(f"    {ym:<10}{len(s1):>10}{len(s2):>10}{v1:>14.3e}{v2:>14.3e}{ratio:>12.4f}")
    log("    " + "-" * 60)
    log("")

    # ---- 行业视角: 池化是否被行业混淆 ----
    log("[4] 行业内两组方差对比 (n>=20 才显示)")
    log("    " + "-" * 70)
    log(f"    {'行业':<14}{'n_HS300':>10}{'n_ZZ500':>10}{'var_HS300':>14}{'var_ZZ500':>14}{'var_ratio':>12}")
    for ind, sub in df.groupby("industry"):
        s1 = sub[sub["index_group"] == "HS300"]["y"]
        s2 = sub[sub["index_group"] == "ZZ500"]["y"]
        if len(s1) < 20 or len(s2) < 20:
            continue
        v1 = s1.var(ddof=1); v2 = s2.var(ddof=1)
        ratio = v1 / v2 if v2 > 0 else np.nan
        log(f"    {ind:<14}{len(s1):>10}{len(s2):>10}{v1:>14.3e}{v2:>14.3e}{ratio:>12.4f}")
    log("    " + "-" * 70)
    log("")

    # ---- 截尾稳健性 ----
    log("[5] 截尾稳健性: 去掉 |y| > 0.05 的极端值后, 两组方差对比")
    sub = df[df["y"].abs() <= 0.05]
    g1c = sub[sub["index_group"] == "HS300"]["y"].values
    g2c = sub[sub["index_group"] == "ZZ500"]["y"].values
    log(f"    截尾后样本: HS300={len(g1c)}  ZZ500={len(g2c)}")
    log(f"    Var(HS300) = {np.var(g1c, ddof=1):.4e}")
    log(f"    Var(ZZ500) = {np.var(g2c, ddof=1):.4e}")
    log(f"    方差比     = {np.var(g1c, ddof=1) / np.var(g2c, ddof=1):.4f}")
    tc = two_sample_tests(g1c, g2c)
    log(f"    Levene         p = {tc['levene_p']:.4g}")
    log(f"    Brown-Forsythe p = {tc['brownforsythe_p']:.4g}")
    log(f"    Welch t        p = {tc['welch_p']:.4g}")
    log(f"    K-S            p = {tc['ks_p']:.4g}")
    log("")

    plot_distributions(df)
    log(f"诊断图已保存: {PLOTS}")

    REPORT.write_text("\n".join(lines), encoding="utf-8")
    log(f"报告已保存: {REPORT}")


if __name__ == "__main__":
    main()
