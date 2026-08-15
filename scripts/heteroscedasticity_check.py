"""
异方差诊断脚本
================

针对 data/predict/predict_linear.csv 的横截面/面板回归残差做下列检验：

1. OLS 基准回归:  第二天真实收益率 ~ predicted_future_return
2. 残差 vs 拟合值散点 + 残差分桶方差图（直观判断）
3. Breusch-Pagan 检验 (辅助变量: 市值、b1、行业虚拟变量)
4. White 检验 (无结构假设)
5. Group-wise 异方差:  以市值为代理把样本切 "大盘(沪深300风格)" vs "中盘(中证500风格)"
   - Levene / Brown-Forsythe / Bartlett 检验两组残差方差是否相等
   - 同时给出两组残差方差比
6. 比对 OLS 标准误 vs HC3 稳健标准误 vs 行业+日期双重聚类稳健标准误
   (说明: 若它们差异显著，进一步印证异方差对推断有实质影响)

输出:
- 控制台检验结果汇总
- data/heteroscedasticity_report.txt  (文本报告)
- data/heteroscedasticity_plots.png   (诊断图)
"""
from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan, het_white
from statsmodels.stats.anova import anova_lm

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "predict" / "predict_linear.csv"
REPORT = ROOT / "data" / "heteroscedasticity_report.txt"
PLOTS = ROOT / "data" / "heteroscedasticity_plots.png"


def load_data() -> pd.DataFrame:
    cols = [
        "dt", "代码", "股票名称", "行业类型", "总市值(万元)",
        "predicted_future_return", "第二天真实收益率", "b1",
        "指数残差b1", "指数涨跌幅",
    ]
    df = pd.read_csv(CSV, usecols=cols)
    df = df.rename(columns={
        "代码": "code",
        "股票名称": "name",
        "行业类型": "industry",
        "总市值(万元)": "mktcap",
        "predicted_future_return": "yhat",
        "第二天真实收益率": "y",
        "指数残差b1": "idx_resid",
        "指数涨跌幅": "idx_ret",
    })
    df = df.dropna(subset=["y", "yhat", "mktcap", "b1"])
    df["log_mktcap"] = np.log(df["mktcap"])
    df["dt"] = pd.to_datetime(df["dt"])
    return df


def fit_ols(df: pd.DataFrame):
    X = sm.add_constant(df["yhat"])
    model = sm.OLS(df["y"], X).fit()
    return model, X


def breusch_pagan(model, df: pd.DataFrame) -> dict:
    """H0: 残差方差齐性 (常数方差)"""
    exog = pd.concat(
        [df[["log_mktcap", "b1"]], pd.get_dummies(df["industry"], drop_first=True).astype(float)],
        axis=1,
    )
    exog = sm.add_constant(exog).astype(float)
    lm, lm_pvalue, f, f_pvalue = het_breuschpagan(model.resid, exog)
    return {"LM": lm, "LM_p": lm_pvalue, "F": f, "F_p": f_pvalue}


def white_test(model, X) -> dict:
    """H0: 残差方差齐性 (不假设方差结构)"""
    lm, lm_pvalue, f, f_pvalue = het_white(model.resid, X)
    return {"LM": lm, "LM_p": lm_pvalue, "F": f, "F_p": f_pvalue}


def split_by_mktcap(df: pd.DataFrame, resid: pd.Series) -> pd.DataFrame:
    """
    用市值做代理区分"大盘风格(沪深300风格)"和"中盘风格(中证500风格)"。
    沪深300是大盘股，中证500是中盘股，市值上系统性差异。
    用市值中位数作为简单切分点；也额外用 30/70 分位做稳健性切分。
    """
    work = df.copy()
    work["resid"] = resid.values
    # 主切分: 市值中位数
    med = work["mktcap"].median()
    work["group_median"] = np.where(work["mktcap"] >= med, "Large(300-style)", "Mid(500-style)")
    # 稳健切分: 30 / 70 分位之间剔除，更纯
    q30, q70 = work["mktcap"].quantile([0.30, 0.70])
    work["group_pure"] = np.where(
        work["mktcap"] >= q70, "Large(300-style)",
        np.where(work["mktcap"] <= q30, "Mid(500-style)", "Mixed"),
    )
    return work


def group_variance_test(work: pd.DataFrame, col: str) -> dict:
    """对两组残差方差做 Levene / Brown-Forsythe / Bartlett"""
    sub = work[work[col] != "Mixed"]
    groups = [g["resid"].values for _, g in sub.groupby(col)]
    names = list(sub[col].unique())
    var_large = float(np.var(sub[sub[col] == names[0]]["resid"], ddof=1))
    var_mid = float(np.var(sub[sub[col] == names[-1]]["resid"], ddof=1))
    lev_w, lev_p = stats.levene(*groups, center="mean")        # Levene (mean)
    bf_w, bf_p = stats.levene(*groups, center="median")        # Brown-Forsythe
    bart_t, bart_p = stats.bartlett(*groups)
    return {
        "groups": names,
        "var_large": var_large,
        "var_mid": var_mid,
        "var_ratio": var_large / var_mid if var_mid > 0 else np.nan,
        "levene_W": lev_w, "levene_p": lev_p,
        "brownforsythe_W": bf_w, "brownforsythe_p": bf_p,
        "bartlett_T": bart_t, "bartlett_p": bart_p,
    }


def compare_se(model, df: pd.DataFrame) -> pd.DataFrame:
    """OLS / HC3 / 行业+日期双重聚类 三种标准误对比"""
    X = model.model.exog
    y = model.model.endog
    name = model.params.index.tolist()

    se_ols = model.bse

    hc3 = sm.OLS(y, X).fit(cov_type="HC3")
    se_hc3 = hc3.bse

    clust = sm.OLS(y, X).fit(
        cov_type="cluster",
        cov_kwds={"groups": df[["industry", "dt"]].astype(str).agg("|".join, axis=1).values},
    )
    se_clust = clust.bse

    out = pd.DataFrame({"OLS": se_ols, "HC3": se_hc3, "Cluster(industry+dt)": se_clust})
    out.index = name
    return out


def make_plots(model, df: pd.DataFrame, work: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    # 1. 残差 vs 拟合值
    ax = axes[0, 0]
    fitted = model.fittedvalues
    ax.scatter(fitted, model.resid, s=8, alpha=0.4)
    ax.axhline(0, color="red", lw=1)
    # 加 LOESS-like 拟合: 用均值带
    bins = pd.qcut(fitted, 20, duplicates="drop")
    grouped = pd.DataFrame({"f": fitted, "r": model.resid}).groupby(bins)
    centers = [interval.mid for interval in grouped.mean().index]
    means = grouped.mean()["r"].values
    stds = grouped.std()["r"].values
    ax.plot(centers, means, "g-o", ms=4, label="bin mean")
    ax.fill_between(centers, means - stds, means + stds, color="green", alpha=0.15, label="±1σ band")
    ax.set_xlabel("Fitted")
    ax.set_ylabel("Residual")
    ax.set_title("Residuals vs Fitted")
    ax.legend()

    # 2. 残差分桶方差 vs 拟合值
    ax = axes[0, 1]
    ax.plot(centers, stds, "b-o", ms=4)
    ax.set_xlabel("Fitted (bin mid)")
    ax.set_ylabel("Residual std")
    ax.set_title("Residual Std across Fitted (异方差迹象?)")

    # 3. 残差 vs log市值 (着色按组)
    ax = axes[1, 0]
    colors = {"Large(300-style)": "tab:blue", "Mid(500-style)": "tab:orange", "Mixed": "gray"}
    for g, sub in work.groupby("group_pure"):
        ax.scatter(sub["log_mktcap"], sub["resid"], s=8, alpha=0.4,
                   c=colors.get(g, "gray"), label=g)
    ax.axhline(0, color="red", lw=1)
    ax.set_xlabel("log(总市值)")
    ax.set_ylabel("Residual")
    ax.set_title("Residuals vs log(Market Cap)  by 300/500-style group")
    ax.legend()

    # 4. 两组残差的密度对比
    ax = axes[1, 1]
    sub = work[work["group_pure"] != "Mixed"]
    for g, s in sub.groupby("group_pure"):
        ax.hist(s["resid"], bins=60, alpha=0.5, density=True, label=f"{g} (var={np.var(s['resid'], ddof=1):.2e})")
    ax.set_xlabel("Residual")
    ax.set_ylabel("Density")
    ax.set_title("Residual distribution: Large vs Mid cap")
    ax.legend()

    fig.suptitle("Heteroscedasticity Diagnostics  (CSI 800 = CSI 300 + CSI 500)", fontsize=13)
    fig.tight_layout()
    fig.savefig(PLOTS, dpi=120)
    plt.close(fig)


def main() -> None:
    df = load_data()
    lines: list[str] = []

    def log(msg: str = "") -> None:
        print(msg)
        lines.append(msg)

    log("=" * 78)
    log("异方差诊断报告 — predict_linear.csv")
    log("=" * 78)
    log(f"样本量: {len(df)}  | 股票数: {df['code'].nunique()}  | 行业数: {df['industry'].nunique()}")
    log(f"日期范围: {df['dt'].min().date()} ~ {df['dt'].max().date()}")
    log("")

    # ---- OLS ----
    model, X = fit_ols(df)
    log("[1] OLS 回归:  y(第二天真实收益率) ~ const + yhat(predicted_future_return)")
    log(model.summary().as_text())
    log("")

    # ---- BP & White ----
    log("[2] Breusch-Pagan 检验  (H0: 同方差)")
    bp = breusch_pagan(model, df)
    log(f"    LM stat = {bp['LM']:.4f}, p = {bp['LM_p']:.4g}")
    log(f"    F  stat = {bp['F']:.4f}, p = {bp['F_p']:.4g}")
    log(f"    -> {'拒绝同方差(存在异方差)' if bp['LM_p'] < 0.05 else '不能拒绝同方差'}  (5%显著水平)")
    log("")

    log("[3] White 检验  (H0: 同方差, 不依赖方差结构假设)")
    wh = white_test(model, X)
    log(f"    LM stat = {wh['LM']:.4f}, p = {wh['LM_p']:.4g}")
    log(f"    F  stat = {wh['F']:.4f}, p = {wh['F_p']:.4g}")
    log(f"    -> {'拒绝同方差(存在异方差)' if wh['LM_p'] < 0.05 else '不能拒绝同方差'}  (5%显著水平)")
    log("")

    # ---- Group-wise: 300 vs 500 style ----
    work = split_by_mktcap(df, model.resid)
    log("[4] Group-wise 异方差:  以市值代理划分'沪深300风格' vs '中证500风格'")
    log("    (a) 主切分: 市值中位数")
    g_med = group_variance_test(work, "group_median")
    log(f"        Large组残差方差 = {g_med['var_large']:.4e}")
    log(f"        Mid组  残差方差 = {g_med['var_mid']:.4e}")
    log(f"        方差比 Large/Mid = {g_med['var_ratio']:.4f}")
    log(f"        Levene          W = {g_med['levene_W']:.4f}, p = {g_med['levene_p']:.4g}")
    log(f"        Brown-Forsythe  W = {g_med['brownforsythe_W']:.4f}, p = {g_med['brownforsythe_p']:.4g}")
    log(f"        Bartlett        T = {g_med['bartlett_T']:.4f}, p = {g_med['bartlett_p']:.4g}")
    log(f"        -> {'两组方差不等(印证池化异方差)' if g_med['levene_p'] < 0.05 else '不能拒绝两组方差相等'}")
    log("")
    log("    (b) 纯化切分: 30/70分位之间剔除")
    g_pure = group_variance_test(work, "group_pure")
    log(f"        Large组残差方差 = {g_pure['var_large']:.4e}")
    log(f"        Mid组  残差方差 = {g_pure['var_mid']:.4e}")
    log(f"        方差比 Large/Mid = {g_pure['var_ratio']:.4f}")
    log(f"        Levene          W = {g_pure['levene_W']:.4f}, p = {g_pure['levene_p']:.4g}")
    log(f"        Brown-Forsythe  W = {g_pure['brownforsythe_W']:.4f}, p = {g_pure['brownforsythe_p']:.4g}")
    log(f"        Bartlett        T = {g_pure['bartlett_T']:.4f}, p = {g_pure['bartlett_p']:.4g}")
    log(f"        -> {'两组方差不等(印证池化异方差)' if g_pure['levene_p'] < 0.05 else '不能拒绝两组方差相等'}")
    log("")

    # ---- SE comparison ----
    log("[5] 标准误对比 (OLS vs HC3 vs 行业+日期双重聚类)")
    se = compare_se(model, df)
    log(se.to_string())
    log("")
    log("    解读: 若 HC3 / Cluster 显著大于 OLS, 说明同方差假设下的 t 检验过度乐观,")
    log("          即异方差对推断有实质影响 —— 必须改用稳健标准误。")
    log("")

    # ---- Plots ----
    make_plots(model, df, work)
    log(f"[6] 诊断图已保存: {PLOTS}")

    REPORT.write_text("\n".join(lines), encoding="utf-8")
    log("")
    log(f"报告已保存: {REPORT}")


if __name__ == "__main__":
    main()
