#!/usr/bin/env python
"""个股层面 4 指标 IC 分析：融资余额/100-20动量/融资净买入占比/换手率(估) vs 个股未来22天收益。

IC = 每天所有股票的指标值 与 未来22天收益 的截面 Spearman 相关。
IC 均值 > 0.03 且 ICIR > 0.3 视为有效因子。
"""
import pandas as pd
import numpy as np
from scipy.stats import spearmanr
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def main():
    print("加载个股行情数据...", flush=True)
    px = pd.read_csv(ROOT / "data/csi300_jq/csi300_jq_stock_daily.csv",
                     encoding="utf-8-sig",
                     usecols=["代码", "dt", "收盘价(元)", "成交金额(万元)", "总市值(万元)"])
    px["dt"] = pd.to_datetime(px["dt"].astype(str).str[:10])
    px = px.rename(columns={"代码": "code", "收盘价(元)": "close",
                            "成交金额(万元)": "amount_wan", "总市值(万元)": "mktcap_wan"})
    px = px.sort_values(["code", "dt"]).reset_index(drop=True)
    print(f"  行情: {len(px)} 行, {px['code'].nunique()} 只股票")

    print("加载个股融资融券数据...", flush=True)
    mtss = pd.read_csv(ROOT / "data/csi300_jq/csi300_mtss_stock_daily.csv", encoding="utf-8-sig")
    mtss["date"] = pd.to_datetime(mtss["date"].astype(str).str[:10])
    mtss = mtss.rename(columns={"sec_code": "code", "date": "dt"})
    # 统一代码格式: XSHE→SZ, XSHG→SH
    mtss["code"] = mtss["code"].str.replace("XSHE", "SZ").str.replace("XSHG", "SH")
    mtss = mtss.sort_values(["code", "dt"]).reset_index(drop=True)
    print(f"  融资融券: {len(mtss)} 行, {mtss['code'].nunique()} 只股票")

    # 合并
    print("合并行情+融资融券...", flush=True)
    df = px.merge(mtss[["code", "dt", "fin_value", "fin_buy_value", "fin_refund_value"]],
                  on=["code", "dt"], how="left")
    df = df.sort_values(["code", "dt"]).reset_index(drop=True)

    # 计算指标
    print("计算个股指标...", flush=True)
    g = df.groupby("code", group_keys=False)

    # 1. 融资余额（标准化：融资余额/总市值，消除规模效应）
    df["融资余额占比"] = df["fin_value"] / df["mktcap_wan"]

    # 2. 融资净买入占比 = (融资买入额 - 融资偿还额) / 成交金额
    df["融资净买入占比"] = (df["fin_buy_value"] - df["fin_refund_value"]) / df["amount_wan"]

    # 3. 100-20动量 = close.shift(20) / close.shift(100) - 1
    df["动量100_20"] = g["close"].shift(20) / g["close"].shift(100) - 1

    # 4. 换手率(估) = 成交金额 / 总市值
    df["换手率(估)"] = df["amount_wan"] / df["mktcap_wan"]

    # 未来22天收益
    df["fwd22"] = g["close"].shift(-22) / df["close"] - 1

    # IC 计算：每天截面 Spearman
    indicators = {
        "融资余额占比": "融资余额占比",
        "融资净买入占比": "融资净买入占比",
        "100-20动量": "动量100_20",
        "换手率(估)": "换手率(估)",
    }

    print("\n计算每日截面 IC...", flush=True)
    ic_results = {}
    for label, col in indicators.items():
        ics = []
        for dt, grp in df.groupby("dt"):
            sub = grp[[col, "fwd22"]].dropna()
            if len(sub) >= 30:  # 至少30只股票才有意义
                rho, _ = spearmanr(sub[col], sub["fwd22"])
                if not np.isnan(rho):
                    ics.append((dt, rho))
        if ics:
            ic_df = pd.DataFrame(ics, columns=["date", "ic"])
            ic_mean = ic_df["ic"].mean()
            ic_std = ic_df["ic"].std()
            icir = ic_mean / ic_std if ic_std > 0 else 0
            win_rate = (ic_df["ic"] > 0).mean()
            ic_results[label] = {
                "ic_mean": ic_mean, "ic_std": ic_std, "icir": icir,
                "win_rate": win_rate, "n_days": len(ic_df),
            }
            print(f"  {label:>12}: IC均值={ic_mean:>+.4f}, ICIR={icir:>+.3f}, "
                  f"IC胜率={win_rate:.1%}, 天数={len(ic_df)}")

    # 按年看 IC 稳定性
    print("\n=== 各年 IC 均值 ===")
    print(f"{'指标':>12}", end="")
    for y in range(2022, 2027):
        print(f" {y:>8}", end="")
    print()
    for label, col in indicators.items():
        print(f"{label:>12}", end="")
        for y in range(2022, 2027):
            sub = df[(df["dt"].dt.year == y)].dropna(subset=[col, "fwd22"])
            if len(sub) > 0:
                rho, _ = spearmanr(sub[col], sub["fwd22"])
                print(f" {rho:>+8.4f}", end="")
            else:
                print(f" {'N/A':>8}", end="")
        print()

    # 保存结果
    print("\n=== 结论 ===")
    for label, r in ic_results.items():
        eff = "★有效" if abs(r["ic_mean"]) > 0.03 and abs(r["icir"]) > 0.3 else "✗无效"
        print(f"  {label}: IC={r['ic_mean']:+.4f}, ICIR={r['icir']:+.3f}, "
              f"胜率={r['win_rate']:.1%} → {eff}")

    # 保存到 JSON 供报告使用
    import json
    out = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in ic_results.items()}
    out_path = ROOT / "docs/sentiment_timing_study/stock_ic_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n保存 → {out_path}")


if __name__ == "__main__":
    main()
