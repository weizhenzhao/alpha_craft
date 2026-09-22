#!/usr/bin/env python3
"""成交量趋势变化因子 IC 分析

对比6种成交量因子：
  1. 原始成交量 (log1p)
  2. 成交量5日变化   = vol - vol.shift(5)
  3. 成交量20日变化  = vol - vol.shift(20)
  4. 成交量趋势      = MA5 - MA20          ← 当前水平差，只能说明位置
  5. 成交量趋势变化5日  = trend - trend.shift(5)   ← 新增：趋势在扩大还是缩小
  6. 成交量趋势变化20日 = trend - trend.shift(20)  ← 新增

IC = 每日截面 Spearman(因子值, 未来22天收益)
"""
import pandas as pd
import numpy as np
from scipy.stats import spearmanr
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    print("加载个股行情数据...", flush=True)
    px = pd.read_csv(
        ROOT / "data/csi300_jq/csi300_jq_stock_daily.csv",
        encoding="utf-8-sig",
        usecols=["代码", "dt", "收盘价(元)", "成交量(万股)", "成交金额(万元)", "总市值(万元)"],
    )
    px["dt"] = pd.to_datetime(px["dt"].astype(str).str[:10])
    px = px.rename(
        columns={
            "代码": "code",
            "收盘价(元)": "close",
            "成交量(万股)": "vol_wan",
            "成交金额(万元)": "amount_wan",
            "总市值(万元)": "mktcap_wan",
        }
    )
    px = px.sort_values(["code", "dt"]).reset_index(drop=True)
    print(f"  行情: {len(px)} 行, {px['code'].nunique()} 只股票, "
          f"日期 {px['dt'].min().date()} ~ {px['dt'].max().date()}")

    # ---- 计算因子 ----
    print("\n计算成交量因子...", flush=True)
    g = df = px  # alias
    gb = px.groupby("code", group_keys=False)

    vol = px["vol_wan"]

    # 1. 原始成交量 (log1p)
    px["raw_vol"] = np.log1p(np.maximum(vol, 0))

    # 2. 成交量5日变化
    px["vol_diff5"] = gb["vol_wan"].transform(lambda s: s - s.shift(5))

    # 3. 成交量20日变化
    px["vol_diff20"] = gb["vol_wan"].transform(lambda s: s - s.shift(20))

    # 4. 成交量趋势 = MA5 - MA20
    ma5 = gb["vol_wan"].transform(lambda s: s.rolling(5, min_periods=1).mean())
    ma20 = gb["vol_wan"].transform(lambda s: s.rolling(20, min_periods=1).mean())
    px["vol_trend"] = ma5 - ma20

    # 5. 成交量趋势变化5日 = trend - trend.shift(5)
    px["vol_trend_diff5"] = gb["vol_trend"].transform(lambda s: s - s.shift(5))

    # 6. 成交量趋势变化20日 = trend - trend.shift(20)
    px["vol_trend_diff20"] = gb["vol_trend"].transform(lambda s: s - s.shift(20))

    # 未来1天 / 2天收益（匹配实际策略：T+1买入，T+2卖出，最长持仓2天）
    px["fwd1"] = gb["close"].shift(-1) / px["close"] - 1
    px["fwd2"] = gb["close"].shift(-2) / px["close"] - 1

    # ---- IC 计算 ----
    factors = [
        ("原始成交量(log1p)", "raw_vol"),
        ("成交量5日变化", "vol_diff5"),
        ("成交量20日变化", "vol_diff20"),
        ("成交量趋势(MA5-MA20)", "vol_trend"),
        ("成交量趋势变化5日", "vol_trend_diff5"),
        ("成交量趋势变化20日", "vol_trend_diff20"),
    ]

    for fwd_label, fwd_col in [("未来1天", "fwd1"), ("未来2天", "fwd2")]:
        print(f"\n{'='*70}")
        print(f"=== 全样本 IC  (目标: {fwd_label}收益) ===")
        print(f"{'='*70}")
        print(f"{'因子':>22} {'IC均值':>10} {'IC标准差':>10} {'ICIR':>8} {'IC胜率':>8} {'天数':>6}")
        print("-" * 70)

        results = {}
        for label, col in factors:
            ics = []
            for dt, grp in px.groupby("dt"):
                sub = grp[[col, fwd_col]].dropna()
                if len(sub) >= 30:
                    rho, _ = spearmanr(sub[col], sub[fwd_col])
                    if not np.isnan(rho):
                        ics.append((dt, rho))
            if ics:
                ic_df = pd.DataFrame(ics, columns=["date", "ic"])
                ic_mean = ic_df["ic"].mean()
                ic_std = ic_df["ic"].std()
                icir = ic_mean / ic_std if ic_std > 0 else 0
                win_rate = (ic_df["ic"] > 0).mean()
                results[label] = {
                    "ic_mean": ic_mean,
                    "ic_std": ic_std,
                    "icir": icir,
                    "win_rate": win_rate,
                    "n_days": len(ic_df),
                }
                print(f"{label:>22} {ic_mean:>+10.4f} {ic_std:>10.4f} {icir:>+8.3f} "
                      f"{win_rate:>8.1%} {len(ic_df):>6}")
            else:
                print(f"{label:>22}  无有效数据")

        # ---- 按年看 IC 稳定性 ----
        print(f"\n=== 各年 IC 均值  (目标: {fwd_label}收益) ===", flush=True)
        years = sorted(px["dt"].dt.year.unique())
        print(f"{'因子':>22}", end="")
        for y in years:
            print(f" {y:>8}", end="")
        print()
        print("-" * (22 + 9 * len(years)))
        for label, col in factors:
            print(f"{label:>22}", end="")
            for y in years:
                sub = px[px["dt"].dt.year == y].dropna(subset=[col, fwd_col])
                if len(sub) > 0:
                    rho, _ = spearmanr(sub[col], sub[fwd_col])
                    print(f" {rho:>+8.4f}", end="")
                else:
                    print(f" {'N/A':>8}", end="")
            print()

        # ---- 结论 ----
        print(f"\n=== 结论  (目标: {fwd_label}收益) ===", flush=True)
        for label, r in results.items():
            eff = "★有效" if abs(r["ic_mean"]) > 0.03 and abs(r["icir"]) > 0.3 else "✗无效"
            print(f"  {label}: IC={r['ic_mean']:+.4f}, ICIR={r['icir']:+.3f}, "
                  f"胜率={r['win_rate']:.1%} → {eff}")

        # 保存
        import json
        out = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in results.items()}
        out_path = ROOT / f"docs/sentiment_timing_study/volume_trend_change_ic_{fwd_col}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"保存 → {out_path}")

    # ---- 结论 ----
    print("\n=== 结论 ===", flush=True)
    for label, r in results.items():
        eff = "★有效" if abs(r["ic_mean"]) > 0.03 and abs(r["icir"]) > 0.3 else "✗无效"
        print(f"  {label}: IC={r['ic_mean']:+.4f}, ICIR={r['icir']:+.3f}, "
              f"胜率={r['win_rate']:.1%} → {eff}")

    # 保存
    import json
    out = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in results.items()}
    out_path = ROOT / "docs/sentiment_timing_study/volume_trend_change_ic.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n保存 → {out_path}")


if __name__ == "__main__":
    main()
