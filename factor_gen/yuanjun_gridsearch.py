#!/usr/bin/env python3
"""援军战法网格搜索（优化版）：预建股票索引一次，参数组合只查信号未来。

固定 n_limit/n_high/profit/top_n，搜索 limit_count/pullback/hold/loss。
输出：data/yuanjun_gridsearch.csv（按组合累计收益降序），打印 top20。
"""
import os, sys, argparse, itertools, time
import numpy as np, pandas as pd
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "factor_gen"))
from yuanjun_strategy import load_data, _limit_threshold  # noqa


def compute_features(df, n_limit=20, n_high=20):
    df = df.copy()
    thr = df["代码"].map(_limit_threshold)
    df["is_limit"] = (df["涨跌幅(%)"] >= thr).astype(int)
    g = df.groupby("代码", sort=False)
    df["limit_cnt"] = g["is_limit"].transform(lambda x: x.rolling(n_limit, min_periods=1).sum())
    df["high_close"] = g["收盘价(元)"].transform(lambda x: x.rolling(n_high, min_periods=1).max())
    df["pullback"] = (df["high_close"] - df["收盘价(元)"]) / df["high_close"]
    df["lower_shadow"] = df[["开盘价(元)", "收盘价(元)"]].min(axis=1) - df["最低价(元)"]
    df["body"] = (df["收盘价(元)"] - df["开盘价(元)"]).abs()
    df["day1"] = (df["lower_shadow"] > df["body"]) & (df["收盘价(元)"] > df["最低价(元)"] * 1.01)
    df["prev_low"] = g["最低价(元)"].shift(1)
    df["prev_day1"] = g["day1"].shift(1)
    df["prev_limit_cnt"] = g["limit_cnt"].shift(1)
    df["prev_pullback"] = g["pullback"].shift(1)
    return df


def build_stock_index(df):
    """预建每只股票的 (dt->pos映射, 收盘/最高/最低/日期数组)，所有回测复用。"""
    idx = {}
    for code, cg in df.groupby("代码", sort=False):
        cg = cg.sort_values("dt").reset_index(drop=True)
        idx[code] = {
            "dt_to_pos": {d: i for i, d in enumerate(cg["dt"])},
            "close": cg["收盘价(元)"].values,
            "high": cg["最高价(元)"].values,
            "low": cg["最低价(元)"].values,
            "dt": cg["dt"].values,
            "n": len(cg),
        }
    return idx


def make_signal_mask(feat, limit_count, pullback_min, pullback_max):
    """Day1（前一天）需满足涨停次数和回调区间；Day2 不创新低。
    limit_cnt/pullback 是 Day1 当天的值，故用 prev_day1 已含的 day1 形态 +
    prev_limit_cnt / prev_pullback（shift(1)）作为 Day1 条件。"""
    return (feat["prev_day1"]
            & (feat["最低价(元)"] >= feat["prev_low"])
            & (feat["prev_limit_cnt"] >= limit_count)
            & (feat["prev_pullback"] >= pullback_min)
            & (feat["prev_pullback"] <= pullback_max))


def backtrades_fast(feat, mask, idx, hold_days=3, profit_pct=0.10, loss_pct=0.05):
    """用预建索引查信号未来，避免重复 groupby 全 df。"""
    sig = feat[mask]
    if sig.empty:
        return pd.DataFrame()
    trades = []
    for _, row in sig.iterrows():
        code = row["代码"]
        info = idx.get(code)
        if info is None:
            continue
        pos = info["dt_to_pos"].get(row["dt"])
        if pos is None:
            continue
        buy_price = row["收盘价(元)"]
        if not np.isfinite(buy_price) or buy_price <= 0:
            continue
        stop_loss = buy_price * (1 - loss_pct)
        take_profit = buy_price * (1 + profit_pct)
        sell_price = None; sell_reason = None; hold = 0
        for k in range(1, hold_days + 1):
            p = pos + k
            if p >= info["n"]: break
            hold = k
            if info["low"][p] < stop_loss:
                sell_price = stop_loss; sell_reason = "stop_loss"; break
            if info["high"][p] >= take_profit:
                sell_price = take_profit; sell_reason = "take_profit"; break
        if sell_price is None:
            p = pos + hold
            if p < info["n"]:
                sell_price = info["close"][p]; sell_reason = "expire"
            else:
                continue
        ret = (sell_price - buy_price) / buy_price
        sell_dt = info["dt"][pos + hold] if pos + hold < info["n"] else row["dt"]
        trades.append({
            "代码": code, "简称": row.get("简称", ""),
            "买入日": row["dt"], "卖出日": sell_dt,
            "买入价": buy_price, "卖出价": sell_price, "收益": ret,
            "卖出原因": sell_reason, "持有天数": hold,
            "涨停次数": int(row.get("limit_cnt", 0)), "回调幅度": float(row.get("pullback", 0.0)),
        })
    return pd.DataFrame(trades)


def metrics(trades, top_n=5, fee=0.003):
    if trades is None or trades.empty:
        return {"信号数": 0, "胜率": np.nan, "平均收益": np.nan, "盈亏比": np.nan,
                "组合累计": np.nan, "组合日胜率": np.nan, "交易天数": 0}
    n = len(trades); win = (trades["收益"] > 0).sum()
    win_avg = trades.loc[trades["收益"] > 0, "收益"].mean() if win else 0
    lose_avg = trades.loc[trades["收益"] <= 0, "收益"].mean() if (n - win) else 0
    ts = trades.sort_values(["买入日", "涨停次数", "回调幅度"], ascending=[True, False, True])
    daily = ts.groupby("买入日").head(top_n)
    daily_ret = daily.groupby("买入日")["收益"].mean() - fee
    equity = (1 + daily_ret).prod()
    nd = len(daily_ret)
    return {"信号数": n, "胜率": round(win/n*100, 2), "平均收益": round(trades["收益"].mean()*100, 3),
            "盈亏比": round(abs(win_avg/lose_avg), 2) if lose_avg else np.nan,
            "组合累计": round((equity-1)*100, 2),
            "组合日胜率": round((daily_ret>0).mean()*100, 1) if nd else np.nan,
            "交易天数": nd}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(BASE, "data", "csi_all_jq_stock_daily.csv"))
    ap.add_argument("--start", default="2016-01-01")
    ap.add_argument("--end", default="2026-12-31")
    ap.add_argument("--top-n", type=int, default=5)
    ap.add_argument("--fee", type=float, default=0.003)
    ap.add_argument("--out", default=os.path.join(BASE, "data", "yuanjun_gridsearch.csv"))
    ap.add_argument("--limit-counts", default="2,3,4,5")
    ap.add_argument("--pullback-mins", default="0.25,0.30,0.35")
    ap.add_argument("--pullback-maxs", default="0.45,0.50,0.55")
    ap.add_argument("--holds", default="2,3,5")
    ap.add_argument("--losses", default="0.04,0.05,0.07")
    ap.add_argument("--n-limits", default="10,15,20", help="涨停观察窗口网格")
    ap.add_argument("--n-highs", default="15,20,30", help="高点观察窗口网格")
    ap.add_argument("--profits", default="0.08,0.10,0.15", help="止盈比例网格")
    args = ap.parse_args()

    lcs = [int(x) for x in args.limit_counts.split(",")]
    pmins = [float(x) for x in args.pullback_mins.split(",")]
    pmaxs = [float(x) for x in args.pullback_maxs.split(",")]
    holds = [int(x) for x in args.holds.split(",")]
    losses = [float(x) for x in args.losses.split(",")]
    n_limits = [int(x) for x in args.n_limits.split(",")]
    n_highs = [int(x) for x in args.n_highs.split(",")]
    profits = [float(x) for x in args.profits.split(",")]

    print(f"加载数据 {args.start} ~ {args.end} ...")
    df = load_data(args.start, args.end, args.data)
    print(f"  {len(df)} 行, {df['代码'].nunique()} 只股票")
    t0 = time.perf_counter()
    # stock_index 只依赖 close/high/low/dt，与 n_limit/n_high 无关，建一次复用
    idx = build_stock_index(df)
    print(f"股票索引预建完成: {len(idx)} 只, {time.perf_counter()-t0:.1f}s")

    sig_combos = [(lc, pmin, pmax) for lc, pmin, pmax in itertools.product(lcs, pmins, pmaxs) if pmin < pmax]
    trade_combos = list(itertools.product(holds, losses, profits))
    window_combos = list(itertools.product(n_limits, n_highs))
    total = len(window_combos) * len(sig_combos) * len(trade_combos)
    print(f"网格: {len(window_combos)} window × {len(sig_combos)} signal × {len(trade_combos)} trade = {total} 组合")

    results = []
    t_start = time.perf_counter()
    done = 0
    for n_limit, n_high in window_combos:
        tf = time.perf_counter()
        feat = compute_features(df, n_limit, n_high)
        feat_t = time.perf_counter() - tf
        for lc, pmin, pmax in sig_combos:
            mask = make_signal_mask(feat, lc, pmin, pmax)
            n_sig = int(mask.sum())
            if n_sig == 0:
                for hold, loss, profit in trade_combos:
                    results.append({"n_limit": n_limit, "n_high": n_high,
                                    "limit_count": lc, "pullback_min": pmin, "pullback_max": pmax,
                                    "hold": hold, "loss": loss, "profit": profit, "信号数": 0})
                    done += 1
                continue
            for hold, loss, profit in trade_combos:
                trades = backtrades_fast(feat, mask, idx, hold, profit, loss)
                m = metrics(trades, args.top_n, args.fee)
                results.append({"n_limit": n_limit, "n_high": n_high,
                                "limit_count": lc, "pullback_min": pmin, "pullback_max": pmax,
                                "hold": hold, "loss": loss, "profit": profit, **m})
                done += 1
        print(f"[window n_limit={n_limit} n_high={n_high}] 特征{feat_t:.1f}s | 进度 {done}/{total} | 累计{time.perf_counter()-t_start:.0f}s", flush=True)

    res = pd.DataFrame(results).sort_values("组合累计", ascending=False).reset_index(drop=True)
    res.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"\n=== 网格搜索完成: {len(res)} 组合 → {args.out} ===")
    print(f"总耗时: {time.perf_counter()-t_start:.0f}s")
    print("\n=== TOP 30（按组合累计收益降序）===")
    cols = ["n_limit", "n_high", "limit_count", "pullback_min", "pullback_max", "hold", "loss", "profit",
            "信号数", "胜率", "平均收益", "盈亏比", "组合累计", "组合日胜率", "交易天数"]
    cols = [c for c in cols if c in res.columns]
    print(res[cols].head(30).to_string(index=False))


if __name__ == "__main__":
    main()
