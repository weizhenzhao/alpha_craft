#!/usr/bin/env python3
"""援军战法独立选股回测（方案A）：纯形态规则筛选，验证战法本身在 CSI800 上的有效性。

形态规则：
  1. 强势股：过去 N_limit 天涨停（涨跌幅≥9.5%）次数 ≥ limit_count
  2. 回调幅度：从近 N_high 天最高收盘回调 [pullback_min, pullback_max]
  3. Day1 止跌：下影线 > 实体 且 收盘 > 最低*1.01（收下影线）
  4. Day2 不创新低：Day2 最低价 ≥ Day1 最低价
  5. 入场：Day2 收盘价买入
  6. 持有：hold_days 天，期间触发止盈(profit_pct)/止损(loss_pct)提前离场

输出：每笔交易明细 + 整体统计（胜率、盈亏比、平均收益、累计净值）。
用法：
  python3 factor_gen/yuanjun_strategy.py --start 2023-01-01 --end 2026-12-31
  python3 factor_gen/yuanjun_strategy.py --profit 0.10 --loss 0.05 --hold 3
"""
import os, sys, argparse
import numpy as np, pandas as pd
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA = os.path.join(BASE, "data", "csi800_jq_stock_daily.csv")

def _limit_threshold(code):
    """按代码前缀判断涨停阈值（百分比）：创业板/科创板20%，主板10%。"""
    s = str(code)
    if s[:3] in ("300", "301", "302", "688", "689"):
        return 19.5
    return 9.5

def load_data(start=None, end=None, path=None):
    df = pd.read_csv(path or DEFAULT_DATA, low_memory=False)
    df["dt"] = pd.to_datetime(df["dt"])
    if start: df = df[df["dt"] >= pd.Timestamp(start)]
    if end:   df = df[df["dt"] <= pd.Timestamp(end)]
    df = df.sort_values(["代码", "dt"]).reset_index(drop=True)
    for c in ["开盘价(元)", "最高价(元)", "最低价(元)", "收盘价(元)", "涨跌幅(%)"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def build_signals(df, n_limit=20, limit_count=2, n_high=20,
                 pullback_min=0.30, pullback_max=0.50):
    """生成援军战法信号：Day2（入场日）标记。"""
    g = df.groupby("代码", sort=False)
    # 涨停标记：按板块区分阈值（创业板/科创板20%，主板10%）
    thr = df["代码"].map(_limit_threshold)
    df["is_limit"] = (df["涨跌幅(%)"] >= thr).astype(int)
    df["limit_cnt"] = g["is_limit"].transform(lambda x: x.rolling(n_limit, min_periods=1).sum())
    # 近 N_high 天最高收盘
    df["high_close"] = g["收盘价(元)"].transform(lambda x: x.rolling(n_high, min_periods=1).max())
    df["pullback"] = (df["high_close"] - df["收盘价(元)"]) / df["high_close"]
    # Day1 形态：下影线 > 实体 且 收盘>最低*1.01 且 回调在区间 且 强势
    df["lower_shadow"] = df[["开盘价(元)", "收盘价(元)"]].min(axis=1) - df["最低价(元)"]
    df["body"] = (df["收盘价(元)"] - df["开盘价(元)"]).abs()
    df["day1"] = (
        (df["lower_shadow"] > df["body"]) &
        (df["收盘价(元)"] > df["最低价(元)"] * 1.01) &
        (df["pullback"] >= pullback_min) & (df["pullback"] <= pullback_max) &
        (df["limit_cnt"] >= limit_count)
    )
    # Day2：当日最低价 ≥ 前一日最低价，且前一日是 Day1
    df["prev_low"] = g["最低价(元)"].shift(1)
    df["prev_day1"] = g["day1"].shift(1)
    df["signal"] = df["prev_day1"] & (df["最低价(元)"] >= df["prev_low"])
    return df

def backtrades(df, hold_days=3, profit_pct=0.10, loss_pct=0.05, allow_overlap=False):
    """对每个信号计算持有期收益（含止盈止损）。返回每笔交易明细。

    allow_overlap=False（默认）：同一股票持仓期间不重复入场——按买入日顺序
    处理信号，若新信号买入日 < 上一笔卖出日则跳过，避免同一波反弹被重复计提。
    """
    sig = df[df["signal"]].copy()
    if sig.empty:
        return pd.DataFrame()
    # 为每只股票建立 dt->row 索引，便于查未来 N 天
    trades = []
    for code, cg in df.groupby("代码", sort=False):
        cg = cg.reset_index(drop=False)  # 保留原 idx
        dt_to_pos = {d: i for i, d in enumerate(cg["dt"])}
        sig_rows = cg[cg["signal"]]
        last_sell_pos = -1  # 上一笔卖出的 pos（-1 表示尚未持仓）
        for _, row in sig_rows.iterrows():
            pos = dt_to_pos[row["dt"]]
            # 持仓期间不重复入场：买入日必须严格晚于上一笔卖出日
            if not allow_overlap and pos <= last_sell_pos:
                continue
            buy_price = row["收盘价(元)"]
            if not np.isfinite(buy_price) or buy_price <= 0:
                continue
            stop_loss = buy_price * (1 - loss_pct)
            take_profit = buy_price * (1 + profit_pct)
            sell_price = None
            sell_reason = None
            hold = 0
            for k in range(1, hold_days + 1):
                if pos + k >= len(cg):
                    break
                nd = cg.iloc[pos + k]
                hold = k
                # 止损：日内最低跌破止损线 → 用止损线卖出（保守）
                if nd["最低价(元)"] < stop_loss:
                    sell_price = stop_loss
                    sell_reason = "stop_loss"
                    break
                # 止盈：日内最高触及止盈线 → 用止盈线卖出
                if nd["最高价(元)"] >= take_profit:
                    sell_price = take_profit
                    sell_reason = "take_profit"
                    break
            if sell_price is None:
                # 到期卖出（持有满 hold_days 或数据末尾）
                if pos + hold < len(cg):
                    sell_price = cg.iloc[pos + hold]["收盘价(元)"]
                    sell_reason = "expire"
                else:
                    continue
            ret = (sell_price - buy_price) / buy_price
            trades.append({
                "代码": code, "简称": row.get("简称", ""),
                "买入日": row["dt"], "卖出日": cg.iloc[pos + hold]["dt"] if pos + hold < len(cg) else row["dt"],
                "买入价": buy_price, "卖出价": sell_price, "收益": ret,
                "卖出原因": sell_reason, "持有天数": hold,
                # 买入时可知的信号特征（用于无未来函数的 top_n 选股）
                "涨停次数": int(row.get("limit_cnt", 0)),
                "回调幅度": float(row.get("pullback", 0.0)),
            })
            last_sell_pos = pos + hold  # 更新本笔卖出 pos
    return pd.DataFrame(trades)

def report(trades, top_n=5, fee=0.003):
    if trades.empty:
        print("无信号"); return
    n = len(trades)
    win = (trades["收益"] > 0).sum()
    avg = trades["收益"].mean()
    win_avg = trades.loc[trades["收益"] > 0, "收益"].mean() if win else 0
    lose_avg = trades.loc[trades["收益"] <= 0, "收益"].mean() if (n - win) else 0
    print(f"=== 援军战法回测（单笔统计）===")
    print(f"信号数: {n}")
    print(f"胜率: {win/n*100:.2f}% ({win}/{n})")
    print(f"平均收益: {avg*100:.2f}%")
    print(f"盈利笔均收益: {win_avg*100:.2f}%  亏损笔均收益: {lose_avg*100:.2f}%")
    print(f"盈亏比: {abs(win_avg/lose_avg):.2f}" if lose_avg else "盈亏比: N/A")
    print(f"卖出原因分布: {dict(trades['卖出原因'].value_counts())}")
    # 按年统计
    trades["年"] = pd.to_datetime(trades["买入日"]).dt.year
    print("\n=== 按年单笔统计 ===")
    for yr, yg in trades.groupby("年"):
        wn = (yg["收益"] > 0).sum()
        print(f"  {yr}: 信号 {len(yg)}, 胜率 {wn/len(yg)*100:.1f}%, 平均 {yg['收益'].mean()*100:.2f}%")
    # 组合回测：按买入日聚合，每天最多 top_n 个信号，等权，扣手续费，复利
    print(f"\n=== 组合回测（每日 top{top_n}，手续费 {fee*100:.2f}%/笔）===")
    # 选股排序：用买入时可知的信号强度，避免未来函数
    #   涨停次数多 = 越强势（降序）；回调幅度小 = 回调浅 = 越强（升序）
    trades_sorted = trades.sort_values(
        ["买入日", "涨停次数", "回调幅度"], ascending=[True, False, True]
    )
    daily = trades_sorted.groupby("买入日").head(top_n)
    daily_ret = daily.groupby("买入日")["收益"].mean() - fee  # 每日组合收益扣手续费
    equity = (1 + daily_ret).prod()
    n_days = len(daily_ret)
    win_days = (daily_ret > 0).sum()
    print(f"  交易天数: {n_days}, 日胜率: {win_days/n_days*100:.1f}%")
    print(f"  日均组合收益: {daily_ret.mean()*100:.3f}%")
    print(f"  累计净值: {equity:.4f}  累计收益: {(equity-1)*100:.2f}%")
    # 组合按年
    dr_df = daily_ret.reset_index(); dr_df.columns = ["买入日", "ret"]
    dr_df["年"] = pd.to_datetime(dr_df["买入日"]).dt.year
    print("  组合按年:")
    for yr, yg in dr_df.groupby("年"):
        e = (1 + yg["ret"]).prod()
        print(f"    {yr}: 交易 {len(yg)} 天, 日均 {yg['ret'].mean()*100:.3f}%, 累计 {(e-1)*100:.2f}%")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2023-01-01")
    ap.add_argument("--end", default="2026-12-31")
    ap.add_argument("--n-limit", type=int, default=20, help="涨停观察窗口")
    ap.add_argument("--limit-count", type=int, default=2, help="涨停次数下限")
    ap.add_argument("--n-high", type=int, default=20, help="高点观察窗口")
    ap.add_argument("--pullback-min", type=float, default=0.30)
    ap.add_argument("--pullback-max", type=float, default=0.50)
    ap.add_argument("--hold", type=int, default=3, help="持有天数")
    ap.add_argument("--profit", type=float, default=0.10, help="止盈比例")
    ap.add_argument("--loss", type=float, default=0.05, help="止损比例")
    ap.add_argument("--top-n", type=int, default=5, help="每日最多选N个信号（组合回测）")
    ap.add_argument("--fee", type=float, default=0.003, help="每笔手续费（买卖合计）")
    ap.add_argument("--out", default=None)
    ap.add_argument("--data", default=None, help="行情CSV路径，默认 csi800_jq_stock_daily.csv")
    ap.add_argument("--allow-overlap", action="store_true", help="允许同一股票持仓期间重复入场（默认禁止）")
    args = ap.parse_args()
    print(f"加载数据 {args.start} ~ {args.end} ...")
    df = load_data(args.start, args.end, args.data)
    print(f"  {len(df)} 行, {df['代码'].nunique()} 只股票")
    print("构建形态信号 ...")
    df = build_signals(df, args.n_limit, args.limit_count, args.n_high, args.pullback_min, args.pullback_max)
    n_sig = df["signal"].sum()
    print(f"  信号数(Day2): {n_sig}")
    print(f"回测持有 {args.hold} 天, 止盈 {args.profit*100:.0f}%, 止损 {args.loss*100:.0f}%, 允许重叠={args.allow_overlap} ...")
    trades = backtrades(df, args.hold, args.profit, args.loss, allow_overlap=args.allow_overlap)
    report(trades, args.top_n, args.fee)
    if args.out and not trades.empty:
        trades.to_csv(args.out, index=False, encoding="utf-8-sig")
        print(f"已保存明细: {args.out}")

if __name__ == "__main__":
    main()
