"""对账：backtrader 逐笔台账 vs simulator 台账，按 (信号日期, 股票代码) 配对。"""
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
BT = BASE / "data" / "sim_bt_demo" / "bt_demo_csi300_trades.csv"
SIM = BASE / "data" / "sim_vote2_new" / "portfolio_sim_csi300_timing_pct_h2_s0t5r0_vote2d20ma60v2_trades.csv"

bt = pd.read_csv(BT, encoding="utf-8-sig")
sim = pd.read_csv(SIM, encoding="utf-8-sig")

key = ["信号日期", "股票代码"]
bt_cnt = bt.groupby(key).size().rename("bt_n")
sim_cnt = sim.groupby(key).size().rename("sim_n")
keys = pd.DataFrame({"bt_n": bt_cnt, "sim_n": sim_cnt}).fillna(0).astype(int)

print(f"backtrader 台账: {len(bt)} 笔, simulator 台账: {len(sim)} 笔")
only_sim = keys[(keys["bt_n"] == 0) & (keys["sim_n"] > 0)]
only_bt = keys[(keys["bt_n"] > 0) & (keys["sim_n"] == 0)]
both = keys[(keys["bt_n"] > 0) & (keys["sim_n"] > 0)]
print(f"仅 simulator 有: {len(only_sim)} 个(sig,code)")
print(f"仅 backtrader 有: {len(only_bt)} 个(sig,code)")
print(f"两边都有: {len(both)} 个(sig,code)")
print()

# 退出原因分布对比
print("=== 退出原因分布 ===")
print("backtrader:", bt["备注"].value_counts().to_dict())
print("simulator :", sim["备注"].value_counts().to_dict())
print()

# 仅 simulator 有的（backtrader 漏掉的）按信号日排序
if len(only_sim):
    print("=== 仅 simulator 有（backtrader 没做）前 20 ===")
    miss = sim.set_index(key).loc[only_sim.index].reset_index()
    print(miss[["信号日期", "股票代码", "股票名称", "买入日期", "买入价格",
                "卖出日期", "卖出价格", "持有交易日", "净收益率(%)", "备注"]].head(20).to_string(index=False))
    print()

# 两边都有的：按 key 取首笔配对，比较价格/日期/收益
m = pd.merge(
    bt.drop_duplicates(key),
    sim.drop_duplicates(key)[["信号日期", "股票代码", "买入日期", "买入价格",
                                "卖出日期", "卖出价格", "持有交易日", "净收益率(%)", "备注"]],
    on=key, how="inner", suffixes=("_bt", "_sim"))

def fnum(x):
    try:
        return float(x)
    except Exception:
        return float("nan")

m["buy_diff"] = m["买入价格_bt"].apply(fnum) - m["买入价格_sim"].apply(fnum)
m["sell_diff"] = m["卖出价格_bt"].apply(fnum) - m["卖出价格_sim"].apply(fnum)
m["hold_diff"] = m["持有交易日_bt"] - m["持有交易日_sim"]
m["ret_diff"] = m["净收益率(%)_bt"].apply(fnum) - m["净收益率(%)_sim"].apply(fnum)

print("=== 两边都有的配对（首笔）统计 ===")
print(f"配对数: {len(m)}")
print(f"买入价差: 均值 {m['buy_diff'].mean():.4f}, 中位 {m['buy_diff'].median():.4f}, "
      f"|差|<=0.01 占比 {(m['buy_diff'].abs()<=0.01).mean()*100:.1f}%")
print(f"卖出价差: 均值 {m['sell_diff'].mean():.4f}, 中位 {m['sell_diff'].median():.4f}, "
      f"|差|<=0.01 占比 {(m['sell_diff'].abs()<=0.01).mean()*100:.1f}%")
print(f"持有天数差: 均值 {m['hold_diff'].mean():.2f}, 中位 {m['hold_diff'].median():.2f}")
print(f"收益率差: 均值 {m['ret_diff'].mean():.3f}%, 中位 {m['ret_diff'].median():.3f}%")
print()

# 买入日期/卖出日期不一致的
m["buy_date_diff"] = (m["买入日期_bt"].astype(str) != m["买入日期_sim"].astype(str))
m["sell_date_diff"] = (m["卖出日期_bt"].astype(str) != m["卖出日期_sim"].astype(str))
print(f"买入日期不一致: {m['buy_date_diff'].sum()} / {len(m)}")
print(f"卖出日期不一致: {m['sell_date_diff'].sum()} / {len(m)}")
print()

# 收益率差异最大的 15 笔
print("=== 收益率差异最大的 15 笔（bt - sim）===")
top = m.reindex(m["ret_diff"].abs().sort_values(ascending=False).index).head(15)
print(top[["信号日期", "股票代码", "买入日期_bt", "买入价格_bt", "买入日期_sim", "买入价格_sim",
          "卖出日期_bt", "卖出价格_bt", "卖出日期_sim", "卖出价格_sim",
          "持有交易日_bt", "持有交易日_sim", "净收益率(%)_bt", "净收益率(%)_sim",
          "备注_bt", "备注_sim"]].to_string(index=False))

# 按信号日汇总两边买入笔数差异
print("\n=== 按信号日汇总买入笔数差异（sim - bt，前 20 大正差）===")
bt_by_sig = bt.groupby("信号日期").size().rename("bt")
sim_by_sig = sim.groupby("信号日期").size().rename("sim")
by_sig = pd.DataFrame({"bt": bt_by_sig, "sim": sim_by_sig}).fillna(0).astype(int)
by_sig["diff"] = by_sig["sim"] - by_sig["bt"]
print(by_sig.reindex(by_sig["diff"].sort_values(ascending=False).index).head(20).to_string())

# 仅 backtrader 有的 39 笔（backtrader 多做的）
if len(only_bt):
    print("\n=== 仅 backtrader 有（simulator 没做）全部 ===")
    extra = bt.set_index(key).loc[only_bt.index].reset_index()
    print(extra[["信号日期", "股票代码", "买入日期", "买入价格",
                "卖出日期", "卖出价格", "持有交易日", "净收益率(%)", "备注"]].to_string(index=False))
