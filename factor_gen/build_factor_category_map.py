"""因子风格归类：把 Alpha191 + 辅助特征按公式语义归类。

输出 factor_cache/factor_category_map.csv，列：
  factor, category, description

类别（7 类）：
  momentum       动量/趋势
  mean_reversion 均值回归/超跌
  volatility      波动/振幅
  volume_price    量价关系
  liquidity       流动性/换手
  fundamental     基本面/规模/估值/beta
  other           其他（无法干净归入以上类别的复合公式）
"""
from __future__ import annotations
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "factor_cache" / "factor_category_map.csv"

# Alpha191 分类（基于 Alpha_old/alphas191.py 公式语义）
ALPHA_CATEGORY = {
    # === momentum 动量/趋势 ===
    "alpha002": "momentum",   # -1*Delta(收盘位置,1)
    "alpha004": "momentum",   # 均线+量判断趋势
    "alpha015": "momentum",   # open/前收-1 开盘缺口
    "alpha028": "momentum",   # 随机指标KDJ类
    "alpha033": "momentum",   # 长期动量240d-20d
    "alpha037": "momentum",   # 5日开盘×收益
    "alpha086": "momentum",   # 复杂趋势判断
    "alpha098": "momentum",   # 复杂趋势判断
    "alpha101": "momentum",   # 量价corr判断
    "alpha107": "momentum",   # 开盘缺口三方向
    "alpha116": "momentum",   # Regbeta(close,20) 趋势斜率
    "alpha117": "momentum",   # 量×价格×收益rank
    "alpha122": "momentum",   # 三重SMA log变化率
    "alpha133": "momentum",   # highday-lowday
    "alpha134": "momentum",   # 12日收益×量
    "alpha135": "momentum",   # 20日收益平滑
    "alpha151": "momentum",   # Sma(20日收益)
    "alpha162": "momentum",   # RSI归一化
    "alpha169": "momentum",   # MACD类
    "alpha173": "momentum",   # 三重SMA
    "alpha177": "momentum",   # highday
    "alpha178": "momentum",   # 日收益×量
    "alpha187": "momentum",   # 开盘向上动量sum
    "alpha197": "momentum",   # 3日sign收益×量比
    "alpha200": "momentum",   # sign(Δclose)×|close-prev_open|/vol
    "alpha202": "momentum",   # sma(日收益,10)
    "alpha203": "momentum",   # sum(收盘vs前收方向)
    "alpha006": "momentum",   # -1*rank(sign(delta(open加权,4)))
    "alpha072": "momentum",   # 随机指标SMA
    "alpha043": "volume_price",  # sum(量带方向,6)
    "alpha121": "volume_price",  # 复杂vwap量价
    "alpha180": "volume_price",  # 复杂量价
    "alpha171": "mean_reversion",  # 收盘位置+开盘幂加权
    "alpha185": "mean_reversion",  # -1*(1-open/close)^2 实体相对大小
    "alpha154": "volume_price",  # cond判断 vwap-16日低点 vs 量价corr（vwap×均量）
    # === mean_reversion 均值回归/超跌 ===
    "alpha031": "mean_reversion",  # (close-MA12)/MA12
    "alpha046": "mean_reversion",  # (MA3+MA6+MA12+MA24)/(4*close)
    "alpha066": "mean_reversion",  # (close-MA6)/MA6
    "alpha071": "mean_reversion",  # (close-MA24)/MA24
    "alpha085": "mean_reversion",  # 量rank×(-1*7日收益rank)
    "alpha091": "mean_reversion",  # (close-max(close,5))×量
    "alpha120": "mean_reversion",  # rank(vwap-close)/rank(vwap+close)
    "alpha124": "mean_reversion",  # (close-vwap)/decay(max(close,30))
    "alpha127": "mean_reversion",  # 偏离12日高点均方
    "alpha153": "mean_reversion",  # (MA3+MA6+MA12+MA24)/4 均价
    "alpha183": "mean_reversion",  # 累积偏离24日均值
    "alpha189": "mean_reversion",  # |close-MA6|均值
    "alpha192": "mean_reversion",  # rank((vwap-close)/decay(vwap,5))
    "alpha194": "mean_reversion",  # rank(vwap-close)/rank(vwap+close)
    "alpha205": "mean_reversion",  # log((H+L+C)/(3*vwap))
    # === volatility 波动/振幅 ===
    "alpha010": "volatility",  # max(下跌std,close)^2
    "alpha042": "volatility",  # -1*rank(std(high,10))×corr
    "alpha076": "volatility",  # std(收益/量,20)/mean
    "alpha109": "volatility",  # sma(high-low)/sma(sma)
    "alpha140": "volatility",  # 复杂rank
    "alpha158": "volatility",  # (high-MA15-low-MA15)/close
    "alpha161": "volatility",  # ATR(12)
    "alpha165": "volatility",  # 累积偏离均值/std
    "alpha172": "volatility",  # ATR类
    "alpha174": "volatility",  # 上涨时std
    "alpha186": "volatility",  # ATR类
    "alpha188": "volatility",  # (high-low-sma)/sma*100
    "alpha198": "volatility",  # sign(Δclose)×max(std,20)
    "alpha201": "volatility",  # rank(max(std5,std20))×sign
    # === volume_price 量价关系 ===
    "alpha001": "volume_price",  # -1*corr(delta(log(vol),1),close-open)
    "alpha005": "volume_price",  # -1*tsmax(corr(tsrank(vol),tsrank(high)))
    "alpha007": "volume_price",  # vwap-close×delta(vol)
    "alpha008": "volume_price",  # rank(delta(vwap加权,4))
    "alpha009": "volume_price",  # sma(振幅/量,7)
    "alpha011": "volume_price",  # sum(收盘位置×vol,6)
    "alpha012": "volume_price",  # rank(open-MA10vwap)×|close-vwap|
    "alpha016": "volume_price",  # -1*tsmax(corr(rank(vol),rank(vwap)))
    "alpha017": "volume_price",  # rank(vwap-max(vwap,15))^delta(close,5)
    "alpha026": "volume_price",  # (MA7-close)+corr(vwap,close,230)
    "alpha032": "volume_price",  # -1*sum(corr(rank(high),rank(vol)))
    "alpha036": "volume_price",  # rank(sum(corr(rank(vol),rank(vwap))))
    "alpha039": "volume_price",  # 复杂decay corr
    "alpha040": "volume_price",  # 上涨日量/下跌日量
    "alpha044": "volume_price",  # 复杂decay corr
    "alpha045": "volume_price",  # rank(delta(close加权))×corr(vwap,vol)
    "alpha048": "volume_price",  # -1*rank(sign收益)×量比
    "alpha054": "volume_price",  # -1*rank(std+close-open+corr)
    "alpha056": "volume_price",  # open位置vs量价corr
    "alpha060": "volume_price",  # sum(收盘位置×vol,20)
    "alpha061": "volume_price",  # max(decay delta vwap, decay corr)
    "alpha062": "volume_price",  # -1*corr(high,rank(vol),5)
    "alpha064": "volume_price",  # 复杂量价corr
    "alpha068": "volume_price",  # sma(振幅/量,15)
    "alpha073": "volume_price",  # 复杂量价decay
    "alpha074": "volume_price",  # 复杂量价corr
    "alpha077": "volume_price",  # 复杂decay
    "alpha083": "volume_price",  # -1*rank(cov(high,vol))
    "alpha084": "volume_price",  # sum(量带方向,20)
    "alpha087": "volume_price",  # 复杂decay vwap
    "alpha090": "volume_price",  # -1*corr(rank(vwap),rank(vol))
    "alpha092": "volume_price",  # 复杂量价
    "alpha094": "volume_price",  # sum(量带方向,30)
    "alpha099": "volume_price",  # -1*rank(cov(close,vol))
    "alpha104": "volume_price",  # -1*delta(corr(high,vol))×std
    "alpha105": "volume_price",  # -1*corr(rank(open),rank(vol))
    "alpha108": "volume_price",  # -1*rank(high-min)^corr(vwap,vol)
    "alpha111": "volume_price",  # sma(vol×收盘位置)快慢差
    "alpha113": "volume_price",  # 复杂量价
    "alpha114": "volume_price",  # 复杂量价
    "alpha115": "volume_price",  # 复杂量价
    "alpha119": "volume_price",  # 复杂量价decay
    "alpha123": "volume_price",  # 量价corr判断
    "alpha125": "volume_price",  # 复杂量价decay
    "alpha128": "volume_price",  # 上涨日量价/下跌日量价
    "alpha130": "volume_price",  # 复杂量价
    "alpha131": "volume_price",  # rank(delta(vwap))^tsrank(corr)
    "alpha136": "volume_price",  # -1*rank(delta(ret))×corr(open,vol)
    "alpha139": "volume_price",  # -1*corr(open,vol,10)
    "alpha141": "volume_price",  # -1*rank(corr(high,vol))
    "alpha142": "volume_price",  # 复杂量价rank
    "alpha144": "volume_price",  # 下跌日收益/amount
    "alpha148": "volume_price",  # 量价判断
    "alpha150": "volume_price",  # (H+L+C)/3*vol
    "alpha156": "volume_price",  # 复杂量价
    "alpha163": "volume_price",  # -1*ret*vol*vwap*(high-close)
    "alpha170": "volume_price",  # 复杂量价
    "alpha176": "volume_price",  # corr(收盘位置,rank(vol))
    "alpha179": "volume_price",  # rank(corr(vwap,vol))×corr(low,vol)
    "alpha181": "volume_price",  # 个股vs指数beta
    "alpha182": "volume_price",  # 个股与指数同向count
    "alpha184": "volume_price",  # -1*corr(delay(open-close),close)
    "alpha191": "volume_price",  # 量价corr+中枢
    "alpha193": "volume_price",  # 复杂量价
    "alpha196": "volume_price",  # corr(open,close)×(vwap-(H+L+C)/3)
    "alpha199": "volume_price",  # sum(量带方向,6)
    # === liquidity 流动性/换手 ===
    "alpha132": "liquidity",  # mean(amount,20)
    "alpha145": "liquidity",  # (MA9vol-MA26vol)/MA12vol
    "alpha155": "liquidity",  # sma量MACD
    "alpha168": "liquidity",  # -1*vol/MA20vol 缩量
    "alpha208": "volume_price",  # APB_5d_mean20 log(等权均价/量加权均价)平滑
    "alpha209": "volatility",  # 高/低价格状态振幅差 AMP_IDEAL_20_LAM6
    "alpha210": "mean_reversion",  # COIN_TEAM_20 球队硬币修正反转(波动翻转+换手翻转)
    # === 以下为按公式语义细分后的原 other 类 ===
    "alpha013": "volume_price",  # (high*low)^0.5-vwap 价格中枢vs vwap 偏离
    "alpha021": "momentum",      # Regbeta(MA6,sequence) 均线趋势斜率
    "alpha022": "mean_reversion",# sma(偏离MA6变化) 均值回归偏离动量
    "alpha025": "mean_reversion",# 复杂rank×250日收益 超跌反转复合
    "alpha035": "volume_price",  # 复杂decay delta(open) vs 量价corr
    "alpha038": "momentum",      # 创20日新高时-1*delta(high,2) 新高回落
    "alpha041": "mean_reversion",# -1*rank(tsmax(delta(vwap,3),5)) vwap过度上行反转
    "alpha055": "volatility",    # 复杂ATR
    "alpha058": "momentum",      # count(close>prev,20)/20 上涨日占比
    "alpha069": "momentum",      # DTM/DBM 上下行力量对比
    "alpha075": "momentum",      # 大盘下跌日个股收阳占比（逆势强度）
    "alpha081": "liquidity",     # sma(vol,21) 成交量水平
    "alpha103": "mean_reversion",# (20-lowday)/20*100 距20日低点位置（低位=高值）
    "alpha129": "volatility",    # sum(下跌日|收益|,12) 下行波动累积
    "alpha137": "volatility",    # 复杂ATR
    "alpha146": "mean_reversion",# 复杂收益偏离（收益偏离其长均线）
    "alpha152": "momentum",      # 复杂MACD（9日收益动量的均线差）
    "alpha157": "momentum",      # 复杂rank 嵌套(-1*delta(close,5))动量+延迟动量
    "alpha159": "mean_reversion",# 复杂偏离（收盘距6/12/24日区间的位置）
    "alpha160": "volatility",    # 下跌时std
    "alpha164": "volatility",    # 复杂sma 上涨日收益倒数/(high-low)
    "alpha166": "mean_reversion",# 偏度（负偏=下跌极端）
}

# 辅助特征分类
AUX_CATEGORY = {
    "成交量(万股)": "liquidity",
    "换手率(%)": "liquidity",
    "PE市盈率": "fundamental",   # 估值
    "总市值(万元)": "fundamental", # 规模
    "净利润": "fundamental",      # 基本面
    "营业收入": "fundamental",    # 基本面
    "净资产": "fundamental",      # 基本面
    "个股动量_5d": "momentum",
    "个股动量_20d": "momentum",
    "指数残差b1": "fundamental",  # beta
}

# 因子描述（关键因子）
DESCRIPTIONS = {
    "alpha046": "均线是否高于现价 (MA3+MA6+MA12+MA24)/(4*close)",
    "alpha015": "开盘缺口 open/前收-1",
    "alpha168": "缩量 -vol/MA20vol",
    "alpha171": "收盘位置+开盘幂加权",
    "alpha191": "量价配合+中枢 corr(MA20量,low,5)+(H+L)/2-close",
    "alpha134": "12日涨幅带量",
    "alpha198": "涨跌方向×近20日最大波动",
    "alpha205": "收盘相对vwap log((H+L+C)/(3*vwap))",
    "alpha192": "vwap偏离 rank((vwap-close)/decay(vwap,5))",
}


def main():
    import sys
    sys.path.insert(0, str(ROOT))
    from tools.steps import ALPHA_LIST
    alpha_list = [a.strip() for a in ALPHA_LIST.split(",") if a.strip()]

    rows = []
    # 仅输出 ALPHA_LIST 中的 125 个 alpha
    for factor in alpha_list:
        cat = ALPHA_CATEGORY.get(factor, "other")
        rows.append({
            "factor": factor,
            "category": cat,
            "description": DESCRIPTIONS.get(factor, ""),
        })
    # 辅助特征
    for factor, cat in AUX_CATEGORY.items():
        rows.append({
            "factor": factor,
            "category": cat,
            "description": "辅助特征",
        })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["factor", "category", "description"])
        w.writeheader()
        w.writerows(rows)

    from collections import Counter
    cats = Counter(r["category"] for r in rows)
    print(f"已写入 {OUT}（{len(rows)} 个因子 = {len(alpha_list)} alpha + {len(AUX_CATEGORY)} 辅助）")
    print("=== 分类统计 ===")
    for cat, cnt in cats.most_common():
        print(f"  {cat:16s}: {cnt}")

    # 校验
    missing = [a for a in alpha_list if a not in ALPHA_CATEGORY]
    if missing:
        print(f"\n⚠️ 未分类: {missing}")
    else:
        print(f"\n✅ 全部 {len(alpha_list)} 个 alpha 已分类")


if __name__ == "__main__":
    main()

