#!/usr/bin/env python
"""重新生成 echarts_report.html 所需的两组内嵌数据：
1. vote2_price_gate.json  -> var priceData（大盘价格 + VOTE2 门控信号）
2. echarts_data.json       -> var data（各指标累计净值 + 融合 + 逐年）
然后将最新数据嵌入 echarts_report.html。
"""
import pandas as pd
import numpy as np
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOC_DIR = os.path.join(ROOT, "docs", "sentiment_timing_study")
HTML_PATH = os.path.join(DOC_DIR, "echarts_report.html")


def load_data():
    sent = pd.read_csv(os.path.join(ROOT, "data/csi300_jq/csi300_sentiment_daily.csv"), encoding="utf-8-sig")
    sent["交易日期"] = pd.to_datetime(sent["交易日期"])
    idx = pd.read_csv(os.path.join(ROOT, "data/csi300_jq/csi300_jq_index_daily.csv"), encoding="utf-8-sig")
    idx["trade_date"] = pd.to_datetime(idx["trade_date"])
    df = sent.merge(
        idx[["trade_date", "close"]].rename(columns={"trade_date": "交易日期", "close": "指数收盘"}),
        on="交易日期",
        how="inner",
    ).sort_values("交易日期").reset_index(drop=True)

    close = pd.to_numeric(df["指数收盘"], errors="coerce")
    amt = pd.to_numeric(df["成交额(亿元)"], errors="coerce")

    panel = pd.read_csv(
        os.path.join(ROOT, "data/csi300_jq/csi300_jq_stock_daily.csv"),
        usecols=["dt", "总市值(万元)"],
        encoding="utf-8-sig",
    )
    panel["dt"] = pd.to_datetime(panel["dt"].astype(str).str[:10])
    mktcap = panel.groupby("dt")["总市值(万元)"].sum() / 1e4
    turnover = amt / df["交易日期"].map(mktcap)
    return df, close, amt, turnover


def gen_price_data(df, close, amt, turnover):
    """生成 vote2_price_gate.json"""
    ma60 = close.rolling(60).mean()

    # 门控1: 换手率(估) diff(MA20-MA60) 20日变化 > 0
    t_diff = turnover.rolling(20).mean() - turnover.rolling(60).mean()
    t_dc20 = t_diff - t_diff.shift(20)
    g1 = (t_dc20 > 0).astype(int)

    # 门控2: 成交额变化率 diff(MA20-MA60) 20日变化 > 0
    amt_chg = amt / amt.rolling(60).mean() - 1
    a_diff = amt_chg.rolling(20).mean() - amt_chg.rolling(60).mean()
    a_dc20 = a_diff - a_diff.shift(20)
    g2 = (a_dc20 > 0).astype(int)

    # 门控3: 大盘 MA60 (close > MA60)
    g3 = (close > ma60).astype(int)

    vote = g1 + g2 + g3
    can_trade = vote >= 2

    records = []
    for i in range(len(df)):
        records.append({
            "date": df["交易日期"].iloc[i].strftime("%Y-%m-%d"),
            "price": round(float(close.iloc[i]), 2) if pd.notna(close.iloc[i]) else None,
            "can_trade": bool(can_trade.iloc[i]) if pd.notna(can_trade.iloc[i]) else False,
            "vote": int(vote.iloc[i]) if pd.notna(vote.iloc[i]) else 0,
            "g1": int(g1.iloc[i]) if pd.notna(g1.iloc[i]) else 0,
            "g2": int(g2.iloc[i]) if pd.notna(g2.iloc[i]) else 0,
            "g3": int(g3.iloc[i]) if pd.notna(g3.iloc[i]) else 0,
            "dc1": round(float(t_dc20.iloc[i]), 4) if pd.notna(t_dc20.iloc[i]) else None,
            "dc2": round(float(a_dc20.iloc[i]), 4) if pd.notna(a_dc20.iloc[i]) else None,
            "ma60": round(float(ma60.iloc[i]), 2) if pd.notna(ma60.iloc[i]) else None,
            "close": round(float(close.iloc[i]), 2) if pd.notna(close.iloc[i]) else None,
        })

    # 只保留 2021-01-01 之后
    records = [r for r in records if r["date"] >= "2021-01-01"]
    return records


def gen_nav_data(df, close, amt, turnover):
    """生成 echarts_data.json"""
    fwd1 = close.shift(-1) / close - 1
    ma60 = close.rolling(60).mean()

    def calc_nav(gate_series):
        dd = pd.DataFrame({"date": df["交易日期"], "fwd1": fwd1, "gate": gate_series})
        dd = dd[dd["date"] >= "2021-01-01"].dropna(subset=["fwd1", "gate"]).reset_index(drop=True)
        nav = (1 + dd["gate"].astype(int) * dd["fwd1"]).cumprod()
        return dd["date"].dt.strftime("%Y-%m-%d").tolist(), nav.round(4).tolist(), round((nav.iloc[-1] - 1) * 100, 2)

    indicators = {
        "融资净买入占比": pd.to_numeric(df.get("融资净买入额(亿元)"), errors="coerce") / amt,
        "融资余额": pd.to_numeric(df["融资余额(亿元)"], errors="coerce"),
        "100-20动量": close.shift(20) / close.shift(100) - 1,
        "换手率(估)": turnover,
        "涨停股占比": pd.to_numeric(df["涨停股占比"], errors="coerce"),
        "主力净流入占比": pd.to_numeric(df["主力净流入(亿元)"], errors="coerce") / amt,
        "成交额变化率": amt / amt.rolling(60).mean() - 1,
    }

    all_data = {}
    dates, navs, ret = calc_nav(pd.Series([True] * len(df)))
    all_data["一直持有"] = {"date": dates, "nav": navs, "ret": ret}

    for name, ind in indicators.items():
        diff = ind.rolling(20).mean() - ind.rolling(60).mean()
        dc20 = diff - diff.shift(20)
        gate = (dc20 < 0) if name in ("融资余额", "100-20动量") else (dc20 > 0)
        dates, navs, ret = calc_nav(gate)
        all_data[name] = {"date": dates, "nav": navs, "ret": ret}

    dates, navs, ret = calc_nav(close > ma60)
    all_data["大盘MA60"] = {"date": dates, "nav": navs, "ret": ret}

    # 双重确认
    gate1 = indicators["融资净买入占比"].rolling(20).mean() - indicators["融资净买入占比"].rolling(60).mean()
    gate1_dc = gate1 - gate1.shift(20) > 0
    dates, navs, ret = calc_nav(gate1_dc & (close > ma60))
    all_data["双重确认"] = {"date": dates, "nav": navs, "ret": ret}

    # 三指标融合 VOTE2
    def make_gate(ind):
        diff = ind.rolling(20).mean() - ind.rolling(60).mean()
        dc20 = diff - diff.shift(20)
        return dc20 > 0

    gate_t = make_gate(turnover)
    gate_a = make_gate(amt / amt.rolling(60).mean() - 1)
    gate_m = close > ma60
    dd = pd.DataFrame({"date": df["交易日期"], "fwd1": fwd1, "t": gate_t, "a": gate_a, "m": gate_m})
    dd = dd[dd["date"] >= "2021-01-01"].dropna(subset=["fwd1", "t", "a", "m"]).reset_index(drop=True)

    fusion_data = {}
    for name, expr in [
        ("AND", dd["t"] & dd["a"] & dd["m"]),
        ("OR", dd["t"] | dd["a"] | dd["m"]),
        ("VOTE2", (dd["t"].astype(int) + dd["a"].astype(int) + dd["m"].astype(int)) >= 2),
    ]:
        nav = (1 + expr.astype(int) * dd["fwd1"]).cumprod()
        fusion_data[name] = {
            "date": dd["date"].dt.strftime("%Y-%m-%d").tolist(),
            "nav": nav.round(4).tolist(),
            "ret": round((nav.iloc[-1] - 1) * 100, 2),
        }

    # MA60+任一量能：MA60 确认 AND 至少一个量能指标同意
    expr_ma_any = dd["m"] & (dd["t"] | dd["a"])
    nav = (1 + expr_ma_any.astype(int) * dd["fwd1"]).cumprod()
    fusion_data["MA60+任一量能"] = {
        "date": dd["date"].dt.strftime("%Y-%m-%d").tolist(),
        "nav": nav.round(4).tolist(),
        "ret": round((nav.iloc[-1] - 1) * 100, 2),
    }

    # 软门控B(80%+20%)：3票=100%, 2票=80%, 1票=20%, 0票=0%
    vote_cnt = dd["t"].astype(int) + dd["a"].astype(int) + dd["m"].astype(int)
    pos = vote_cnt.map(lambda v: 1.0 if v >= 3 else (0.8 if v >= 2 else (0.2 if v >= 1 else 0.0)))
    nav = (1 + pos * dd["fwd1"]).cumprod()
    fusion_data["软门控B(80%+20%)"] = {
        "date": dd["date"].dt.strftime("%Y-%m-%d").tolist(),
        "nav": nav.round(4).tolist(),
        "ret": round((nav.iloc[-1] - 1) * 100, 2),
    }

    d0 = pd.DataFrame({"date": df["交易日期"], "fwd1": fwd1})
    d0 = d0[d0["date"] >= "2021-01-01"].dropna(subset=["fwd1"]).reset_index(drop=True)
    d0["year"] = d0["date"].dt.year
    years = sorted(d0["year"].unique())

    return {"all_data": all_data, "fusion_data": fusion_data, "years": [str(y) for y in years]}


def update_html(price_data, nav_data):
    """将最新数据嵌入 echarts_report.html"""
    with open(HTML_PATH, "r", encoding="utf-8") as f:
        html = f.read()

    # 替换 var data = {...};
    import re
    nav_json = json.dumps(nav_data, ensure_ascii=False)
    html = re.sub(
        r"var data = \{.*?\};",
        f"var data = {nav_json};",
        html,
        count=1,
        flags=re.DOTALL,
    )

    # 替换 var priceData = [...];
    price_json = json.dumps(price_data, ensure_ascii=False)
    html = re.sub(
        r"var priceData = \[.*?\];",
        f"var priceData = {price_json};",
        html,
        count=1,
        flags=re.DOTALL,
    )

    with open(HTML_PATH, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"已更新 {HTML_PATH}")


def main():
    df, close, amt, turnover = load_data()
    print(f"数据范围: {df['交易日期'].min().date()} ~ {df['交易日期'].max().date()}, 共 {len(df)} 行")

    price_data = gen_price_data(df, close, amt, turnover)
    nav_data = gen_nav_data(df, close, amt, turnover)

    # 保存 JSON 副本
    with open(os.path.join(DOC_DIR, "vote2_price_gate.json"), "w", encoding="utf-8") as f:
        json.dump(price_data, f, ensure_ascii=False)
    with open(os.path.join(DOC_DIR, "echarts_data.json"), "w", encoding="utf-8") as f:
        json.dump(nav_data, f, ensure_ascii=False)
    print(f"vote2_price_gate.json: {len(price_data)} 条, 最新={price_data[-1]['date']}")
    print(f"echarts_data.json: 一直持有最新={nav_data['all_data']['一直持有']['date'][-1]}")

    # 更新 HTML
    update_html(price_data, nav_data)


if __name__ == "__main__":
    main()
