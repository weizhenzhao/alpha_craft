#!/usr/bin/env python
"""保存所有指标门控效果数据为JSON，供ECharts使用。"""
import pandas as pd
import numpy as np
import json

def main():
    sent = pd.read_csv('data/csi300_jq/csi300_sentiment_daily.csv', encoding='utf-8-sig')
    sent['交易日期'] = pd.to_datetime(sent['交易日期'])
    idx = pd.read_csv('data/csi300_jq/csi300_jq_index_daily.csv', encoding='utf-8-sig')
    idx['trade_date'] = pd.to_datetime(idx['trade_date'])
    df = sent.merge(idx[['trade_date','close']].rename(
        columns={'trade_date':'交易日期','close':'指数收盘'}), on='交易日期', how='inner'
    ).sort_values('交易日期').reset_index(drop=True)

    close = pd.to_numeric(df['指数收盘'], errors='coerce')
    amt = pd.to_numeric(df['成交额(亿元)'], errors='coerce')
    fwd1 = close.shift(-1) / close - 1

    panel = pd.read_csv('data/csi300_jq/csi300_jq_stock_daily.csv', usecols=['dt','总市值(万元)'], encoding='utf-8-sig')
    panel['dt'] = pd.to_datetime(panel['dt'].astype(str).str[:10])
    mktcap = panel.groupby('dt')['总市值(万元)'].sum() / 1e4
    turnover = amt / df['交易日期'].map(mktcap)

    def make_gate(ind):
        diff = ind.rolling(20).mean() - ind.rolling(60).mean()
        dc20 = diff - diff.shift(20)
        return dc20 > 0

    indicators = {
        '融资净买入占比': pd.to_numeric(df.get('融资净买入额(亿元)'), errors='coerce') / amt,
        '融资余额': pd.to_numeric(df['融资余额(亿元)'], errors='coerce'),
        '100-20动量': close.shift(20)/close.shift(100)-1,
        '换手率(估)': turnover,
        '涨停股占比': pd.to_numeric(df['涨停股占比'], errors='coerce'),
        '主力净流入占比': pd.to_numeric(df['主力净流入(亿元)'], errors='coerce') / amt,
        '成交额变化率': amt / amt.rolling(60).mean() - 1,
    }

    ma60 = close.rolling(60).mean()

    def calc_nav(gate_series):
        dd = pd.DataFrame({'date': df['交易日期'], 'fwd1': fwd1, 'gate': gate_series})
        dd = dd[(dd['date'] >= '2021-01-01')].dropna(subset=['fwd1','gate']).reset_index(drop=True)
        nav = (1 + dd['gate'].astype(int) * dd['fwd1']).cumprod()
        return dd['date'].dt.strftime('%Y-%m-%d').tolist(), nav.round(4).tolist(), round((nav.iloc[-1]-1)*100, 2)

    all_data = {}
    # 一直持有
    dates, navs, ret = calc_nav(pd.Series([True]*len(df)))
    all_data['一直持有'] = {'date': dates, 'nav': navs, 'ret': ret}

    for name, ind in indicators.items():
        diff = ind.rolling(20).mean() - ind.rolling(60).mean()
        dc20 = diff - diff.shift(20)
        gate = (dc20 < 0) if name in ('融资余额', '100-20动量') else (dc20 > 0)
        dates, navs, ret = calc_nav(gate)
        all_data[name] = {'date': dates, 'nav': navs, 'ret': ret}

    # 大盘MA60
    dates, navs, ret = calc_nav(close > ma60)
    all_data['大盘MA60'] = {'date': dates, 'nav': navs, 'ret': ret}

    # 双重确认
    gate1 = indicators['融资净买入占比'].rolling(20).mean() - indicators['融资净买入占比'].rolling(60).mean()
    gate1_dc = gate1 - gate1.shift(20) > 0
    dates, navs, ret = calc_nav(gate1_dc & (close > ma60))
    all_data['双重确认'] = {'date': dates, 'nav': navs, 'ret': ret}

    # 三指标融合
    gate_t = make_gate(turnover)
    gate_a = make_gate(amt / amt.rolling(60).mean() - 1)
    gate_m = close > ma60
    dd = pd.DataFrame({'date': df['交易日期'], 'fwd1': fwd1, 't': gate_t, 'a': gate_a, 'm': gate_m})
    dd = dd[(dd['date'] >= '2021-01-01')].dropna(subset=['fwd1','t','a','m']).reset_index(drop=True)

    fusion_data = {}
    for name, expr in [('AND', dd['t'] & dd['a'] & dd['m']), ('OR', dd['t'] | dd['a'] | dd['m']),
                       ('VOTE2', (dd['t'].astype(int)+dd['a'].astype(int)+dd['m'].astype(int))>=2)]:
        nav = (1 + expr.astype(int) * dd['fwd1']).cumprod()
        fusion_data[name] = {'date': dd['date'].dt.strftime('%Y-%m-%d').tolist(), 'nav': nav.round(4).tolist(), 'ret': round((nav.iloc[-1]-1)*100, 2)}

    # 逐年收益
    d0 = pd.DataFrame({'date': df['交易日期'], 'fwd1': fwd1})
    d0 = d0[(d0['date'] >= '2021-01-01')].dropna(subset=['fwd1']).reset_index(drop=True)
    d0['year'] = d0['date'].dt.year
    years = sorted(d0['year'].unique())

    data = {'all_data': all_data, 'fusion_data': fusion_data, 'years': [str(y) for y in years]}
    with open('docs/sentiment_timing_study/echarts_data.json', 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False)
    print('数据已保存')

if __name__ == '__main__':
    main()
