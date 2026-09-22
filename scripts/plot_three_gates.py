#!/usr/bin/env python
"""三种门控的收益对比图。"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

plt.rcParams['font.sans-serif'] = ['PingFang SC', 'Heiti SC', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style('whitegrid', {'font.sans-serif': ['PingFang SC', 'Heiti SC', 'SimHei']})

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
    fin_net = pd.to_numeric(df.get('融资净买入额(亿元)'), errors='coerce')
    ratio = fin_net / amt
    diff = ratio.rolling(20).mean() - ratio.rolling(60).mean()
    dc20 = diff - diff.shift(20)
    ma60 = close.rolling(60).mean()
    fwd2 = close.shift(-2) / close - 1

    d = pd.DataFrame({'date': df['交易日期'], 'close': close, 'dc20': dc20, 'ma60': ma60, 'fwd2': fwd2})
    d = d[(d['date'] >= '2021-01-01')].dropna(subset=['fwd2','dc20','ma60']).reset_index(drop=True)
    d['gate1'] = d['dc20'] > 0
    d['gate2'] = d['close'] > d['ma60']
    d['gate'] = d['gate1'] & d['gate2']

    # 计算累计净值
    d['nav_hold'] = (1 + d['fwd2']).cumprod()
    d['nav_g1'] = (1 + d['gate1'].astype(int) * d['fwd2']).cumprod()
    d['nav_g2'] = (1 + d['gate2'].astype(int) * d['fwd2']).cumprod()
    d['nav_g'] = (1 + d['gate'].astype(int) * d['fwd2']).cumprod()

    fig, axes = plt.subplots(2, 1, figsize=(14, 9), gridspec_kw={'height_ratios': [2, 1]})

    # 1. 累计净值对比
    ax1 = axes[0]
    ax1.plot(d['date'], d['nav_hold'], color='#95a5a6', linewidth=1.5, label='一直持有大盘', alpha=0.8)
    ax1.plot(d['date'], d['nav_g1'], color='#3498db', linewidth=2, label='融资净买入占比')
    ax1.plot(d['date'], d['nav_g2'], color='#9b59b6', linewidth=2, label='大盘MA60')
    ax1.plot(d['date'], d['nav_g'], color='#e74c3c', linewidth=2.5, label='双重确认')
    ax1.axhline(1, color='black', linewidth=0.5, linestyle='--')
    ax1.set_ylabel('净值', fontsize=12)
    ax1.set_title('三种门控收益对比：按门控信号持有大盘（允许交易时持有，空仓时不持有）',
                  fontsize=13, fontweight='bold')
    ax1.legend(loc='upper left', fontsize=11)

    # 标注最终收益
    final_hold = d['nav_hold'].iloc[-1]
    final_g1 = d['nav_g1'].iloc[-1]
    final_g2 = d['nav_g2'].iloc[-1]
    final_g = d['nav_g'].iloc[-1]
    ax1.text(d['date'].iloc[-1], final_hold, f' {final_hold-1:+.1%}', fontsize=9, color='#95a5a6')
    ax1.text(d['date'].iloc[-1], final_g1, f' {final_g1-1:+.1%}', fontsize=9, color='#3498db')
    ax1.text(d['date'].iloc[-1], final_g2, f' {final_g2-1:+.1%}', fontsize=9, color='#9b59b6')
    ax1.text(d['date'].iloc[-1], final_g, f' {final_g-1:+.1%}', fontsize=9, color='#e74c3c')

    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=6))

    # 2. 逐年收益柱状图
    ax2 = axes[1]
    d['year'] = d['date'].dt.year
    years = sorted(d['year'].unique())
    hold_by_year = []
    g1_by_year = []
    g2_by_year = []
    g_by_year = []
    for y in years:
        dy = d[d['year']==y]
        hold_by_year.append(((1+dy['fwd2']).prod()-1)*100)
        g1_by_year.append(((1+dy['gate1'].astype(int)*dy['fwd2']).prod()-1)*100)
        g2_by_year.append(((1+dy['gate2'].astype(int)*dy['fwd2']).prod()-1)*100)
        g_by_year.append(((1+dy['gate'].astype(int)*dy['fwd2']).prod()-1)*100)

    x = np.arange(len(years))
    w = 0.2
    ax2.bar(x-1.5*w, hold_by_year, w, label='一直持有', color='#95a5a6', alpha=0.8)
    ax2.bar(x-0.5*w, g1_by_year, w, label='融资净买入', color='#3498db', alpha=0.8)
    ax2.bar(x+0.5*w, g2_by_year, w, label='大盘MA60', color='#9b59b6', alpha=0.8)
    ax2.bar(x+1.5*w, g_by_year, w, label='双重确认', color='#e74c3c', alpha=0.8)
    ax2.axhline(0, color='black', linewidth=0.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(years, fontsize=11)
    ax2.set_ylabel('当年收益%', fontsize=11)
    ax2.set_title('逐年收益对比', fontsize=13, fontweight='bold')
    ax2.legend(loc='upper left', fontsize=10)

    plt.tight_layout()
    out_png = 'docs/sentiment_timing_study/three_gates_compare.png'
    fig.savefig(out_png, dpi=100, bbox_inches='tight')
    plt.close()
    print(f'图已保存: {out_png}')

if __name__ == '__main__':
    main()
