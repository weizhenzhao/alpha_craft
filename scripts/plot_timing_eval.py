#!/usr/bin/env python
"""直接用大盘价格走势评测择时门控效果。"""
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

    d = pd.DataFrame({
        'date': df['交易日期'], 'close': close,
        'dc20': dc20, 'ma60': ma60, 'fwd2': fwd2,
    })
    d = d[(d['date'] >= '2021-01-01')].dropna(subset=['fwd2','dc20','ma60']).reset_index(drop=True)
    d['gate1'] = d['dc20'] > 0
    d['gate2'] = d['close'] > d['ma60']
    d['gate'] = d['gate1'] & d['gate2']

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # 1. 大盘走势 + 允许交易时点
    ax1 = axes[0, 0]
    ax1.plot(d['date'], d['close'], color='#2c3e50', linewidth=1.5, label='沪深300')
    can = d[d['gate']==True]
    ax1.scatter(can['date'], can['close'], color='#27ae60', s=3, alpha=0.5, label='允许交易')
    ax1.set_ylabel('沪深300', fontsize=11)
    ax1.set_title('大盘走势 + 允许交易时点（绿色点）', fontsize=12, fontweight='bold')
    ax1.legend(loc='upper right', fontsize=9)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=6))

    # 2. 未来2天收益分布对比
    ax2 = axes[0, 1]
    can_ret = d[d['gate']==True]['fwd2']*100
    block_ret = d[d['gate']==False]['fwd2']*100
    bp = ax2.boxplot([can_ret.dropna(), block_ret.dropna()],
                     tick_labels=['允许交易', '空仓拦截'],
                     patch_artist=True, showmeans=True)
    bp['boxes'][0].set_facecolor('#27ae60')
    bp['boxes'][0].set_alpha(0.6)
    bp['boxes'][1].set_facecolor('#e74c3c')
    bp['boxes'][1].set_alpha(0.6)
    ax2.axhline(0, color='black', linewidth=0.5)
    ax2.set_ylabel('未来2天收益%', fontsize=11)
    ax2.set_title(f'收益分布：交易{can_ret.mean():+.3f}% vs 空仓{block_ret.mean():+.3f}%',
                  fontsize=12, fontweight='bold')

    # 3. 三种门控对比
    ax3 = axes[1, 0]
    gates = [('融资净买入占比', 'gate1'), ('大盘MA60', 'gate2'), ('双重确认', 'gate')]
    names = []
    can_means = []
    block_means = []
    for name, col in gates:
        c = d[d[col]==True]
        b = d[d[col]==False]
        names.append(name)
        can_means.append(c['fwd2'].mean()*100)
        block_means.append(b['fwd2'].mean()*100)

    x = range(len(names))
    ax3.bar([i-0.25 for i in x], can_means, 0.25, label='允许交易%/天', color='#27ae60', alpha=0.8)
    ax3.bar([i for i in x], block_means, 0.25, label='空仓%/天', color='#e74c3c', alpha=0.8)
    ax3.axhline(0, color='black', linewidth=0.5)
    ax3.set_xticks([i-0.125 for i in x])
    ax3.set_xticklabels(names, fontsize=10)
    ax3.set_ylabel('未来2天平均收益%', fontsize=11)
    ax3.set_title('三种门控：允许交易 vs 空仓 收益对比', fontsize=12, fontweight='bold')
    ax3.legend(fontsize=9)
    for i in x:
        ax3.text(i-0.25, can_means[i]+0.01, f'{can_means[i]:+.3f}', ha='center', fontsize=8)
        ax3.text(i, block_means[i]+0.01, f'{block_means[i]:+.3f}', ha='center', fontsize=8)

    # 4. 累计净值对比
    ax4 = axes[1, 1]
    d['nav_hold'] = d['close'] / d['close'].iloc[0]
    d['nav_gate'] = (1 + d['gate'].astype(int) * d['fwd2']).cumprod()
    ax4.plot(d['date'], d['nav_hold'], color='#95a5a6', linewidth=1.5, label='一直持有大盘')
    ax4.plot(d['date'], d['nav_gate'], color='#e74c3c', linewidth=2, label='只在允许交易时持有')
    ax4.set_ylabel('净值', fontsize=11)
    ax4.set_title('累计净值对比：一直持有 vs 择时持有', fontsize=12, fontweight='bold')
    ax4.legend(loc='upper left', fontsize=10)
    ax4.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax4.xaxis.set_major_locator(mdates.MonthLocator(interval=6))

    plt.tight_layout()
    out_png = 'docs/sentiment_timing_study/timing_eval_index.png'
    fig.savefig(out_png, dpi=100, bbox_inches='tight')
    plt.close()
    print(f'图已保存: {out_png}')

if __name__ == '__main__':
    main()
