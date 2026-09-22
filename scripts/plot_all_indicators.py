#!/usr/bin/env python
"""所有指标的累计净值对比图（未来1天收益）。"""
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
    fwd1 = close.shift(-1) / close - 1

    # 换手率
    panel = pd.read_csv('data/csi300_jq/csi300_jq_stock_daily.csv', usecols=['dt','总市值(万元)'], encoding='utf-8-sig')
    panel['dt'] = pd.to_datetime(panel['dt'].astype(str).str[:10])
    mktcap = panel.groupby('dt')['总市值(万元)'].sum() / 1e4
    turnover = amt / df['交易日期'].map(mktcap)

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
    d = pd.DataFrame({'date': df['交易日期'], 'fwd1': fwd1})
    d = d[(d['date'] >= '2021-01-01')].dropna(subset=['fwd1']).reset_index(drop=True)

    # 计算每个指标的累计净值
    navs = {}
    navs['一直持有'] = (1 + d['fwd1']).cumprod()

    for name, ind in indicators.items():
        diff = ind.rolling(20).mean() - ind.rolling(60).mean()
        dc20 = diff - diff.shift(20)
        if name in ('融资余额', '100-20动量'):
            gate = (dc20 < 0).astype(int)
        else:
            gate = (dc20 > 0).astype(int)
        dd = pd.DataFrame({'date': df['交易日期'], 'fwd1': fwd1, 'gate': gate})
        dd = dd[(dd['date'] >= '2021-01-01')].dropna(subset=['fwd1','gate']).reset_index(drop=True)
        navs[name] = (1 + dd['gate'] * dd['fwd1']).cumprod()

    # 大盘MA60
    gate_ma60 = (close > ma60).astype(int)
    dd = pd.DataFrame({'date': df['交易日期'], 'fwd1': fwd1, 'gate': gate_ma60})
    dd = dd[(dd['date'] >= '2021-01-01')].dropna(subset=['fwd1','gate']).reset_index(drop=True)
    navs['大盘MA60'] = (1 + dd['gate'] * dd['fwd1']).cumprod()

    # 双重确认
    gate1 = indicators['融资净买入占比'].rolling(20).mean() - indicators['融资净买入占比'].rolling(60).mean()
    gate1_dc = (gate1 - gate1.shift(20) > 0).astype(int)
    gate_both = gate1_dc * (close > ma60).astype(int)
    dd = pd.DataFrame({'date': df['交易日期'], 'fwd1': fwd1, 'gate': gate_both})
    dd = dd[(dd['date'] >= '2021-01-01')].dropna(subset=['fwd1','gate']).reset_index(drop=True)
    navs['双重确认'] = (1 + dd['gate'] * dd['fwd1']).cumprod()

    # 画图
    fig, ax = plt.subplots(figsize=(15, 8))

    colors = {
        '一直持有': '#95a5a6',
        '融资净买入占比': '#3498db',
        '融资余额': '#e67e22',
        '100-20动量': '#f39c12',
        '换手率(估)': '#27ae60',
        '涨停股占比': '#1abc9c',
        '主力净流入占比': '#9b59b6',
        '成交额变化率': '#2ecc71',
        '大盘MA60': '#e74c3c',
        '双重确认': '#c0392b',
    }
    linewidths = {
        '换手率(估)': 2.5,
        '成交额变化率': 2.5,
        '大盘MA60': 2.5,
        '双重确认': 2.5,
        '一直持有': 1.5,
    }

    for name, nav in navs.items():
        lw = linewidths.get(name, 1.5)
        c = colors.get(name, '#333333')
        # 对齐日期
        if name == '一直持有':
            dates = d['date']
        else:
            dd2 = pd.DataFrame({'date': df['交易日期'], 'fwd1': fwd1})
            dd2 = dd2[(dd2['date'] >= '2021-01-01')].dropna(subset=['fwd1']).reset_index(drop=True)
            if name in indicators:
                ind = indicators[name]
                diff = ind.rolling(20).mean() - ind.rolling(60).mean()
                dc20 = diff - diff.shift(20)
                if name in ('融资余额', '100-20动量'):
                    gate = (dc20 < 0).astype(int)
                else:
                    gate = (dc20 > 0).astype(int)
                dd2['gate'] = gate
                dd2 = dd2.dropna(subset=['gate']).reset_index(drop=True)
            elif name == '大盘MA60':
                dd2['gate'] = (close > ma60).astype(int)
                dd2 = dd2.dropna(subset=['gate']).reset_index(drop=True)
            elif name == '双重确认':
                gate1 = indicators['融资净买入占比'].rolling(20).mean() - indicators['融资净买入占比'].rolling(60).mean()
                gate1_dc = (gate1 - gate1.shift(20) > 0).astype(int)
                dd2['gate'] = gate1_dc * (close > ma60).astype(int)
                dd2 = dd2.dropna(subset=['gate']).reset_index(drop=True)
            dates = dd2['date']
        ax.plot(dates, nav, color=c, linewidth=lw, label=f'{name} ({nav.iloc[-1]-1:+.1%})', alpha=0.9)

    ax.axhline(1, color='black', linewidth=0.5, linestyle='--')
    ax.set_ylabel('净值', fontsize=12)
    ax.set_xlabel('日期', fontsize=12)
    ax.set_title('所有指标门控效果对比（未来1天收益：close[明天]/close[今天]-1）',
                 fontsize=14, fontweight='bold')
    ax.legend(loc='upper left', fontsize=10)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))

    plt.tight_layout()
    out_png = 'docs/sentiment_timing_study/all_indicators_1d.png'
    fig.savefig(out_png, dpi=100, bbox_inches='tight')
    plt.close()
    print(f'图已保存: {out_png}')

if __name__ == '__main__':
    main()
