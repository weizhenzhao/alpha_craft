#!/usr/bin/env python
"""三指标融合对比的Plotly交互图。"""
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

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

    gate_t = make_gate(turnover)
    gate_a = make_gate(amt / amt.rolling(60).mean() - 1)
    gate_m = close > close.rolling(60).mean()

    d = pd.DataFrame({
        'date': df['交易日期'], 'fwd1': fwd1,
        '换手率': gate_t, '成交额变化率': gate_a, '大盘MA60': gate_m,
    })
    d = d[(d['date'] >= '2021-01-01')].dropna(subset=['fwd1','换手率','成交额变化率','大盘MA60']).reset_index(drop=True)
    d['AND'] = d['换手率'] & d['成交额变化率'] & d['大盘MA60']
    d['OR'] = d['换手率'] | d['成交额变化率'] | d['大盘MA60']
    d['VOTE2'] = (d['换手率'].astype(int) + d['成交额变化率'].astype(int) + d['大盘MA60'].astype(int)) >= 2

    # 计算累计净值
    strategies = [
        ('换手率(估)', '换手率', '#27ae60', 2),
        ('成交额变化率', '成交额变化率', '#2ecc71', 2),
        ('大盘MA60', '大盘MA60', '#e74c3c', 2),
        ('AND（全部满足）', 'AND', '#8e44ad', 1.5),
        ('OR（任一满足）', 'OR', '#e67e22', 1.5),
        ('VOTE2（2/3满足）', 'VOTE2', '#c0392b', 3),
        ('一直持有', None, '#95a5a6', 1.5),
    ]

    fig = make_subplots(
        rows=2, cols=1,
        row_heights=[0.65, 0.35],
        vertical_spacing=0.08,
        subplot_titles=('累计净值对比（未来1天收益）', '逐年收益对比'),
    )

    # 1. 累计净值
    for name, col, color, lw in strategies:
        if col is None:
            gate = pd.Series([True]*len(d))
        else:
            gate = d[col]
        nav = (1 + gate.astype(int) * d['fwd1']).cumprod()
        ret = (nav.iloc[-1]-1)*100
        fig.add_trace(
            go.Scatter(
                x=d['date'], y=nav,
                name=f'{name} ({ret:+.1f}%)',
                line=dict(width=lw, color=color),
                mode='lines',
                hovertemplate=f'<b>{name}</b><br>日期: %{{x|%Y-%m-%d}}<br>净值: %{{y:.3f}}<extra></extra>',
            ),
            row=1, col=1
        )

    fig.add_hline(y=1, line_dash="dash", line_color="black", line_width=1, row=1, col=1)

    # 2. 逐年收益柱状图
    d['year'] = d['date'].dt.year
    years = sorted(d['year'].unique())
    bar_strategies = [('换手率(估)','换手率','#27ae60'), ('成交额变化率','成交额变化率','#2ecc71'),
                      ('大盘MA60','大盘MA60','#e74c3c'), ('AND','AND','#8e44ad'),
                      ('OR','OR','#e67e22'), ('VOTE2','VOTE2','#c0392b')]
    for name, col, color in bar_strategies:
        vals = []
        for y in years:
            dy = d[d['year']==y]
            v = ((1+dy[col].astype(int)*dy['fwd1']).prod()-1)*100
            vals.append(v)
        fig.add_trace(
            go.Bar(
                x=[str(y) for y in years], y=vals,
                name=name, marker_color=color,
                hovertemplate=f'<b>{name}</b><br>%{{x}}年: %{{y:+.2f}}%<extra></extra>',
            ),
            row=2, col=1
        )

    fig.update_layout(
        title=dict(text='三指标融合门控对比（换手率 + 成交额变化率 + 大盘MA60）', font=dict(size=18)),
        hovermode='x unified',
        legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5, font=dict(size=10)),
        height=900,
        barmode='group',
        template='plotly_white',
    )
    fig.update_xaxes(title_text='日期', row=1, col=1)
    fig.update_yaxes(title_text='净值', row=1, col=1)
    fig.update_xaxes(title_text='年份', row=2, col=1)
    fig.update_yaxes(title_text='当年收益%', row=2, col=1)

    out_html = 'docs/sentiment_timing_study/fusion_plotly.html'
    fig.write_html(out_html, include_plotlyjs='cdn')
    print(f'交互式图表已保存: {out_html}')

if __name__ == '__main__':
    main()
