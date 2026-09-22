#!/usr/bin/env python
"""用Plotly画所有指标门控效果对比的交互式图表。"""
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

    # 计算每个指标的累计净值和统计数据
    all_data = {}

    # 一直持有
    d0 = pd.DataFrame({'date': df['交易日期'], 'fwd1': fwd1})
    d0 = d0[(d0['date'] >= '2021-01-01')].dropna(subset=['fwd1']).reset_index(drop=True)
    nav0 = (1 + d0['fwd1']).cumprod()
    all_data['一直持有'] = {
        'date': d0['date'], 'nav': nav0,
        'ret': (nav0.iloc[-1]-1)*100, 'hold_rate': 100,
        'can_mean': d0['fwd1'].mean()*100, 'block_mean': None, 'diff': None
    }

    for name, ind in indicators.items():
        diff = ind.rolling(20).mean() - ind.rolling(60).mean()
        dc20 = diff - diff.shift(20)
        if name in ('融资余额', '100-20动量'):
            gate = (dc20 < 0)
        else:
            gate = (dc20 > 0)
        dd = pd.DataFrame({'date': df['交易日期'], 'fwd1': fwd1, 'gate': gate})
        dd = dd[(dd['date'] >= '2021-01-01')].dropna(subset=['fwd1','gate']).reset_index(drop=True)
        nav = (1 + dd['gate'].astype(int) * dd['fwd1']).cumprod()
        can = dd[dd['gate']==True]
        block = dd[dd['gate']==False]
        all_data[name] = {
            'date': dd['date'], 'nav': nav,
            'ret': (nav.iloc[-1]-1)*100, 'hold_rate': len(can)/len(dd)*100,
            'can_mean': can['fwd1'].mean()*100, 'block_mean': block['fwd1'].mean()*100,
            'diff': (can['fwd1'].mean()-block['fwd1'].mean())*100
        }

    # 大盘MA60
    gate_ma60 = close > ma60
    dd = pd.DataFrame({'date': df['交易日期'], 'fwd1': fwd1, 'gate': gate_ma60})
    dd = dd[(dd['date'] >= '2021-01-01')].dropna(subset=['fwd1','gate']).reset_index(drop=True)
    nav = (1 + dd['gate'].astype(int) * dd['fwd1']).cumprod()
    can = dd[dd['gate']==True]; block = dd[dd['gate']==False]
    all_data['大盘MA60'] = {
        'date': dd['date'], 'nav': nav,
        'ret': (nav.iloc[-1]-1)*100, 'hold_rate': len(can)/len(dd)*100,
        'can_mean': can['fwd1'].mean()*100, 'block_mean': block['fwd1'].mean()*100,
        'diff': (can['fwd1'].mean()-block['fwd1'].mean())*100
    }

    # 双重确认
    gate1 = indicators['融资净买入占比'].rolling(20).mean() - indicators['融资净买入占比'].rolling(60).mean()
    gate1_dc = gate1 - gate1.shift(20) > 0
    gate_both = gate1_dc & (close > ma60)
    dd = pd.DataFrame({'date': df['交易日期'], 'fwd1': fwd1, 'gate': gate_both})
    dd = dd[(dd['date'] >= '2021-01-01')].dropna(subset=['fwd1','gate']).reset_index(drop=True)
    nav = (1 + dd['gate'].astype(int) * dd['fwd1']).cumprod()
    can = dd[dd['gate']==True]; block = dd[dd['gate']==False]
    all_data['双重确认'] = {
        'date': dd['date'], 'nav': nav,
        'ret': (nav.iloc[-1]-1)*100, 'hold_rate': len(can)/len(dd)*100,
        'can_mean': can['fwd1'].mean()*100, 'block_mean': block['fwd1'].mean()*100,
        'diff': (can['fwd1'].mean()-block['fwd1'].mean())*100
    }

    # 排序
    order = sorted(all_data.keys(), key=lambda k: all_data[k]['ret'], reverse=True)

    # 颜色
    colors = {
        '换手率(估)': '#27ae60',
        '成交额变化率': '#2ecc71',
        '大盘MA60': '#e74c3c',
        '双重确认': '#c0392b',
        '融资净买入占比': '#3498db',
        '涨停股占比': '#1abc9c',
        '主力净流入占比': '#9b59b6',
        '融资余额': '#e67e22',
        '100-20动量': '#f39c12',
        '一直持有': '#95a5a6',
    }

    # 创建图表
    fig = make_subplots(
        rows=2, cols=1,
        row_heights=[0.65, 0.35],
        vertical_spacing=0.08,
        subplot_titles=('累计净值对比（未来1天收益：close[明天]/close[今天]-1）', '逐年收益对比'),
    )

    # 1. 累计净值曲线
    for name in order:
        d = all_data[name]
        fig.add_trace(
            go.Scatter(
                x=d['date'], y=d['nav'],
                name=f'{name} ({d["ret"]:+.1f}%)',
                line=dict(width=2.5 if name in ('换手率(估)','成交额变化率','大盘MA60','双重确认') else 1.5,
                          color=colors.get(name, '#333')),
                mode='lines',
                hovertemplate=f'<b>{name}</b><br>日期: %{{x|%Y-%m-%d}}<br>净值: %{{y:.3f}}<extra></extra>',
            ),
            row=1, col=1
        )

    fig.add_hline(y=1, line_dash="dash", line_color="black", line_width=1, row=1, col=1)

    # 2. 逐年收益柱状图
    d0['year'] = d0['date'].dt.year
    years = sorted(d0['year'].unique())
    year_names = [str(y) for y in years]

    for name in ['换手率(估)', '成交额变化率', '大盘MA60', '双重确认', '融资净买入占比', '一直持有']:
        d = all_data[name]
        dd = pd.DataFrame({'date': d['date'], 'fwd1': d['date'].map(
            dict(zip(d0['date'], d0['fwd1'])))})
        # 重新算
        if name == '一直持有':
            dd = d0.copy()
        else:
            # 需要重新构建
            pass

    # 简单方法：直接用all_data里的数据算逐年
    year_data = {}
    for name in ['换手率(估)', '成交额变化率', '大盘MA60', '双重确认', '融资净买入占比', '一直持有']:
        d = all_data[name]
        if name == '一直持有':
            dd = d0.copy()
        else:
            # 从nav反推不容易，直接重算
            continue
        dd['year'] = dd['date'].dt.year
        year_data[name] = {}
        for y in years:
            dy = dd[dd['year']==y]
            if len(dy) > 0:
                year_data[name][y] = ((1+dy['fwd1']).prod()-1)*100

    # 用更简单的方法：重新算逐年
    for name in ['换手率(估)', '成交额变化率', '大盘MA60', '双重确认', '融资净买入占比']:
        d = all_data[name]
        # 从date和nav反推fwd1
        nav = d['nav'].values
        dates = d['date']
        fwd = np.diff(nav, prepend=nav[0]) / nav
        dd = pd.DataFrame({'date': dates, 'fwd1': fwd})
        dd['year'] = dd['date'].dt.year
        year_data[name] = {}
        for y in years:
            dy = dd[dd['year']==y]
            if len(dy) > 0:
                year_data[name][y] = ((1+dy['fwd1']).prod()-1)*100

    # 画柱状图
    bar_names = ['换手率(估)', '成交额变化率', '大盘MA60', '双重确认', '融资净买入占比', '一直持有']
    bar_colors = ['#27ae60', '#2ecc71', '#e74c3c', '#c0392b', '#3498db', '#95a5a6']

    for i, name in enumerate(bar_names):
        if name not in year_data:
            continue
        vals = [year_data[name].get(y, 0) for y in years]
        fig.add_trace(
            go.Bar(
                x=[f'{y}' for y in years],
                y=vals,
                name=name,
                marker_color=bar_colors[i],
                hovertemplate=f'<b>{name}</b><br>%{{x}}年: %{{y:+.2f}}%<extra></extra>',
            ),
            row=2, col=1
        )

    # 更新布局
    fig.update_layout(
        title=dict(text='所有指标门控效果对比（未来1天收益）', font=dict(size=18)),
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

    out_html = 'docs/sentiment_timing_study/all_indicators_plotly.html'
    fig.write_html(out_html, include_plotlyjs='cdn')
    print(f'交互式图表已保存: {out_html}')

if __name__ == '__main__':
    main()
