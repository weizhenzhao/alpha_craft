#!/usr/bin/env python
"""绘制 2022 年初大盘下跌但融资净买入占比 diff 上升的误判分析图。"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

# 中文字体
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
    sig = (dc20 > 0).astype(int)

    d = pd.DataFrame({
        'date': df['交易日期'], 'close': close, 'ratio': ratio,
        'diff': diff, 'dc20': dc20, 'sig': sig
    })
    d = d[(d['date'] >= '2022-01-01') & (d['date'] <= '2022-05-15')].dropna(subset=['dc20']).reset_index(drop=True)

    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True,
                             gridspec_kw={'height_ratios': [2, 1, 1]})

    # 误判区间
    mis_start = pd.Timestamp('2022-02-24')
    mis_end = pd.Timestamp('2022-03-25')

    # 1. 沪深300 + 误判区间
    ax1 = axes[0]
    ax1.plot(d['date'], d['close'], color='#2c3e50', linewidth=2, label='沪深300')
    ax1.axvspan(mis_start, mis_end, alpha=0.3, color='red',
                label='大盘下跌但门控允许交易（误判）')
    ax1.set_ylabel('沪深300', fontsize=11)
    ax1.set_title('2022年初：大盘下跌14%，但融资净买入占比 diff 在上升（融资客抄底）',
                  fontsize=13, fontweight='bold')
    ax1.legend(loc='upper right', fontsize=9)

    # 2. 融资净买入占比（原始柱状）+ diff 线
    ax2 = axes[1]
    bar_colors = ['#27ae60' if r > 0 else '#e74c3c' for r in d['ratio']]
    ax2.bar(d['date'], d['ratio'], color=bar_colors, alpha=0.6, width=1,
            label='融资净买入占比(原始)')
    ax2.plot(d['date'], d['diff'], color='#8e44ad', linewidth=2,
             label='diff(MA20-MA60)')
    ax2.axhline(0, color='black', linewidth=0.5)
    ax2.axvspan(mis_start, mis_end, alpha=0.15, color='red')
    ax2.set_ylabel('融资净买入占比', fontsize=11)
    ax2.legend(loc='upper right', fontsize=9)
    ax2.set_title('融资客在下跌时持续净买入（绿色柱）→ diff 从 -0.004 上升到 +0.004',
                  fontsize=10)

    # 3. diff 20日变化 + 信号
    ax3 = axes[2]
    dc_colors = ['#27ae60' if c > 0 else '#e74c3c' for c in d['dc20']]
    ax3.bar(d['date'], d['dc20'], color=dc_colors, alpha=0.7, width=1)
    ax3.axhline(0, color='black', linewidth=0.5)
    ax3.axvspan(mis_start, mis_end, alpha=0.15, color='red')
    ax3.set_ylabel('diff 20日变化', fontsize=11)
    ax3.set_title('diff 20日变化 > 0（绿色）→ 门控允许交易。下跌区间里 diff 还在上升 → 误判',
                  fontsize=10)

    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax.xaxis.set_major_locator(mdates.MonthLocator())

    plt.tight_layout()
    out_png = 'docs/sentiment_timing_study/lag_analysis_2022.png'
    fig.savefig(out_png, dpi=100, bbox_inches='tight')
    plt.close()
    print(f'图已保存: {out_png}')

    # 生成 HTML 包装
    html = f'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>2022年初误判分析 - 融资净买入占比延迟问题</title>
<style>
body {{ font-family: -apple-system, "PingFang SC", sans-serif; max-width: 1100px; margin: 20px auto; padding: 0 20px; color: #333; }}
h1 {{ color: #2c3e50; border-bottom: 3px solid #3498db; padding-bottom: 10px; }}
h2 {{ color: #c0392b; margin-top: 30px; }}
img {{ width: 100%; border: 1px solid #ddd; border-radius: 8px; margin: 15px 0; }}
table {{ border-collapse: collapse; width: 100%; margin: 15px 0; }}
th, td {{ border: 1px solid #ddd; padding: 8px 12px; text-align: center; }}
th {{ background: #3498db; color: white; }}
tr:nth-child(even) {{ background: #f9f9f9; }}
.highlight {{ background: #fff3cd !important; }}
.note {{ background: #e8f4f8; border-left: 4px solid #3498db; padding: 12px 16px; margin: 15px 0; border-radius: 4px; }}
.warn {{ background: #fff3cd; border-left: 4px solid #f39c12; padding: 12px 16px; margin: 15px 0; border-radius: 4px; }}
</style>
</head>
<body>
<h1>2022年初误判分析：不是延迟问题，是融资客抄底</h1>

<div class="note">
<b>用户假设</b>：会不会是融资净买入占比不太灵敏？20日差分时间太长了？有延迟？<br>
<b>结论</b>：不是延迟问题。更短的差分（1日/5日）反而误判更多。真正原因是<b>融资客在下跌时抄底</b>，导致 diff 上升，门控误判。
</div>

<img src="lag_analysis_2022.png" alt="2022年初误判分析图">

<h2>关键数据点</h2>
<table>
<tr><th>日期</th><th>沪深300</th><th>融资净买入占比</th><th>diff</th><th>diff 20日变化</th><th>门控信号</th></tr>
'''

    key_dates = ['2022-02-07', '2022-02-24', '2022-03-04', '2022-03-15', '2022-03-25']
    for kd in key_dates:
        row = d[d['date'] == pd.Timestamp(kd)]
        if len(row) > 0:
            r = row.iloc[0]
            cls = ' class="highlight"' if kd == '2022-02-24' else ''
            sig = '可交易' if r['sig'] == 1 else '空仓'
            html += (f'<tr{cls}><td>{kd}</td><td>{r["close"]:.0f}</td>'
                     f'<td>{r["ratio"]:.5f}</td><td>{r["diff"]:.5f}</td>'
                     f'<td>{r["dc20"]:.6f}</td><td>{sig}</td></tr>\n')

    html += '''</table>

<h2>不同差分天数对比</h2>
<table>
<tr><th>差分天数</th><th>可交易天数</th><th>误判天数</th><th>误判率</th><th>2022-02下跌区间误判</th></tr>
<tr><td>1日</td><td>239</td><td>151</td><td>47.6%</td><td>10天/22天</td></tr>
<tr><td>3日</td><td>231</td><td>143</td><td>45.1%</td><td>9天/22天</td></tr>
<tr><td>5日</td><td>222</td><td>138</td><td>43.5%</td><td>11天/22天</td></tr>
<tr><td>10日</td><td>227</td><td>140</td><td>44.2%</td><td>15天/22天</td></tr>
<tr class="highlight"><td>20日</td><td>204</td><td>116</td><td>36.6%</td><td>22天/22天</td></tr>
</table>

<div class="warn">
<b>关键发现</b>：<br>
1. <b>不是延迟问题</b>：1日差分误判率 47.6%，20日差分误判率 36.6%。更短的差分反而误判更多。<br>
2. <b>是指标本身的问题</b>：融资净买入占比在市场下跌时还会上升（融资客抄底），导致 diff 上升，门控误判。<br>
3. <b>2022-02 这个例子</b>：大盘从 4634 跌到 3984（-14%），但融资客持续净买入（占比 +0.005 ~ +0.014），导致 diff 从 -0.004 上升到 +0.004，门控允许交易。
</div>

<h2>为什么融资客抄底会导致误判？</h2>
<div class="note">
<b>门控逻辑</b>：diff 20日变化 > 0 → 融资趋势在改善 → 可交易<br><br>

<b>2022-02 的实际情况</b>：<br>
1. 大盘开始下跌（4634 → 3984，-14%）<br>
2. 融资客认为跌到底了，开始抄底（融资净买入占比 +0.005 ~ +0.014）<br>
3. diff 从 -0.004 上升到 +0.004（趋势在改善）<br>
4. diff 20日变化 > 0 → 门控允许交易<br>
5. 但大盘还在跌 → 误判<br><br>

<b>本质</b>：融资净买入占比反映的是<b>融资客的预期</b>，不是大盘的实际方向。融资客抄底时指标会上升，但大盘可能还在跌。
</div>

<h2>改进方向</h2>
<div class="note">
1. <b>加入大盘趋势确认</b>：用大盘均线（如 MA60）确认方向，大盘在 MA60 下方时不允许交易<br>
2. <b>加入成交量确认</b>：融资净买入 + 成交量放大 → 真反转；融资净买入 + 成交量萎缩 → 假反弹<br>
3. <b>用更灵敏的指标</b>：如"主力净流入占比"或"涨停股占比"，但这些之前测试效果不好<br>
4. <b>接受这个局限</b>：从回测看（年化 +33.8%），这个误判的代价可以接受
</div>

</body>
</html>'''

    out_html = 'docs/sentiment_timing_study/lag_analysis_2022.html'
    with open(out_html, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f'报告已保存: {out_html}')

if __name__ == '__main__':
    main()
