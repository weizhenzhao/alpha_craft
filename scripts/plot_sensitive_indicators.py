#!/usr/bin/env python
"""对比涨停股占比、主力净流入占比、融资净买入占比三个指标在2022年下跌区间的表现。"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from scipy.stats import spearmanr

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
    limit_up = pd.to_numeric(df['涨停股占比'], errors='coerce')
    main_flow = pd.to_numeric(df['主力净流入(亿元)'], errors='coerce') / amt
    fin_net = pd.to_numeric(df.get('融资净买入额(亿元)'), errors='coerce')
    ratio = fin_net / amt
    fwd22 = close.shift(-22) / close - 1

    # 三个指标的 diff 和 dc20
    fin_diff = ratio.rolling(20).mean() - ratio.rolling(60).mean()
    fin_dc20 = fin_diff - fin_diff.shift(20)
    lu_diff = limit_up.rolling(20).mean() - limit_up.rolling(60).mean()
    lu_dc20 = lu_diff - lu_diff.shift(20)
    mf_diff = main_flow.rolling(20).mean() - main_flow.rolling(60).mean()
    mf_dc20 = mf_diff - mf_diff.shift(20)

    d = pd.DataFrame({
        'date': df['交易日期'], 'close': close,
        'fin_dc20': fin_dc20, 'lu_dc20': lu_dc20, 'mf_dc20': mf_dc20,
    })
    d = d[(d['date'] >= '2022-02-01') & (d['date'] <= '2022-04-15')].dropna(
        subset=['fin_dc20','lu_dc20','mf_dc20']).reset_index(drop=True)

    mis_start = pd.Timestamp('2022-02-24')
    mis_end = pd.Timestamp('2022-03-25')

    fig, axes = plt.subplots(4, 1, figsize=(14, 11), sharex=True,
                             gridspec_kw={'height_ratios': [2, 1, 1, 1]})

    # 1. 沪深300 + 误判区间
    ax1 = axes[0]
    ax1.plot(d['date'], d['close'], color='#2c3e50', linewidth=2, label='沪深300')
    ax1.axvspan(mis_start, mis_end, alpha=0.3, color='red',
                label='大盘下跌区间（2022-02-24 ~ 03-25）')
    ax1.set_ylabel('沪深300', fontsize=11)
    ax1.set_title('2022年初下跌区间：三个更灵敏指标的表现对比',
                  fontsize=13, fontweight='bold')
    ax1.legend(loc='upper right', fontsize=9)

    # 2. 融资净买入占比 dc20
    ax2 = axes[1]
    fin_colors = ['#27ae60' if c > 0 else '#e74c3c' for c in d['fin_dc20']]
    ax2.bar(d['date'], d['fin_dc20'], color=fin_colors, alpha=0.7, width=1)
    ax2.axhline(0, color='black', linewidth=0.5)
    ax2.axvspan(mis_start, mis_end, alpha=0.15, color='red')
    ax2.set_ylabel('融资净买入\ndc20', fontsize=10)
    ax2.set_title('融资净买入占比 diff 20日变化：22天都 > 0（100%误判，融资客抄底）', fontsize=10)

    # 3. 涨停股占比 dc20
    ax3 = axes[2]
    lu_colors = ['#27ae60' if c > 0 else '#e74c3c' for c in d['lu_dc20']]
    ax3.bar(d['date'], d['lu_dc20'], color=lu_colors, alpha=0.7, width=1)
    ax3.axhline(0, color='black', linewidth=0.5)
    ax3.axvspan(mis_start, mis_end, alpha=0.15, color='red')
    ax3.set_ylabel('涨停股占比\ndc20', fontsize=10)
    ax3.set_title('涨停股占比 diff 20日变化：22天都 > 0（100%误判，结构性行情）', fontsize=10)

    # 4. 主力净流入占比 dc20
    ax4 = axes[3]
    mf_colors = ['#27ae60' if c > 0 else '#e74c3c' for c in d['mf_dc20']]
    ax4.bar(d['date'], d['mf_dc20'], color=mf_colors, alpha=0.7, width=1)
    ax4.axhline(0, color='black', linewidth=0.5)
    ax4.axvspan(mis_start, mis_end, alpha=0.15, color='red')
    ax4.set_ylabel('主力净流入\ndc20', fontsize=10)
    ax4.set_title('主力净流入占比 diff 20日变化：03-09开始转负（45%误判，更灵敏但噪声多）', fontsize=10)

    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax.xaxis.set_major_locator(mdates.MonthLocator())

    plt.tight_layout()
    out_png = 'docs/sentiment_timing_study/sensitive_indicators_2022.png'
    fig.savefig(out_png, dpi=100, bbox_inches='tight')
    plt.close()
    print(f'图已保存: {out_png}')

    # 整体统计
    print()
    print('=== 整体统计 ===')
    all_d = pd.DataFrame({
        'date': df['交易日期'], 'close': close, 'fwd22': fwd22,
        'fin': ratio, 'lu': limit_up, 'mf': main_flow,
        'fin_dc20': fin_dc20, 'lu_dc20': lu_dc20, 'mf_dc20': mf_dc20,
    }).dropna(subset=['fin_dc20','lu_dc20','mf_dc20','fwd22'])

    print('Spearman 相关性（vs 未来22天收益）:')
    for name, col in [('融资净买入占比', 'fin'), ('涨停股占比', 'lu'), ('主力净流入占比', 'mf')]:
        rho, p = spearmanr(all_d[col], all_d['fwd22'])
        print(f'  {name}: rho={rho:+.4f}, p={p:.4f}')

    print()
    print('diff 20日变化方向法误判率:')
    all_d['ma20_close'] = all_d['close'].rolling(20).mean()
    all_d['close_down'] = all_d['ma20_close'] < all_d['ma20_close'].shift(5)
    for name, col in [('融资净买入占比', 'fin_dc20'), ('涨停股占比', 'lu_dc20'), ('主力净流入占比', 'mf_dc20')]:
        sig = (all_d[col] > 0).astype(int)
        mis = ((sig == 1) & (all_d['close_down'])).sum()
        total_down = all_d['close_down'].sum()
        can = sig.sum()
        print(f'  {name}: 可交易{can}天, 误判{mis}天, 误判率{mis/total_down*100:.1f}%')

    # 生成 HTML 报告
    html = '''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>更灵敏指标分析 - 涨停股占比 vs 主力净流入占比</title>
<style>
body { font-family: -apple-system, "PingFang SC", sans-serif; max-width: 1100px; margin: 20px auto; padding: 0 20px; color: #333; }
h1 { color: #2c3e50; border-bottom: 3px solid #3498db; padding-bottom: 10px; }
h2 { color: #c0392b; margin-top: 30px; }
img { width: 100%; border: 1px solid #ddd; border-radius: 8px; margin: 15px 0; }
table { border-collapse: collapse; width: 100%; margin: 15px 0; }
th, td { border: 1px solid #ddd; padding: 8px 12px; text-align: center; }
th { background: #3498db; color: white; }
tr:nth-child(even) { background: #f9f9f9; }
.note { background: #e8f4f8; border-left: 4px solid #3498db; padding: 12px 16px; margin: 15px 0; border-radius: 4px; }
.warn { background: #fff3cd; border-left: 4px solid #f39c12; padding: 12px 16px; margin: 15px 0; border-radius: 4px; }
.bad { background: #fdecea; border-left: 4px solid #e74c3c; padding: 12px 16px; margin: 15px 0; border-radius: 4px; }
.good { background: #eafaf1; border-left: 4px solid #27ae60; padding: 12px 16px; margin: 15px 0; border-radius: 4px; }
</style>
</head>
<body>
<h1>更灵敏指标分析：涨停股占比 vs 主力净流入占比</h1>

<div class="note">
<b>用户问题</b>：用更灵敏的指标（主力净流入占比、涨停股占比）能否帮助识别 2022-2023 年融资客抄底导致的误判？<br>
<b>结论</b>：两个指标都<b>没有帮助</b>。涨停股占比同样误判（100%），主力净流入占比虽在2022年稍好（45%），但整体相关性几乎为0，误判率更高。
</div>

<img src="sensitive_indicators_2022.png" alt="三指标对比图">

<h2>整体对比</h2>
<table>
<tr><th>指标</th><th>Spearman相关性</th><th>误判率</th><th>2022下跌区间误判</th><th>结论</th></tr>
<tr><td>融资净买入占比</td><td>+0.115</td><td>36.6%</td><td>22天/22天 (100%)</td><td>基准（最好）</td></tr>
<tr class="bad"><td>涨停股占比</td><td>+0.0045</td><td>45.2%</td><td>22天/22天 (100%)</td><td>无预测能力，同样误判</td></tr>
<tr class="bad"><td>主力净流入占比</td><td>+0.0017</td><td>47.7%</td><td>10天/22天 (45%)</td><td>无预测能力，噪声多</td></tr>
</table>

<h2>涨停股占比：为什么同样误判？</h2>
<div class="bad">
2022-02-24 ~ 03-25 大盘下跌14%，但涨停股占比的 diff 也在上升（从 -0.00084 上升到 +0.00233）。<br><br>
<b>原因</b>：这是<b>结构性行情</b>。大盘在跌，但少数股票还在涨停（可能是题材股、妖股）。涨停股占比上升 ≠ 大盘上行。<br>
<b>本质</b>：涨停股占比反映的是<b>市场活跃度</b>，不是大盘方向。熊市里也有妖股涨停。
</div>

<h2>主力净流入占比：更灵敏但噪声多</h2>
<div class="warn">
2022-03-09（大盘跌到4226）主力净流入占比 dc20 开始转负（-0.004271），比融资净买入占比更早识别下跌。<br>
2022-02-24 ~ 03-25 只允许交易 10天/22天（45%），比融资净买入占比的100%好。<br><br>
<b>但是</b>：<br>
1. Spearman 相关性只有 +0.0017（几乎为0），没有预测能力<br>
2. 整体误判率 47.7%（比融资净买入占比的36.6%还差）<br>
3. 太灵敏 → 噪声多 → 经常发出错误信号<br><br>
<b>本质</b>：主力净流入占比是日频数据，波动太大。它能在某些下跌区间更早识别，但其他时间误判太多，整体得不偿失。
</div>

<h2>为什么更灵敏的指标反而更差？</h2>
<div class="note">
<b>灵敏度 vs 准确率的权衡</b>：<br><br>
1. <b>太灵敏</b>（主力净流入、涨停股）：能快速反应，但噪声多，误判多<br>
2. <b>太滞后</b>（融资余额）：稳定，但反应慢，错过拐点<br>
3. <b>适中</b>（融资净买入占比 MA20-MA60）：在灵敏度和稳定之间平衡，整体效果最好<br><br>
<b>结论</b>：融资净买入占比的 diff(MA20-MA60) 20日变化方向法，虽然会在融资客抄底时误判，但整体误判率最低（36.6%），相关性最高（+0.115），是目前最好的单一指标。
</div>

<h2>改进方向</h2>
<div class="good">
既然更灵敏的指标没有帮助，可以考虑：<br><br>
1. <b>加入大盘趋势确认</b>：大盘在 MA60 下方时不允许交易（直接过滤下跌区间）<br>
2. <b>融资净买入 + 大盘MA60 双重确认</b>：融资趋势改善 + 大盘在MA60上方 → 可交易<br>
3. <b>接受这个局限</b>：从回测看（年化+33.8%），融资客抄底的误判代价可以接受
</div>

</body>
</html>'''

    out_html = 'docs/sentiment_timing_study/sensitive_indicators_analysis.html'
    with open(out_html, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f'报告已保存: {out_html}')

if __name__ == '__main__':
    main()
