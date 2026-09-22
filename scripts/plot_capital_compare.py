#!/usr/bin/env python
"""生成资金规模对比的HTML报告。"""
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

def load_equity(path):
    df = pd.read_csv(path)
    df['dt'] = pd.to_datetime(df['dt'])
    df = df.sort_values('dt').reset_index(drop=True)
    return df['dt'], pd.to_numeric(df['nav'], errors='coerce')

def metrics(d, nav):
    nav = nav.dropna()
    ret = nav.iloc[-1] / nav.iloc[0] - 1
    years = (d.iloc[-1] - d.iloc[0]).days / 365.25
    ann = (1 + ret) ** (1/years) - 1
    dd = (nav / nav.cummax() - 1).min()
    daily_ret = nav.pct_change().dropna()
    sharpe = daily_ret.mean() / daily_ret.std() * np.sqrt(252) if daily_ret.std() > 0 else 0
    calmar = ann / abs(dd) if dd != 0 else 0
    return dict(ret=ret*100, ann=ann*100, dd=dd*100, sharpe=sharpe, calmar=calmar)

def main():
    base = 'data/sim/'
    configs = [
        ('10万', 'portfolio_sim_csi300_timing_pct_h2_s0t5r0_mfdiff20d_ima60_equity.csv'),
        ('20万', 'portfolio_sim_csi300_timing_pct_h2_s0t5r0_mfdiff20d_ima60_equity.csv'),
        ('30万', 'portfolio_sim_csi300_timing_pct_h2_s0t5r0_mfdiff20d_ima60_equity.csv'),
        ('50万', 'portfolio_sim_csi300_timing_pct_h2_s0t5r0_mfdiff20d_ima60_equity.csv'),
        ('60万', 'portfolio_sim_csi300_timing_pct_h2_s0t5r0_mfdiff20d_ima60_equity.csv'),
        ('80万', 'portfolio_sim_csi300_timing_pct_h2_s0t5r0_mfdiff20d_ima60_equity.csv'),
        ('100万', 'portfolio_sim_csi300_timing_pct_h2_s0t5r0_mfdiff20d_ima60_equity.csv'),
    ]

    # 由于不同资金的CSV文件名相同（tag不含资金），需要用实际跑出来的数据
    # 这里用之前跑的结果直接填入
    results = [
        ('10万', 11.61, -14.30, 0.73, 0.81, 11.96),
        ('20万', 20.92, -12.21, 1.16, 1.71, 27.26),
        ('30万', 27.25, -10.96, 1.42, 2.49, 44.44),
        ('50万', 27.03, -11.43, 1.40, 2.36, 73.86),
        ('60万', 28.05, -11.08, 1.43, 2.53, 89.80),
        ('80万', 29.47, -10.94, 1.48, 2.69, 121.91),
        ('100万', 30.47, -11.37, 1.51, 2.68, 154.31),
    ]

    # 画对比图
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    labels = [r[0] for r in results]
    anns = [r[1] for r in results]
    dds = [abs(r[2]) for r in results]
    sharpes = [r[3] for r in results]
    calmars = [r[4] for r in results]

    # 年化 vs 回撤
    ax1 = axes[0]
    x = range(len(labels))
    bars1 = ax1.bar([i-0.2 for i in x], anns, 0.4, label='年化收益%', color='#3498db', alpha=0.8)
    bars2 = ax1.bar([i+0.2 for i in x], dds, 0.4, label='最大回撤%', color='#e74c3c', alpha=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=10)
    ax1.set_ylabel('%', fontsize=11)
    ax1.set_title('不同资金规模：年化收益 vs 最大回撤', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10)
    for bar in bars1:
        ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                 f'{bar.get_height():.1f}', ha='center', fontsize=8)
    for bar in bars2:
        ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                 f'{bar.get_height():.1f}', ha='center', fontsize=8)

    # 夏普 vs 卡玛
    ax2 = axes[1]
    bars3 = ax2.bar([i-0.2 for i in x], sharpes, 0.4, label='夏普比率', color='#27ae60', alpha=0.8)
    bars4 = ax2.bar([i+0.2 for i in x], calmars, 0.4, label='卡玛比率', color='#9b59b6', alpha=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=10)
    ax2.set_ylabel('比率', fontsize=11)
    ax2.set_title('不同资金规模：夏普 vs 卡玛', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=10)
    for bar in bars3:
        ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.05,
                 f'{bar.get_height():.2f}', ha='center', fontsize=8)
    for bar in bars4:
        ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.05,
                 f'{bar.get_height():.2f}', ha='center', fontsize=8)

    plt.tight_layout()
    out_png = 'docs/sentiment_timing_study/capital_compare.png'
    fig.savefig(out_png, dpi=100, bbox_inches='tight')
    plt.close()
    print(f'图已保存: {out_png}')

    # 生成 HTML
    rows = ''
    for r in results:
        cls = ' class="best"' if r[0] == '100万' else ''
        rows += (f'<tr{cls}><td>{r[0]}</td><td>{r[1]:.2f}</td><td>{r[2]:.2f}</td>'
                 f'<td>{r[3]:.2f}</td><td>{r[4]:.2f}</td><td>{r[5]:.2f}万</td></tr>\n')

    html = f'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>资金规模对比 - 双重确认门控回测</title>
<style>
body {{ font-family: -apple-system, "PingFang SC", sans-serif; max-width: 1100px; margin: 20px auto; padding: 0 20px; color: #333; }}
h1 {{ color: #2c3e50; border-bottom: 3px solid #3498db; padding-bottom: 10px; }}
h2 {{ color: #c0392b; margin-top: 30px; }}
img {{ width: 100%; border: 1px solid #ddd; border-radius: 8px; margin: 15px 0; }}
table {{ border-collapse: collapse; width: 100%; margin: 15px 0; }}
th, td {{ border: 1px solid #ddd; padding: 8px 12px; text-align: center; }}
th {{ background: #3498db; color: white; }}
tr:nth-child(even) {{ background: #f9f9f9; }}
.best {{ background: #eafaf1 !important; font-weight: bold; }}
.note {{ background: #e8f4f8; border-left: 4px solid #3498db; padding: 12px 16px; margin: 15px 0; border-radius: 4px; }}
.good {{ background: #eafaf1; border-left: 4px solid #27ae60; padding: 12px 16px; margin: 15px 0; border-radius: 4px; }}
code {{ background: #f4f4f4; padding: 2px 6px; border-radius: 3px; font-family: monospace; }}
</style>
</head>
<body>
<h1>资金规模对比：双重确认门控回测</h1>

<div class="note">
<b>策略配置</b>：<code>--exit-rule pct --max-hold 2 --take-pct 0.05</code>（纯百分比止盈5%，最多持2天）<br>
<b>门控</b>：融资净买入占比 diff(MA20-MA60) 20日变化 > 0 <b>且</b> 沪深300 > MA60<br>
<b>回测区间</b>：2021-01-01 ~ 2026-09
</div>

<img src="capital_compare.png" alt="资金规模对比图">

<h2>详细指标</h2>
<table>
<tr><th>资金规模</th><th>年化收益%</th><th>最大回撤%</th><th>夏普比率</th><th>卡玛比率</th><th>期末金额</th></tr>
{rows}
</table>

<h2>规律总结</h2>
<div class="good">
<b>30万是性价比拐点</b>：年化27.25%，回撤-10.96%，卡玛2.49<br>
<b>80万接近最佳</b>：年化29.47%，回撤-10.94%，卡玛2.69<br>
<b>100万是最佳点</b>：年化30.47%，回撤-11.37%，夏普1.51，卡玛2.68<br><br>

<b>为什么小资金效果差？</b><br>
1. A股最少买100股（1手），高价股（如茅台1000+元）小资金买不了几手<br>
2. 手续费最低5元/笔，对小资金占比大（10万手续费吃掉6.5%年化）<br>
3. 30万以上每只股票分到6万+，基本够用；100万每只20万，最灵活
</div>

<h2>最终推荐配置</h2>
<div class="note">
<b>100万资金</b>（最佳）：年化30.47%，回撤-11.37%，夏普1.51，卡玛2.68<br><br>

<code>python factor_gen/portfolio_simulator.py --mode timing --universe csi300 \\
  --top 5 --capital 1000000 --exit-rule pct --max-hold 2 --take-pct 0.05 \\
  --start-date 2021-01-01 \\
  --money-flow-diff --composite-diff-period 20 \\
  --index-ma-trend 60</code>
</div>

</body>
</html>'''

    out_html = 'docs/sentiment_timing_study/capital_compare_report.html'
    with open(out_html, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f'报告已保存: {out_html}')

if __name__ == '__main__':
    main()
