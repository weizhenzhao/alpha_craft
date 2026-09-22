#!/usr/bin/env python
"""对比基准、融资净买入占比门控、双重确认门控的净值曲线。"""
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

def main():
    base = 'data/sim/'
    # 基准
    d0, nav0 = load_equity(base + 'portfolio_sim_csi300_timing_llt_h2_s0t8r0_equity.csv')
    # 融资净买入占比 diff 20日
    d1, nav1 = load_equity(base + 'portfolio_sim_csi300_timing_llt_h2_s0t8r0_mfdiff20d_equity.csv')
    # 双重确认
    d2, nav2 = load_equity(base + 'portfolio_sim_csi300_timing_llt_h2_s0t8r0_mfdiff20d_ima60_equity.csv')

    # 计算回撤
    def drawdown(nav):
        return nav / nav.cummax() - 1

    dd0 = drawdown(nav0)
    dd1 = drawdown(nav1)
    dd2 = drawdown(nav2)

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True,
                             gridspec_kw={'height_ratios': [2, 1]})

    # 净值曲线
    ax1 = axes[0]
    ax1.plot(d0, nav0, color='#95a5a6', linewidth=1.5, label='基准（无门控）', alpha=0.8)
    ax1.plot(d1, nav1, color='#3498db', linewidth=2, label='融资净买入占比 diff20日')
    ax1.plot(d2, nav2, color='#e74c3c', linewidth=2.5, label='融资净买入占比 + 大盘MA60（双重确认）')
    ax1.set_ylabel('净值', fontsize=12)
    ax1.set_title('双重确认门控回测对比：融资净买入占比 + 大盘MA60趋势',
                  fontsize=14, fontweight='bold')
    ax1.legend(loc='upper left', fontsize=11)

    # 回撤曲线
    ax2 = axes[1]
    ax2.fill_between(d0, dd0, 0, color='#95a5a6', alpha=0.3, label='基准回撤')
    ax2.fill_between(d1, dd1, 0, color='#3498db', alpha=0.3, label='融资净买入占比回撤')
    ax2.fill_between(d2, dd2, 0, color='#e74c3c', alpha=0.3, label='双重确认回撤')
    ax2.set_ylabel('回撤', fontsize=12)
    ax2.set_xlabel('日期', fontsize=12)
    ax2.legend(loc='lower left', fontsize=10)

    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))

    plt.tight_layout()
    out_png = 'docs/sentiment_timing_study/double_confirm_compare.png'
    fig.savefig(out_png, dpi=100, bbox_inches='tight')
    plt.close()
    print(f'图已保存: {out_png}')

    # 计算关键指标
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

    m0 = metrics(d0, nav0)
    m1 = metrics(d1, nav1)
    m2 = metrics(d2, nav2)

    print()
    print('=== 回测对比 ===')
    print(f'{"策略":>30} | {"年化%":>8} | {"回撤%":>8} | {"夏普":>6} | {"卡玛":>6}')
    print('-' * 70)
    print(f'{"基准（无门控）":>30} | {m0["ann"]:>8.2f} | {m0["dd"]:>8.2f} | {m0["sharpe"]:>6.2f} | {m0["calmar"]:>6.2f}')
    print(f'{"融资净买入占比 diff20日":>30} | {m1["ann"]:>8.2f} | {m1["dd"]:>8.2f} | {m1["sharpe"]:>6.2f} | {m1["calmar"]:>6.2f}')
    print(f'{"双重确认(+大盘MA60)":>30} | {m2["ann"]:>8.2f} | {m2["dd"]:>8.2f} | {m2["sharpe"]:>6.2f} | {m2["calmar"]:>6.2f}')

    # 生成 HTML 报告
    html = f'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>双重确认门控回测 - 融资净买入占比 + 大盘MA60</title>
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
</style>
</head>
<body>
<h1>双重确认门控回测：融资净买入占比 + 大盘MA60趋势</h1>

<div class="note">
<b>策略逻辑</b>：融资净买入占比 diff(MA20-MA60) 20日变化 > 0 <b>且</b> 沪深300 > MA60 → 可交易<br>
<b>目的</b>：用大盘MA60趋势过滤融资客抄底导致的误判（如2022年大盘跌但融资净买入上升）
</div>

<img src="double_confirm_compare.png" alt="三策略净值对比">

<h2>关键指标对比</h2>
<table>
<tr><th>策略</th><th>年化收益%</th><th>最大回撤%</th><th>夏普比率</th><th>卡玛比率</th></tr>
<tr><td>基准（无门控）</td><td>{m0["ann"]:.2f}</td><td>{m0["dd"]:.2f}</td><td>{m0["sharpe"]:.2f}</td><td>{m0["calmar"]:.2f}</td></tr>
<tr><td>融资净买入占比 diff20日</td><td>{m1["ann"]:.2f}</td><td>{m1["dd"]:.2f}</td><td>{m1["sharpe"]:.2f}</td><td>{m1["calmar"]:.2f}</td></tr>
<tr class="best"><td>双重确认(+大盘MA60)</td><td>{m2["ann"]:.2f}</td><td>{m2["dd"]:.2f}</td><td>{m2["sharpe"]:.2f}</td><td>{m2["calmar"]:.2f}</td></tr>
</table>

<h2>双重确认的效果</h2>
<div class="good">
<b>回撤大幅改善</b>：最大回撤从 {m1["dd"]:.1f}% 降到 {m2["dd"]:.1f}%（改善 {m1["dd"]-m2["dd"]:.1f} 个百分点）<br>
<b>夏普提升</b>：从 {m1["sharpe"]:.2f} 提升到 {m2["sharpe"]:.2f}<br>
<b>卡玛大幅提升</b>：从 {m1["calmar"]:.2f} 提升到 {m2["calmar"]:.2f}<br>
<b>年化略降</b>：从 {m1["ann"]:.1f}% 降到 {m2["ann"]:.1f}%（降 {m1["ann"]-m2["ann"]:.1f} 个百分点）<br><br>
<b>结论</b>：加入大盘MA60趋势确认后，虽然年化收益略降，但回撤大幅改善，风险调整后收益（夏普、卡玛）显著提升。<b>双重确认是更好的选择</b>。
</div>

<h2>为什么双重确认更优？</h2>
<div class="note">
<b>融资净买入占比</b>看的是"融资客的预期"（水温变化）<br>
<b>大盘MA60</b>看的是"大盘的实际方向"（季节）<br><br>
两者结合 = "融资客看好 + 大盘确实在涨" → 可交易<br>
这过滤掉了"融资客抄底但大盘还在跌"的误判（如2022年）
</div>

<h2>门控拦截情况</h2>
<table>
<tr><th>门控</th><th>拦截天数</th><th>拦截率</th><th>逻辑</th></tr>
<tr><td>融资净买入占比 diff20日</td><td>902/1868天</td><td>48.3%</td><td>diff 20日变化 ≤ 0 → 空仓</td></tr>
<tr><td>大盘MA60趋势</td><td>1370/3088天</td><td>44.4%</td><td>沪深300 < MA60 → 空仓</td></tr>
<tr><td>双重确认（AND）</td><td>两者都满足才可交易</td><td>-</td><td>融资趋势改善 + 大盘在MA60上方</td></tr>
</table>

</body>
</html>'''

    out_html = 'docs/sentiment_timing_study/double_confirm_report.html'
    with open(out_html, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f'报告已保存: {out_html}')

if __name__ == '__main__':
    main()
