#!/usr/bin/env python
"""读 backtest_data.json，生成交互式 HTML 报告。"""
import os, json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JSON_PATH = os.path.join(ROOT, "docs", "sentiment_timing_study", "backtest_data.json")
HTML_OUT = os.path.join(ROOT, "docs", "sentiment_timing_study", "backtest_report.html")

with open(JSON_PATH, encoding="utf-8") as f:
    data = json.load(f)

# 生成净值曲线 traces
nav_traces = []
dd_traces = []
for r in data:
    nav_traces.append({
        "x": r["dates"], "y": r["nav"], "name": r["name"],
        "type": "scatter", "mode": "lines",
    })
    dd_traces.append({
        "x": r["dates"], "y": r["dd"], "name": r["name"],
        "type": "scatter", "mode": "lines", "fill": "tozeroy",
    })

# 指标表行
rows_html = ""
for r in data:
    dd_c = "#c0392b" if r["max_drawdown"] < -20 else "#e67e22" if r["max_drawdown"] < -10 else "#27ae60"
    bold = "bold" if r["name"] != "基线（无门控）" else "normal"
    rows_html += f"<tr style='font-weight:{bold}'>"
    rows_html += f"<td>{r['name']}</td>"
    rows_html += f"<td>{r['final_nav']:.4f}</td>"
    rows_html += f"<td>{r['annualized']:.2f}%</td>"
    rows_html += f"<td style='color:{dd_c};font-weight:bold'>{r['max_drawdown']:.2f}%</td>"
    rows_html += f"<td>{r['sharpe']:.4f}</td>"
    rows_html += f"<td>{r['calmar']:.4f}</td>"
    rows_html += f"<td>{r['peak_date']}<br>→ {r['trough_date']}</td>"
    rows_html += "</tr>\n"

traces_json = json.dumps(nav_traces, ensure_ascii=False)
dd_traces_json = json.dumps(dd_traces, ensure_ascii=False)

html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>回测结果报告</title>
<script src="plotly.min.js"></script>
<style>
body {{ font-family: -apple-system,"PingFang SC","Microsoft YaHei",sans-serif;
       max-width:1200px; margin:0 auto; padding:20px; background:#f5f6fa; }}
h1 {{ color:#2c3e50; border-bottom:3px solid #3498db; padding-bottom:10px; }}
h2 {{ color:#2c3e50; margin-top:30px; }}
table {{ border-collapse:collapse; width:100%; margin:15px 0; background:#fff; }}
th,td {{ border:1px solid #ddd; padding:8px; text-align:center; font-size:13px; }}
th {{ background:#2c3e50; color:#fff; }}
tr:nth-child(even) {{ background:#f8f8f8; }}
.info {{ background:#e8f4fd; border-left:4px solid #3498db; padding:12px; margin:15px 0; border-radius:4px; }}
.chart {{ background:#fff; border-radius:8px; padding:10px; margin:15px 0; box-shadow:0 2px 4px rgba(0,0,0,.1); }}
</style>
</head>
<body>
<h1>📊 回测结果报告 - 沪深300 情绪门控</h1>
<div class="info">
<b>策略参数：</b> 沪深300，max_hold=2，止盈8%，无止损，已启用涨停检查<br>
<b>回测区间：</b> 2025-01-02 ~ 2026-09-11<br>
<b>说明：</b> 鼠标移到曲线上可看具体数值，可缩放，可点击图例切换显示
</div>

<h2>关键指标对比</h2>
<table>
<tr><th>策略</th><th>期末净值</th><th>年化收益</th><th>最大回撤</th><th>夏普</th><th>卡玛</th><th>回撤区间</th></tr>
{rows_html}
</table>
<div class="info">
<span style="color:#27ae60">绿色回撤</span> &lt; 10%（稳健）｜
<span style="color:#e67e22">橙色回撤</span> 10~20%（中等）｜
<span style="color:#c0392b">红色回撤</span> &gt; 20%（风险大）<br>
夏普 &gt; 1.0 为好，卡玛 &gt; 1.0 为好
</div>

<h2>净值曲线对比</h2>
<div class="chart" id="nav_chart" style="height:450px;"></div>

<h2>回撤曲线对比</h2>
<div class="chart" id="dd_chart" style="height:350px;"></div>

<h2>门控逻辑说明</h2>
<div class="info">
<b>4 指标组合门控</b>（comp or）：4 个哨兵任一报警就禁止开仓<br>
<table style="width:100%">
<tr><th>哨兵</th><th>指标</th><th>方法</th><th>方向</th><th>触发条件</th><th>Spearman</th></tr>
<tr><td>1号</td><td>融资余额</td><td>均线法(MA20-MA60)</td><td>负相关</td><td>分位≥80%</td><td>-0.144</td></tr>
<tr><td>2号</td><td>100-20动量</td><td>均线法(MA20-MA60)</td><td>负相关</td><td>分位≥80%</td><td>-0.116</td></tr>
<tr><td>3号</td><td>融资净买入占比</td><td>均线法(MA20-MA60)</td><td>正相关</td><td>分位≤25%</td><td>+0.115</td></tr>
<tr><td>4号</td><td>换手率(估)</td><td>分位数法</td><td>正相关</td><td>分位≤25%</td><td>+0.100</td></tr>
</table>
</div>

<h2>🏆 全部指标有效性排名（含融券新指标）</h2>
<div class="info">
按 |Spearman| 从大到小排序。绿色 = 有效（|ρ|>0.10），灰色 = 无效。<br>
<b>融券余量均线法 Spearman=0.175 是最强指标！</b>（做空存量趋势上行→未来收益好）
</div>
<table>
<tr><th>排名</th><th>指标</th><th>方法</th><th>Spearman</th><th>方向</th><th>有效性</th></tr>
<tr style="font-weight:bold;color:#27ae60"><td>1</td><td>融券余量</td><td>均线法</td><td>+0.175</td><td>正相关（趋势高→未来好）</td><td>★最强</td></tr>
<tr style="color:#27ae60"><td>2</td><td>融资余额</td><td>均线法</td><td>-0.144</td><td>负相关（高位→未来差）</td><td>★有效</td></tr>
<tr style="color:#27ae60"><td>3</td><td>100-20动量</td><td>均线法</td><td>-0.116</td><td>负相关（高位→未来差）</td><td>★有效</td></tr>
<tr style="color:#27ae60"><td>4</td><td>融资净买入占比</td><td>均线法</td><td>+0.115</td><td>正相关（趋势高→未来好）</td><td>★有效（门控在用）</td></tr>
<tr style="color:#27ae60"><td>5</td><td>换手率(估)</td><td>分位数法</td><td>+0.100</td><td>正相关（位置高→未来好）</td><td>★有效（门控在用）</td></tr>
<tr style="color:#888"><td>6</td><td>主力净流入占比</td><td>均线法</td><td>+0.055</td><td>弱正相关</td><td>弱</td></tr>
<tr style="color:#888"><td>7</td><td>融资余额</td><td>分位数法</td><td>+0.043</td><td>弱</td><td>弱</td></tr>
<tr style="color:#888"><td>8</td><td>换手率(估)</td><td>均线法</td><td>-0.041</td><td>弱</td><td>弱</td></tr>
<tr style="color:#888"><td>9</td><td>100-20动量</td><td>分位数法</td><td>-0.068</td><td>弱负相关</td><td>弱</td></tr>
<tr style="color:#888"><td>10</td><td>融券余量</td><td>分位数法</td><td>-0.029</td><td>弱</td><td>弱</td></tr>
<tr style="color:#888"><td>11</td><td>创一年新高占比</td><td>分位数法</td><td>-0.030</td><td>弱</td><td>弱</td></tr>
<tr style="color:#888"><td>12</td><td>融资净买入占比</td><td>分位数法</td><td>-0.031</td><td>弱</td><td>弱</td></tr>
<tr style="color:#888"><td>13</td><td>融资买入占比</td><td>分位数法</td><td>+0.019</td><td>弱</td><td>弱</td></tr>
<tr style="color:#888"><td>14</td><td>主力净流入占比</td><td>分位数法</td><td>+0.015</td><td>无</td><td>无效</td></tr>
<tr style="color:#888"><td>15</td><td>涨停股占比</td><td>均线法</td><td>+0.014</td><td>无</td><td>无效</td></tr>
<tr style="color:#888"><td>16</td><td>融券净卖出量</td><td>分位数法</td><td>+0.013</td><td>无</td><td>无效</td></tr>
<tr style="color:#888"><td>17</td><td>融券净卖出量</td><td>均线法</td><td>+0.008</td><td>无</td><td>无效</td></tr>
<tr style="color:#888"><td>18</td><td>涨停股占比</td><td>分位数法</td><td>+0.025</td><td>无</td><td>无效</td></tr>
<tr style="color:#888"><td>19</td><td>创一年新高占比</td><td>均线法</td><td>-0.020</td><td>无</td><td>无效</td></tr>
<tr style="color:#888"><td>20</td><td>融资买入占比</td><td>均线法</td><td>-0.014</td><td>无</td><td>无效</td></tr>
</table>

<h2>⚠️ 融券余量门控实测结论（Spearman 最高但拦不住大跌）</h2>
<div class="info" style="border-left-color:#c0392b">
<b>结论：融券余量均线法 Spearman=0.175 虽是全部指标最高，但不适合做短期择时门控。</b><br><br>
<b>原因：存量指标在牛市里长期高位，从不触发低位减仓。</b><br>
- 2025-2026 年融券余量 diff 分位一直在 0.45~1.0（均值 0.69），最低 0.45<br>
- 阈值 0.15 时 2025 年后 <b>0 天拦截</b>，回测结果与基线完全相同<br>
- 拦截的 70 天全在 2023-07~2024-04（熊市做空存量下行期）<br><br>
<b>2026-07 大跌时融券余量趋势不降反升：</b>
<table>
<tr><th>日期</th><th>diff 分位</th></tr>
<tr><td>2026-07-01</td><td>0.799</td></tr>
<tr><td>2026-07-07</td><td>0.833</td></tr>
<tr><td>2026-07-10</td><td>0.841</td></tr>
<tr><td>2026-07-15</td><td>0.863</td></tr>
</table>
做空的人在大跌时还在加仓（趋势继续上行），所以"趋势下行→减仓"的门控逻辑从不触发。<br><br>
<b>根本矛盾：</b>Spearman 正相关说的是"做空存量长期上行 = 牛市特征 = 未来 22 天收益好"，<br>
但门控需要的是"明天会不会跌"——22 天后反弹不代表明天不跌。<br>
融券余量是慢变量（均线法），反映长期做空趋势，不是短期市场风险。<br><br>
<b>对比融资：</b>融资净买入占比是流量指标，大跌时精准归零（融资客恐慌净卖出），能拦住大跌；<br>
融券余量是存量指标，大跌时趋势继续上行（做空的人加仓），拦不住大跌。
</div>

<h2>🔍 深度拆解：为什么 Spearman=0.175 这么高？（虚假相关）</h2>
<div class="info" style="border-left-color:#8e44ad">
<b>结论：全样本 Spearman=0.175 主要由 2024-07 政策断点驱动，分段后不显著。</b><br><br>
<b>分段 Spearman 检验：</b>
<table>
<tr><th>区间</th><th>样本数</th><th>Spearman</th><th>p 值</th><th>显著？</th></tr>
<tr><td>全样本 2019-2026</td><td>988</td><td>+0.178</td><td>0.000</td><td>★显著</td></tr>
<tr style="color:#c0392b"><td>政策前 2019-2024.07</td><td>480</td><td>+0.083</td><td>0.070</td><td>✗不显著</td></tr>
<tr style="color:#c0392b"><td>政策后 2024.07-2026</td><td>508</td><td>+0.074</td><td>0.095</td><td>✗不显著</td></tr>
<tr style="color:#27ae60"><td>仅 2022-2023（政策前熊市）</td><td>356</td><td>+0.323</td><td>0.000</td><td>★显著（真实）</td></tr>
<tr><td>仅 2025-2026（政策后）</td><td>390</td><td>+0.113</td><td>0.025</td><td>弱显著</td></tr>
</table>
<b>关键：政策前、政策后单独看 Spearman 都不显著（p>0.05），全样本的 0.178 是跨断点拼接造成的虚假相关。</b><br><br>
<b>2024-07 政策断点：融券余量断崖式下跌</b>
<table>
<tr><th>日期</th><th>融券余量(万股)</th><th>事件</th></tr>
<tr><td>2024-06-28</td><td>41,852</td><td>政策前</td></tr>
<tr style="color:#c0392b"><td>2024-07-10</td><td>45,896</td><td>证监会暂停转融券（7/11起实施）</td></tr>
<tr><td>2024-07-31</td><td>33,515</td><td>开始下降</td></tr>
<tr><td>2024-12-31</td><td>15,060</td><td>跌至低位</td></tr>
<tr><td>2025-06-30</td><td>14,833</td><td>低位徘徊</td></tr>
<tr><td>2026-09-11</td><td>64,371</td><td>回升超过政策前</td></tr>
</table>
<b>虚假相关的机制：</b><br>
1. 政策前（2019-2024.07）：融券余量在 4-15 万股高位波动 → 对应熊市（未来收益差）<br>
2. 政策后（2024.07-2026）：融券余量先暴跌到 1.5 万股再回升 → 对应牛市（未来收益好）<br>
3. 跨断点拼接："高位+熊市" vs "低位回升+牛市" → 伪正相关<br><br>
<b>唯一真实的正相关：2022-2023 熊市（Spearman=+0.323）</b><br>
熊市里融券余量趋势上行 = 做空的人加仓 = 市场可能见底反弹（轧空逻辑），这是合理的。<br>
但这个逻辑在牛市里不适用——牛市里做空的人加仓不代表见底。
</div>

<h2>📈 成交量趋势分析（新增成交额指标）</h2>
<div class="info" style="border-left-color:#2980b9">
<b>问题：大盘是否应加入成交量趋势？</b><br>
<b>新增指标：</b> 成交额(亿元) 和 成交额变化率(量比=当日/60日均值-1)<br><br>
<b>全样本 Spearman 对比：</b>
<table>
<tr><th>指标</th><th>方法</th><th>Spearman</th><th>方向</th></tr>
<tr style="color:#27ae60"><td>成交额变化率(量比)</td><td>分位数法</td><td>+0.117</td><td>正相关（放量→未来好）</td></tr>
<tr><td>换手率(估)</td><td>分位数法</td><td>+0.100</td><td>正相关（门控在用）</td></tr>
<tr><td>成交额</td><td>分位数法</td><td>+0.090</td><td>正相关</td></tr>
<tr style="color:#888"><td>成交额</td><td>均线法</td><td>-0.037</td><td>弱</td></tr>
<tr style="color:#888"><td>成交额变化率(量比)</td><td>均线法</td><td>-0.036</td><td>弱</td></tr>
<tr style="color:#888"><td>换手率(估)</td><td>均线法</td><td>-0.041</td><td>弱</td></tr>
</table>
<b>⚠️ 但分段检验暴露了严重问题：换手率方向反转！</b>
<table>
<tr><th>区间</th><th>成交额变化率(量比)分位</th><th>换手率(估)分位</th></tr>
<tr><td>全样本 2019-2026</td><td>+0.117 (p=0.000) ★</td><td>+0.097 (p=0.002) ★</td></tr>
<tr><td>政策前 2019-2024.07</td><td>+0.149 (p=0.001) ★</td><td>+0.120 (p=0.005) ★</td></tr>
<tr style="color:#c0392b"><td>政策后 2024.07-2026</td><td>+0.060 (p=0.176) ✗</td><td><b>-0.134 (p=0.002) 方向反转!</b></td></tr>
<tr style="color:#c0392b"><td>仅 2025-2026</td><td>+0.019 (p=0.703) ✗</td><td><b>-0.259 (p=0.000) 强反转!</b></td></tr>
</table>
<b>关键发现：</b><br>
1. <b>换手率政策后方向反转</b>：政策前 +0.120（正相关），政策后 -0.134（负相关），2025-2026 达 -0.259<br>
2. <b>成交额变化率方向稳定</b>：政策前 +0.149，政策后 +0.060（不显著但方向没反）<br>
3. <b>换手率比成交额变化率不稳定</b>——换手率受总市值变化影响，政策后市场扩容导致换手率口径偏移<br><br>
<b>2026-07 大跌时换手率分位极高（放量下跌）：</b>
<table>
<tr><th>日期</th><th>换手率分位</th><th>成交额量比分位</th></tr>
<tr><td>2026-07-01</td><td>0.998</td><td>0.881</td></tr>
<tr><td>2026-07-07</td><td>0.938</td><td>0.473</td></tr>
<tr><td>2026-07-10</td><td>0.996</td><td>0.815</td></tr>
<tr><td>2026-07-15</td><td>0.964</td><td>0.573</td></tr>
</table>
大跌时换手率分位 93~99.8%（极高），但门控逻辑是"分位≤25% 减仓"（低位减仓），<b>大跌时分位在 98% 根本不触发！</b><br>
如果改成"高位减仓"（分位≥80% 减仓），可能能拦住 2026-07 大跌。<br><br>
<b>结论：</b><br>
- 成交额变化率(量比)分位数法 Spearman=+0.117（全样本最高之一），方向比换手率稳定<br>
- 但政策后不显著（+0.060），且大跌时分位波动大（0.47~0.88），不如融资净买入占比精准<br>
- <b>换手率有方向反转风险</b>，门控里"低位减仓"逻辑在 2025-2026 年失效<br>
- <b>建议：可考虑把换手率门控改成"高位减仓"逻辑试试，或用成交额变化率替代换手率</b>
</div>

<h2>📊 个股层面 IC 分析（4 指标能否选股？）</h2>
<div class="info" style="border-left-color:#2c3e50">
<b>问题：融资余额/100-20动量/融资净买入占比/换手率(估) 在大盘层面有效，能否用于个股选股？</b><br>
<b>方法：</b> IC = 每天所有股票的指标值与未来22天收益的截面 Spearman 相关。<br>
<b>有效标准：</b> |IC| > 0.03 且 |ICIR| > 0.3<br><br>
<b>结果：4 个指标全部无效，不能用于个股选股。</b>
<table>
<tr><th>指标</th><th>IC 均值</th><th>ICIR</th><th>IC 胜率</th><th>有效？</th></tr>
<tr style="color:#c0392b"><td>融资余额占比</td><td>-0.0165</td><td>-0.082</td><td>46.0%</td><td>✗无效</td></tr>
<tr style="color:#c0392b"><td>融资净买入占比</td><td>-0.0159</td><td>-0.193</td><td>42.8%</td><td>✗无效</td></tr>
<tr style="color:#c0392b"><td>100-20动量</td><td>+0.0105</td><td>+0.054</td><td>54.2%</td><td>✗无效</td></tr>
<tr style="color:#c0392b"><td>换手率(估)</td><td>-0.0564</td><td>-0.247</td><td>39.6%</td><td>✗无效</td></tr>
</table>
<b>各年 IC 均值（方向不稳定）：</b>
<table>
<tr><th>指标</th><th>2022</th><th>2023</th><th>2024</th><th>2025</th><th>2026</th></tr>
<tr><td>融资余额占比</td><td>-0.029</td><td>-0.035</td><td>-0.053</td><td>+0.062</td><td>-0.055</td></tr>
<tr><td>融资净买入占比</td><td>-0.021</td><td>-0.033</td><td>-0.057</td><td>-0.013</td><td>-0.028</td></tr>
<tr><td>100-20动量</td><td>-0.131</td><td>+0.066</td><td>-0.104</td><td>-0.022</td><td>-0.038</td></tr>
<tr><td>换手率(估)</td><td>-0.100</td><td>-0.164</td><td>-0.099</td><td>+0.054</td><td>-0.073</td></tr>
</table>
<b>结论：这4个指标是"大盘择时"指标，不是"个股选股"指标。</b><br>
- 大盘层面：反映市场整体情绪，能预测大盘未来收益<br>
- 个股层面：IC 太小（|IC|<0.03），噪音太大，无法区分个股好坏<br><br>
<b>原因：</b><br>
1. <b>融资余额占比</b>：大盘融资余额趋势反映市场杠杆水位，但个股融资余额占比受个股融资资格、<br>
　 市值大小等结构性因素影响，和个股未来收益关系弱<br>
2. <b>融资净买入占比</b>：大盘融资净买入趋势能捕捉资金流向，但个股融资净买入噪音大（单日买卖随机性强）<br>
3. <b>100-20动量</b>：A 股个股以反转为主（动量 IC 通常为负或接近 0），大盘动量有效但个股动量无效<br>
4. <b>换手率(估)</b>：个股换手率和未来收益负相关（低换手→高收益=流动性溢价），但 IC 太小不够显著
</div>

<script>
var navTraces = {traces_json};
var ddTraces = {dd_traces_json};

Plotly.newPlot("nav_chart", navTraces, {{
    title: "净值曲线对比（点击图例可切换）",
    xaxis: {{ title: "日期", tickformat: "%Y-%m" }},
    yaxis: {{ title: "净值" }},
    hovermode: "x unified",
    legend: {{ x: 0.01, y: 0.99 }}
}}, {{ responsive: true }});

Plotly.newPlot("dd_chart", ddTraces, {{
    title: "回撤曲线对比（红色越深回撤越大）",
    xaxis: {{ title: "日期", tickformat: "%Y-%m" }},
    yaxis: {{ title: "回撤%", tickformat: ".1f" }},
    hovermode: "x unified",
    legend: {{ x: 0.99, y: 0.01 }}
}}, {{ responsive: true }});
</script>
</body>
</html>"""

with open(HTML_OUT, "w", encoding="utf-8") as f:
    f.write(html)
print(f"saved: {HTML_OUT}")
