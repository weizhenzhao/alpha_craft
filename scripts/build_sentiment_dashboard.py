#!/usr/bin/env python3
"""
生成情绪指标择时 dashboard（docs/sentiment_timing_study/dashboard.html）

内容:
  1. 顶部 6 张现状卡: 当前值 / 1000日分位 / MA20-60趋势分位 + 一句话解读
  2. Tab 切换 6 个指标, 每个指标 3 张图:
     - 时序图: 指标值 + 滚动1000日分位(0-100%) + 极值区间高亮
     - 方法一柱图: 分位数20档 → 未来22日沪深300平均收益
     - 方法二柱图: MA20-MA60 差值分位20档 → 未来22日收益
  3. 底部: 两法汇总结论表

依赖: 本地 viz/plotly.min.js（复制到输出目录, 离线可用）
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from sentiment_timing_study import (  # noqa: E402
    FWD, N_BINS, ROLL, load_data, method_ma, method_quantile, rolling_quantile_bin,
)

OUT = ROOT / "docs" / "sentiment_timing_study"
OUT.mkdir(parents=True, exist_ok=True)

INDICATORS = {
    "涨停股占比": ("涨停股占比", "#d62728"),
    "创一年新高占比": ("创一年新高占比", "#9467bd"),
    "融资余额": ("融资余额(亿元)", "#1f77b4"),
    "融资买入占比": ("融资买入占比", "#2ca02c"),
    "换手率(估)": ("换手率(估)", "#ff7f0e"),
    "100-20动量": ("动量100_20", "#8c564b"),
}

# 研究结论（来自 summary.csv, 写死在页面里供解读引用）
STUDY = {
    "涨停股占比": {"q": "两法均无显著关系", "m": "两法均无显著关系"},
    "创一年新高占比": {"q": "低分位→弱反弹(低档+1.42% vs 高档+0.18%)", "m": "无显著关系"},
    "融资余额": {"q": "低分位→未来收益高(低档+5.98% vs 高档+2.76%)", "m": "趋势上行→未来收益低(高档+0.11% vs 低档+0.64%)"},
    "融资买入占比": {"q": "低分位→收益高(低档+2.26% vs 高档+0.44%)", "m": "无显著关系"},
    "换手率(估)": {"q": "正相关·同步指标(高档+0.64% vs 低档-0.71%)", "m": "无显著关系"},
    "100-20动量": {"q": "高动量→均值回归(高档+0.09% vs 低档+1.82%)", "m": "趋势上行→收益低(高档-0.23%)"},
}


def pct_color(q: float) -> str:
    if q >= 0.8:
        return "#c0392b"
    if q >= 0.6:
        return "#e67e22"
    if q <= 0.2:
        return "#2980b9"
    if q <= 0.4:
        return "#27ae60"
    return "#7f8c8d"


def build_payload() -> dict:
    df = load_data()
    dates = df["交易日期"].dt.strftime("%Y-%m-%d").tolist()
    idx_close = df["指数收盘"].round(2).tolist()
    fwd = (df["指数收盘"].shift(-FWD) / df["指数收盘"] - 1)

    cards, tabs = [], {}
    for label, (col, color) in INDICATORS.items():
        s = df[col]
        q = rolling_quantile_bin(s)  # 0-1
        ma_s = s.rolling(20).mean()
        ma_l = s.rolling(60).mean()
        diff = ma_s - ma_l
        qd = rolling_quantile_bin(diff)

        # ---- 现状卡 ----
        cur_i = s.dropna().index[-1]
        cur_val = float(s.loc[cur_i])
        cur_q = float((s.dropna().iloc[-ROLL:] < cur_val).mean())
        cur_diff = diff.dropna().iloc[-1]
        cur_qd = float((diff.dropna().iloc[-ROLL:] < cur_diff).mean())

        # 解读
        bits = []
        if cur_q >= 0.8:
            bits.append(f"水平偏高（历史{cur_q*100:.0f}%分位）")
        elif cur_q <= 0.2:
            bits.append(f"水平偏低（历史{cur_q*100:.0f}%分位）")
        else:
            bits.append(f"水平中等（历史{cur_q*100:.0f}%分位）")
        if cur_qd >= 0.8:
            bits.append("近期急速上行")
        elif cur_qd <= 0.2:
            bits.append("近期急速下行")
        else:
            bits.append("近期变化平稳")
        reading = "；".join(bits)
        study_hint = STUDY[label]
        if cur_q <= 0.2 and "低分位" in study_hint["q"]:
            verdict, vcolor = "✅ 偏多：历史上这个位置之后一个月平均上涨明显", "#27ae60"
        elif cur_q >= 0.8 and ("低分位" in study_hint["q"] or "高动量" in study_hint["q"] or "趋势上行" in study_hint["m"]):
            verdict, vcolor = "⚠️ 谨慎：历史上高位之后一个月表现偏差", "#c0392b"
        elif cur_q >= 0.8 and "正相关" in study_hint["q"]:
            verdict, vcolor = "🔥 情绪偏热（同步指标，不代表未来）", "#e67e22"
        elif cur_q <= 0.2 and "正相关" in study_hint["q"]:
            verdict, vcolor = "🧊 情绪偏冷（同步指标，不代表未来）", "#3498db"
        else:
            verdict, vcolor = "➖ 中性：当前位置历史上无明确信号", "#7f8c8d"

        cards.append({
            "label": label, "value": round(cur_val, 4),
            "unit": "" if abs(cur_val) < 1 else "亿",
            "date": dates[list(df.index).index(cur_i)],
            "quantile": round(cur_q, 3), "trend": round(cur_qd, 3),
            "qc": pct_color(cur_q), "tc": pct_color(cur_qd),
            "reading": reading, "verdict": verdict, "vcolor": vcolor,
            "study_q": study_hint["q"], "study_m": study_hint["m"],
        })

        # ---- 图数据 ----
        gq, _ = method_quantile(df, col)
        gm, _ = method_ma(df, col, 20, 60)

        def bar_payload(g):
            g = g.reset_index().rename(columns={"index": "bin"})
            return {
                "bin": g["bin"].astype(int).tolist(),
                "mean": (g["mean"] * 100).round(3).tolist(),
                "count": g["count"].astype(int).tolist(),
            }

        pts = pd.DataFrame({"bin": q, "fwd": fwd}).dropna()
        pts["bin"] = (pts["bin"] * N_BINS).apply(np.ceil).astype(int)
        tab = {
            "color": color,
            "ts": {
                "dates": dates,
                "value": [None if pd.isna(v) else round(float(v), 5) for v in s],
                "quantile": [None if pd.isna(v) else round(float(v), 3) for v in q],
                "ma20": [None if pd.isna(v) else round(float(v), 5) for v in ma_s],
                "ma60": [None if pd.isna(v) else round(float(v), 5) for v in ma_l],
            },
            "bar_q": bar_payload(gq),
            "bar_m": bar_payload(gm),
            "note_q": STUDY[label]["q"],
            "note_m": STUDY[label]["m"],
        }
        tabs[label] = tab

    return {
        "meta": {
            "start": dates[0], "end": dates[-1], "n_days": len(dates),
            "fwd": FWD, "roll": ROLL, "bins": N_BINS,
            "benchmark": "沪深300",
        },
        "cards": cards,
        "tabs": tabs,
        "idx": {"dates": dates, "close": idx_close},
    }


HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>情绪指标择时面板 · 沪深300</title>
<script src="plotly.min.js"></script>
<style>
  :root { --bg:#0f1419; --panel:#1a2129; --line:#2a3440; --txt:#d8dee6; --dim:#8b98a5; }
  * { box-sizing:border-box; margin:0; padding:0; }
  body { background:var(--bg); color:var(--txt); font-family:-apple-system,"PingFang SC","Microsoft YaHei",sans-serif; padding:24px; max-width:1500px; margin:0 auto; }
  h1 { font-size:22px; font-weight:600; }
  .sub { color:var(--dim); font-size:13px; margin:6px 0 10px; }
  .howto { font-size:13px; line-height:1.7; color:var(--txt); background:var(--panel); border:1px solid var(--line);
           border-left:4px solid #2d6cb5; border-radius:8px; padding:12px 16px; margin-bottom:22px; }
  .howto b { color:#f1c40f; }
  .cards { display:grid; grid-template-columns:repeat(auto-fit,minmax(430px,1fr)); gap:14px; margin-bottom:26px; }
  .card { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:14px 16px; }
  .card h3 { font-size:15px; margin-bottom:8px; }
  .card .val { font-size:22px; font-weight:600; margin-right:6px; }
  .card .date { color:var(--dim); font-size:12px; }
  .meter { height:8px; background:#2a3440; border-radius:4px; margin:8px 0 4px; position:relative; }
  .meter i { position:absolute; left:0; top:0; bottom:0; border-radius:4px; }
  .mlabel { display:flex; justify-content:space-between; font-size:11px; color:var(--dim); }
  .reading { font-size:12px; color:var(--dim); margin-top:8px; line-height:1.5; }
  .verdict { font-size:13px; margin-top:8px; padding:6px 10px; border-radius:6px; background:#232b36; display:inline-block; font-weight:500; }
  .sec-title { font-size:17px; font-weight:600; margin:26px 0 4px; }
  .sec-sub { color:var(--dim); font-size:12.5px; margin-bottom:12px; }
  .tabs { display:flex; flex-wrap:wrap; gap:8px; margin-bottom:14px; }
  .tabs button { background:var(--panel); color:var(--txt); border:1px solid var(--line); border-radius:8px; padding:8px 16px; cursor:pointer; font-size:14px; }
  .tabs button.on { background:#2d6cb5; border-color:#2d6cb5; color:#fff; }
  .chart { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:10px; margin-bottom:10px; }
  .note { font-size:12.5px; color:var(--dim); padding:9px 14px; background:var(--panel); border:1px solid var(--line); border-radius:8px; margin-bottom:16px; line-height:1.65; }
  .note b { color:var(--txt); }
  .howto-read { color:#f1c40f; font-size:12px; margin-bottom:2px; }
  table { border-collapse:collapse; width:100%; font-size:13px; margin-top:6px; }
  th, td { border:1px solid var(--line); padding:7px 10px; text-align:left; }
  th { background:#202933; color:var(--txt); }
  td.dim { color:var(--dim); }
</style>
</head>
<body>
<h1>情绪指标择时面板 · 沪深300</h1>
<div class="sub" id="meta"></div>

<div class="howto">
  <b>这个页面在回答一个问题：现在的市场情绪，偏热还是偏冷？对未来一个月的沪深300意味着什么？</b><br>
  ① 顶部 6 张卡片 = 每个情绪指标<b>现在</b>的位置（和历史比高不高）与方向（最近在涨还是在跌）；<br>
  ② 下方图表 = 用 2019 年以来的历史验证：指标处于某一档时，<b>之后一个月</b>沪深300平均涨了多少。<br>
  ③ 最直观的读法：<b>柱子两边高中间低 → 情绪极端（过热/过冷）时才有信号；柱子一路左低右高 → 越高越好；柱子平的 → 这个指标没用。</b>
</div>

<div class="sec-title">① 当前读数</div>
<div class="sec-sub">「历史分位」= 和过去 1000 个交易日比，现在的值排在第几位（90% = 比历史上 90% 的时间都高）。「趋势分位」= 最近 20 日均值相对 60 日均值的偏离程度排位（高 = 急涨，低 = 急跌）。</div>
<div class="cards" id="cards"></div>

<div class="sec-title">② 指标详情</div>
<div class="sec-sub">点按钮切换指标。大图看指标历史走势（彩线=指标值 + 20/60日均线）；右两图看「历史验证」（柱子=该档出现后未来 22 日沪深300的平均涨跌幅，蓝柱=最低3档，红柱=最高3档）。</div>
<div class="tabs" id="tabs"></div>
<div class="chart" id="c_ts" style="height:340px"></div>
<div class="note" id="n_ts"></div>
<div style="display:grid; grid-template-columns:1fr 1fr; gap:16px">
  <div>
    <div class="chart" id="c_q" style="height:340px"></div>
    <div class="note" id="n_q"></div>
  </div>
  <div>
    <div class="chart" id="c_m" style="height:340px"></div>
    <div class="note" id="n_m"></div>
  </div>
</div>

<div class="sec-title">③ 两法汇总</div>
<div class="chart" style="padding:14px" id="tbl"></div>

<script>
const DATA = __PAYLOAD__;

const GD = { paper_bgcolor:'#1a2129', plot_bgcolor:'#1a2129', font:{color:'#d8dee6', size:12},
             margin:{l:64,r:30,t:40,b:40}, xaxis:{gridcolor:'#2a3440'}, yaxis:{gridcolor:'#2a3440'} };

document.getElementById('meta').textContent =
  `样本 ${DATA.meta.start} ~ ${DATA.meta.end}（${DATA.meta.n_days} 交易日）｜滚动${DATA.meta.roll}日分位×${DATA.meta.bins}档｜未来${DATA.meta.fwd}日${DATA.meta.benchmark}收益`;

// ---- 现状卡 ----
document.getElementById('cards').innerHTML = DATA.cards.map(c => `
  <div class="card">
    <h3>${c.label}　<span class="date">数据截至 ${c.date}</span></h3>
    <div><span class="val">${c.value}${c.unit}</span></div>
    <div class="mlabel"><span>水平：历史分位</span><span style="color:${c.qc};font-weight:600">${(c.quantile*100).toFixed(0)}%</span></div>
    <div class="meter"><i style="width:${c.quantile*100}%;background:${c.qc}"></i></div>
    <div class="mlabel"><span>方向：20/60日均线趋势分位</span><span style="color:${c.tc};font-weight:600">${(c.trend*100).toFixed(0)}%</span></div>
    <div class="meter"><i style="width:${c.trend*100}%;background:${c.tc}"></i></div>
    <div class="reading">${c.reading}</div>
    <div class="verdict" style="color:${c.vcolor}">${c.verdict}</div>
  </div>`).join('');

// ---- tabs ----
const tabsEl = document.getElementById('tabs');
Object.keys(DATA.tabs).forEach((k, i) => {
  const b = document.createElement('button');
  b.textContent = k; if (i === 0) b.className = 'on';
  b.onclick = () => { [...tabsEl.children].forEach(x => x.classList.remove('on')); b.classList.add('on'); renderTab(k); };
  tabsEl.appendChild(b);
});

function bar(div, d, color, title) {
  Plotly.newPlot(div, [{
    x: d.bin.map(b => `${b}`), y: d.mean, type: 'bar', width: 0.75,
    marker: { color: d.bin.map(b => b <= 3 ? '#3498db' : (b >= 18 ? '#e74c3c' : color)), opacity: 0.9 },
    customdata: d.count,
    hovertemplate: '第%{x}档（%{text}）<br>未来22日平均 <b>%{y:.2f}%</b><br>历史样本 %{customdata} 天<extra></extra>',
    text: d.bin.map(b => b <= 3 ? '最低5%区' : (b >= 18 ? '最高5%区' : '')),
  }], Object.assign({}, GD, {
    title: { text: title, font: { size: 13.5 } },
    xaxis: Object.assign({}, GD.xaxis, { title: '历史分位档位（1=最低 → 20=最高）', dtick: 1, tickangle: 0 }),
    yaxis: Object.assign({}, GD.yaxis, { title: '未来22日沪深300平均涨跌(%)', zeroline: true, zerolinecolor: '#8b98a5', zerolinewidth: 1.5 }),
    showlegend: false,
  }), { displayModeBar: false, responsive: true });
}

function renderTab(k) {
  const t = DATA.tabs[k];
  // 单图: 指标原始值 + 20/60日均线
  Plotly.newPlot('c_ts', [
    { x: t.ts.dates, y: t.ts.value, name: k, line: { color: t.color, width: 1.6 },
      hovertemplate: '%{x}<br>' + k + ' = %{y:.4f}<extra></extra>' },
    { x: t.ts.dates, y: t.ts.ma20, name: '20日均线', line: { color: '#f1c40f', width: 1.2, dash: 'dot' }, hoverinfo: 'skip' },
    { x: t.ts.dates, y: t.ts.ma60, name: '60日均线', line: { color: '#e67e22', width: 1.2, dash: 'dash' }, hoverinfo: 'skip' },
  ], {
    paper_bgcolor:'#1a2129', plot_bgcolor:'#1a2129', font:{color:'#d8dee6', size:12},
    title: { text: k + '：历史走势', font: { size: 13.5 } },
    margin: { l: 70, r: 30, t: 42, b: 40 },
    xaxis: { gridcolor: '#2a3440' },
    yaxis: { gridcolor: '#2a3440', title: { text: k, font: { color: t.color } }, zeroline: true, zerolinecolor: '#4a5568' },
    legend: { orientation: 'h', y: 1.12, x: 0 },
  }, { displayModeBar: false, responsive: true });
  document.getElementById('n_ts').innerHTML =
    `<div class="howto-read">▸ 怎么读</div><b style="color:${t.color}">彩线</b>是指标本身，黄/橙虚线是它的 20/60 日均线（两线剪刀差 = 涨跌快慢，对应右下图均线法）。当前位置在历史上算高算低 → 看顶部卡片「历史分位」。`;

  bar('c_q', t.bar_q, t.color, '验证①：位置高→未来收益？（分位数法）');
  document.getElementById('n_q').innerHTML =
    `<div class="howto-read">▸ 怎么读</div>把 2019 年以来每天按指标高低分成 20 档，统计每档出现后<b>未来 22 日</b>沪深300的平均涨跌。<b>${t.note_q}</b>`;
  bar('c_m', t.bar_m, t.color, '验证②：涨得急→未来收益？（均线法 MA20−MA60）');
  document.getElementById('n_m').innerHTML =
    `<div class="howto-read">▸ 怎么读</div>横轴换成「指标变化速度」的分位（左=急跌，右=急涨）。<b>${t.note_m}</b>`;
}
renderTab(Object.keys(DATA.tabs)[0]);

// ---- 汇总表 ----
const rows = DATA.cards.map(c => `<tr>
  <td><b>${c.label}</b></td>
  <td class="dim">${c.study_q}</td>
  <td class="dim">${c.study_m}</td>
  <td style="color:${c.qc};font-weight:600">${(c.quantile*100).toFixed(0)}%</td>
  <td style="color:${c.tc};font-weight:600">${(c.trend*100).toFixed(0)}%</td>
  <td style="color:${c.vcolor}">${c.verdict.replace('研究结论: ', '')}</td>
</tr>`).join('');
document.getElementById('tbl').innerHTML = `<table>
<tr><th>指标</th><th>位置有用吗（分位数法）</th><th>趋势有用吗（均线法）</th><th>当前分位</th><th>当前趋势分位</th><th>当前信号</th></tr>${rows}</table>`;
</script>
</body>
</html>
"""


def main() -> None:
    payload = build_payload()
    # 复制本地 plotly, 离线可用
    src = ROOT / "viz" / "plotly.min.js"
    if src.exists():
        shutil.copy(src, OUT / "plotly.min.js")
    html = HTML.replace("__PAYLOAD__", json.dumps(payload, ensure_ascii=False))
    path = OUT / "dashboard.html"
    path.write_text(html, encoding="utf-8")
    print(f"写入 {path}  ({path.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
