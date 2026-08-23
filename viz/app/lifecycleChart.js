// Page E 的图表渲染：生命周期图 + 累计 IC + 状态条
import {LAYOUT, ST_COLOR} from "./constants.js";

export function alignLifecycle() {
  const gd = document.getElementById("lifecycleChart");
  const wrap = document.getElementById("lifecycleAlign");
  if (!gd || !wrap || !gd._fullLayout) return;
  const m = gd._fullLayout.margin;
  wrap.style.marginLeft = m.l + "px";
  wrap.style.marginRight = m.r + "px";
}

export function renderLifecycleChart(r, s, cur, name, method, kThr) {
  const x = r.dates.slice(s, cur + 1);
  const xf = r.dates.slice(cur + 1);
  const stNow = r.status[cur];
  const rollLineColor = ST_COLOR[stNow] || "#2563eb";
  const up = r.baseMean.map((v, i) =>
    (v != null && r.rollStd && r.rollStd[i] != null) ? v + kThr * r.rollStd[i] : null);
  const lo = r.baseMean.map((v, i) =>
    (v != null && r.rollStd && r.rollStd[i] != null) ? v - kThr * r.rollStd[i] : null);
  const traces = [{
    x, y: r.ic.slice(s, cur + 1), type: "bar", name: "日IC",
    marker: {color: r.ic.slice(s, cur + 1).map((v) =>
      v == null ? "#cfd8e3" : (v >= 0 ? "rgba(220,38,38,.35)" : "rgba(22,163,74,.35)"))},
    hoverinfo: "skip", showlegend: false,
  }];
  if (xf.length) {
    traces.push({
      x: xf, y: r.ic.slice(cur + 1), type: "bar", name: "日IC(未来)",
      marker: {color: r.ic.slice(cur + 1).map((v) =>
        v == null ? "#eef2f7" : (v >= 0 ? "rgba(220,38,38,.12)" : "rgba(22,163,74,.12)"))},
      hoverinfo: "skip", showlegend: false,
    });
  }
  if (r.rollStd) {
    traces.push({x: r.dates.slice(s), y: up.slice(s), mode: "lines", name: `+${kThr}σ`,
      line: {color: "#d97706", width: 1, dash: "dash"}, hoverinfo: "skip"});
    traces.push({x: r.dates.slice(s), y: lo.slice(s), mode: "lines", name: `-${kThr}σ`,
      line: {color: "#d97706", width: 1, dash: "dash"}, hoverinfo: "skip"});
  }
  traces.push({x: r.dates.slice(s), y: r.baseMean.slice(s), mode: "lines", name: "基准均值",
    line: {color: "#9aa8bd", width: 1, dash: "dot"}, hoverinfo: "skip"});
  traces.push({x, y: r.rollMean.slice(s, cur + 1), mode: "lines", name: "滚动IC均值",
    line: {color: rollLineColor, width: 2.4}, fill: "tozeroy", fillcolor: rollLineColor + "0f"});
  if (xf.length) {
    traces.push({x: xf, y: r.rollMean.slice(cur + 1), mode: "lines", name: "滚动IC均值(未来)",
      line: {color: "rgba(37,99,235,.3)", width: 2, dash: "dot"}, hoverinfo: "skip"});
  }
  const vline = {type: "line", x0: r.dates[cur], x1: r.dates[cur], yref: "paper", y0: 0, y1: 1,
    line: {color: "#2563eb", width: 1.5}};
  const bgTint = {type: "rect", xref: "paper", yref: "paper", x0: 0, x1: 1, y0: 0, y1: 1,
    fillcolor: ST_COLOR[stNow] || "#16a34a", opacity: 0.07, line: {width: 0}, layer: "below"};
  const methodLab = method === "cusum" ? "CUSUM" : method === "combo" ? "联合" : "带宽";
  Plotly.react("lifecycleChart", traces, {
    ...LAYOUT,
    title: `${name} · 因子生命周期（${methodLab}）`,
    margin: {l: 62, r: 62, t: 50, b: 70}, bargap: 0,
    xaxis: {type: "category", gridcolor: "#e6ecf3", tickfont: {size: 9}},
    yaxis: {title: "IC", zeroline: true, range: [-0.08, 0.1]},
    shapes: [vline, bgTint],
    legend: {orientation: "h", y: 1.1},
  }, {responsive: true, displayModeBar: false}).then(alignLifecycle);
}

export function renderCumIc(r, s, cur) {
  const el = document.getElementById("cumIcChart");
  if (!el) return;
  const cx = [], cy = [];
  let cum = 0;
  for (let i = s; i <= cur; i++) {
    if (r.ic[i] != null) { cum += r.ic[i]; cx.push(r.dates[i]); cy.push(cum); }
  }
  const cxF = [], cyF = [];
  let cumF = cum;
  for (let i = cur + 1; i < r.dates.length; i++) {
    if (r.ic[i] != null) { cumF += r.ic[i]; cxF.push(r.dates[i]); cyF.push(cumF); }
  }
  const traces = [{
    x: cx, y: cy, mode: "lines", name: "累计IC",
    line: {color: "#2563eb", width: 2}, fill: "tozeroy", fillcolor: "rgba(37,99,235,.08)",
  }];
  if (cxF.length) {
    traces.push({
      x: cxF, y: cyF, mode: "lines", name: "累计IC(未来)",
      line: {color: "rgba(37,99,235,.3)", width: 1.5, dash: "dot"}, hoverinfo: "skip",
    });
  }
  const vline = {type: "line", x0: r.dates[cur], x1: r.dates[cur], yref: "paper", y0: 0, y1: 1,
    line: {color: "#2563eb", width: 1, dash: "solid"}};
  Plotly.react(el, traces, {
    ...LAYOUT,
    title: `${r.dates[cur]} · 累计 IC（RankIC 逐日累加，监控点前）`,
    margin: {...LAYOUT.margin, t: 40},
    xaxis: {type: "category", gridcolor: "#e6ecf3", tickfont: {size: 9}},
    yaxis: {title: "累计 IC", zeroline: true},
    shapes: [vline], showlegend: false,
  }, {responsive: true, displayModeBar: false});
}

export function renderLifecycleBar(r, s, cur) {
  const el = document.getElementById("lifecycleBar");
  const n = r.dates.length - s;
  let h = "";
  let i = s;
  while (i < r.dates.length) {
    let j = i;
    while (j < r.dates.length && r.status[j] === r.status[i]) j++;
    const pct = (j - i) / n * 100;
    h += `<div style="width:${pct.toFixed(2)}%;background:${ST_COLOR[r.status[i]]}"></div>`;
    i = j;
  }
  el.innerHTML = h;
  document.getElementById("lifecycleLegend").innerHTML =
    `<span style="color:#16a34a">■</span> healthy &nbsp; <span style="color:#f59e0b">■</span> warning &nbsp; <span style="color:#f97316">■</span> degraded &nbsp; <span style="color:#dc2626">■</span> failed &nbsp;&nbsp; 监控点: ${r.dates[cur]} · 状态: <b>${r.status[cur]}</b>`;
}
