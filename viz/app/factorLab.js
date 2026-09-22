// 因子单测实验室：一次只看一个因子，逐个检验
import {state} from "./state.js";
import {api} from "./api.js";
import {LAYOUT} from "./constants.js";
import {html, raw, famColor, famLabel} from "./utils.js";

let inited = false;

/** 初始化：绑定控件 + 键盘左右切换。 */
export function initFactorLab() {
  if (inited) return;
  inited = true;
  document.getElementById("flFactor").onchange = renderFactorLab;
  document.getElementById("flFreq").onchange = renderFactorLab;
  document.getElementById("flPct").onchange = renderFactorLab;
  document.getElementById("flPrev").onclick = () => stepFactor(-1);
  document.getElementById("flNext").onclick = () => stepFactor(1);
  document.addEventListener("keydown", (e) => {
    // 仅在本页激活时响应，避免干扰其他页面的输入
    if (!document.getElementById("pageFactorLab").classList.contains("active")) return;
    if (e.target.tagName === "SELECT" || e.target.tagName === "INPUT") return;
    if (e.key === "ArrowLeft") stepFactor(-1);
    if (e.key === "ArrowRight") stepFactor(1);
  });
}

function stepFactor(dir) {
  const sel = document.getElementById("flFactor");
  if (!sel.options.length) return;
  const n = sel.selectedIndex + dir;
  if (n < 0 || n >= sel.options.length) return;
  sel.selectedIndex = n;
  renderFactorLab();
}

/**
 * 重建因子下拉：只列最新一期 cohort 的入选因子（按筛选 |IC| 降序）。
 * rolling 数据与滚动建模页共享缓存（state.rolling）。
 */
export async function buildFactorLabSelect() {
  const sel = document.getElementById("flFactor");
  const keep = sel.value;
  if (!state.rolling[state.index]) {
    try { state.rolling[state.index] = await api.rolling(state.index); } catch (e) { /* 忽略 */ }
  }
  const r = state.rolling[state.index];
  let names = [];
  if (r && !r.error && r.cohorts && r.cohorts.length) {
    const last = r.cohorts[r.cohorts.length - 1];
    names = last.selected.map((s) => s.name); // 已按 |ic| 降序
    sel.dataset.cohort = last.cohort_date;
  } else {
    sel.dataset.cohort = "";
    names = state.factors.map((f) => f.name); // 回退：全部因子
  }
  sel.innerHTML = "";
  const metaMap = new Map(state.factors.map((f) => [f.name, f]));
  for (const n of names) {
    const o = document.createElement("option");
    const m = metaMap.get(n);
    o.value = n;
    o.textContent = m ? `${n}（${famLabel(m.family)}）` : n;
    sel.appendChild(o);
  }
  const has = [...sel.options].some((o) => o.value === keep);
  sel.value = has ? keep : (names[0] || "");
  const note = document.getElementById("flScopeNote");
  if (note) {
    note.textContent = sel.dataset.cohort
      ? `当前仅列出最新 cohort（${sel.dataset.cohort}）入选的 ${names.length} 个因子，按筛选 |IC| 降序`
      : "（rolling 数据不可用，已回退为全部因子）";
  }
}

/** 渲染入口：拉当前因子在当前 周期/分组 下的多空收益序列。 */
export async function renderFactorLab() {
  const name = document.getElementById("flFactor").value;
  if (!name) return;
  state.labFactor = name;
  const freq = document.getElementById("flFreq").value;
  const pct = document.getElementById("flPct").value;
  const fmeta = state.factors.find((f) => f.name === name) || {};
  document.getElementById("flTitle").innerHTML =
    html`<span style="color:${famColor(fmeta.family)}">●</span> ${name}
      <span style="font-weight:400;font-size:12px;color:var(--txt2)">${famLabel(fmeta.family)} · 第 ${flIndex() + 1}/${flCount()} 个 · ←/→ 键切换</span>`;
  document.getElementById("flNote").textContent = "加载中...";
  document.getElementById("flNote").style.display = "";
  const d = await api.factorGroupReturns(state.index, name, freq, pct).catch((e) => ({error: String(e)}));
  if (document.getElementById("flFactor").value !== name) return; // 已切走
  if (d.error) {
    document.getElementById("flNote").textContent = d.error;
    document.getElementById("flNote").style.display = "";
    document.getElementById("flBar").innerHTML = `<div class="err">${d.error}</div>`;
    Plotly.purge("flYearlyChart");
    return;
  }
  document.getElementById("flNote").style.display = "none";
  renderBar(d, freq);
  renderNav(d);
  renderYearly(d);
}

function flIndex() {
  return document.getElementById("flFactor").selectedIndex;
}
function flCount() {
  return document.getElementById("flFactor").options.length;
}

/** 柱状图：每期多空收益，单 trace 按 bar 染色（红正绿负）。 */
function renderBar(d, freq) {
  const el = document.getElementById("flBar");
  const POS = "rgba(220,38,38,.85)", NEG = "rgba(22,163,74,.85)";
  const per = freq === "W" ? "周" : "日";
  const colors = d.rets_pct.map((v) => (v > 0 ? POS : NEG));
  Plotly.react(el, [{
    type: "bar", x: d.dates, y: d.rets_pct,
    marker: {color: colors},
    hovertemplate: `${per} %{x}: %{y:.2f}%<extra></extra>`,
  }], {
    ...LAYOUT,
    title: `多空收益（Top${d.top_pct}% − Bottom${d.top_pct}%，${per}度，%）`,
    height: 380,
    margin: {...LAYOUT.margin, b: 70, t: 50},
    xaxis: {type: "category", tickangle: 45, tickfont: {family: LAYOUT.font.family, size: 9},
      gridcolor: "#e6ecf3", automargin: true, nticks: Math.min(24, d.dates.length)},
    yaxis: {...LAYOUT.yaxis, title: "多空收益 %", zeroline: true, zerolinecolor: "#64748b"},
  }, {responsive: true});
}

/** 概要 KPI（累计净值曲线已移除：信息与 KPI 重复）。 */
function renderNav(d) {
  const cum = [];
  let v = 1;
  for (const r of d.rets_pct) { v *= (1 + r / 100); cum.push(v); }
  const total = (v - 1) * 100;
  const mdd = (() => {
    let peak = -Infinity, m = 0;
    for (const x of cum) { peak = Math.max(peak, x); m = Math.min(m, x / peak - 1); }
    return m * 100;
  })();
  document.getElementById("flNav").innerHTML = [
    kpi(`累计${d.freq === "W" ? "周" : "日"}数`, d.n_days, `截至 ${d.last_date}`, "info"),
    kpi("平均每期", d.avg_daily_pct + "%", d.freq === "W" ? "周均" : "日均", d.avg_daily_pct >= 0 ? "pos" : "neg"),
    kpi("胜率", (d.win_rate * 100).toFixed(1) + "%", "每期多空>0 占比", d.win_rate >= 0.5 ? "good" : "bad"),
    kpi("累计收益", (total > 0 ? "+" : "") + total.toFixed(1) + "%", d.freq === "W" ? "周复合" : "日复合", total >= 0 ? "pos" : "neg"),
    kpi("最大回撤", mdd.toFixed(1) + "%", "累计净值口径", "neg"),
  ].join("");
}

/** 逐年小柱图：后端 yearly 字段（复合收益）。 */
function renderYearly(d) {
  const rows = d.yearly || [];
  if (!rows.length) return;
  const years = rows.map((r) => r.year);
  const vals = rows.map((r) => r.ret_pct);
  Plotly.react("flYearlyChart", [{
    type: "bar", x: years, y: vals,
    marker: {color: vals.map((v) => (v > 0 ? "rgba(220,38,38,.85)" : "rgba(22,163,74,.85)"))},
    text: vals.map((v) => (v > 0 ? "+" : "") + v.toFixed(1)),
    textposition: "outside",
    textfont: {family: LAYOUT.font.family, size: 10, color: "#9fb2c4"},
    hovertemplate: "%{x}年: %{y:.2f}%<extra></extra>",
  }], {
    ...LAYOUT,
    title: "逐年多空收益（%，红=正 绿=负）",
    height: 260,
    margin: {...LAYOUT.margin, b: 50, t: 40},
    xaxis: {type: "category", tickfont: {family: LAYOUT.font.family, size: 10}, gridcolor: "#e6ecf3"},
    yaxis: {...LAYOUT.yaxis, title: "收益 %", zeroline: true, zerolinecolor: "#64748b"},
  }, {responsive: true});
}

function kpi(label, value, sub, cls) {
  return html`<div class="kpi ${cls}">
    <div class="kpi-v">${raw(String(value))}</div>
    <div class="kpi-l">${label}</div>
    <div class="kpi-s">${sub}</div>
  </div>`;
}
