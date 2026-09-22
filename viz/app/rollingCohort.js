// 滚动建模因子筛选（热图 + cohort 表）
/** @typedef {import('./types.js').RollingData} RollingData */
/** @typedef {import('./types.js').Cohort} Cohort */
/** @typedef {import('./types.js').CohortHandlers} CohortHandlers */
import {state} from "./state.js";
import {api} from "./api.js";
import {LAYOUT, ROLL_WIN_D, IC_FAIL} from "./constants.js";
import {html, raw, fmtN, famColor, famLabel, familyOrder, groupByFamily} from "./utils.js";
import {rollingStats} from "./stats.js";

/**
 * 加载（带缓存）某股票池的滚动训练权重数据。
 * @param {string} index @returns {Promise<RollingData>}
 */
async function loadRolling(index) {
  if (state.rolling[index]) return state.rolling[index];
  const r = await api.rolling(index);
  state.rolling[index] = r;
  return r;
}

/**
 * 初始化滚动 cohort 页：绑定 scope/cohort 下拉、cohort 表内事件委托
 * （因子名点击 → 跳转菜单；表头点击 → 排序）。
 * @param {CohortHandlers} handlers
 */
export function initRollingCohort({onJumpA, onJumpE}) {
  document.getElementById("rollingScope").onchange = renderRollingCohort;
  document.getElementById("cohortSelect").onchange = renderCohortTable;
  // cohort 表用事件委托：点击 .factor-jump 触发跳转菜单
  const tbl = document.getElementById("cohortTable");
  tbl.addEventListener("click", (e) => {
    const link = e.target.closest(".factor-jump");
    if (!link) return;
    e.preventDefault();
    openFactorMenu(link.dataset.factor, e.clientX, e.clientY, onJumpA, onJumpE);
  });
  // 表头点击排序
  tbl.addEventListener("click", (e) => {
    const th = e.target.closest("th[data-sort]");
    if (!th) return;
    sortCohort(th.dataset.sort);
  });
}

/** 渲染滚动 cohort 页：热图 + 入选因子数柱图 + cohort 下拉 + cohort 明细表。 */
export async function renderRollingCohort() {
  const r = await loadRolling(state.index);
  if (r.error) {
    document.getElementById("rollingHeat").innerHTML =
      `<div class="err">未找到滚动训练权重：${r.path}<br>请先运行 <code>python3 factor_gen/rolling_train.py --universe ${state.index} --all</code></div>`;
    document.getElementById("rollingBar").innerHTML = "";
    document.getElementById("cohortTable").innerHTML = "";
    return;
  }
  renderHeatmap(r);
  renderCohortBar(r);
  renderCohortSelect(r);
  renderCohortTable();
}

function renderHeatmap(r) {
  const cohorts = r.cohorts;
  const cohortSelectates = cohorts.map((c) => c.cohort_date);
  const selMap = cohorts.map((c) => new Set(c.selected.map((s) => s.col)));
  const g = groupByFamily(state.factors);
  const fams = familyOrder(g);
  const scope = document.getElementById("rollingScope").value;
  const everSel = new Set();
  if (scope === "selected") cohorts.forEach((c) => c.selected.forEach((s) => everSel.add(s.col)));
  const lastCohort = cohorts.length ? cohorts[cohorts.length - 1] : null;
  const currentSel = new Set(lastCohort ? lastCohort.selected.map((s) => s.col) : []);
  const currentIcByCol = new Map();
  if (lastCohort) lastCohort.selected.forEach((s) => currentIcByCol.set(s.col, s.ic));
  const filtered = [];
  for (const fam of fams) {
    for (const f of g[fam]) {
      if (scope === "current" && !currentSel.has(f.col)) continue;
      if (scope === "selected" && !everSel.has(f.col)) continue;
      filtered.push({...f, fam});
    }
  }
  if (scope === "current") {
    filtered.sort((a, b) => {
      const ia = currentIcByCol.get(a.col) ?? -Infinity;
      const ib = currentIcByCol.get(b.col) ?? -Infinity;
      return ib - ia;
    });
  }
  const facRows = [];
  const famSpans = [];
  for (let i = 0; i < filtered.length; i++) {
    const f = filtered[i];
    if (i === 0 || filtered[i - 1].fam !== f.fam) {
      famSpans.push({fam: f.fam, start: i, count: 1});
    } else {
      famSpans[famSpans.length - 1].count++;
    }
    facRows.push(f);
  }
  const z = facRows.map((f) => {
    const s = state.icCache && state.icCache[f.name];
    if (!s) return cohortSelectates.map(() => null);
    const st = rollingStats(s.rank_ic, ROLL_WIN_D);
    return cohortSelectates.map((cd) => {
      const idx = s.dates.indexOf(cd);
      if (idx < 0) {
        let bi = -1;
        for (let i = 0; i < s.dates.length; i++) if (s.dates[i] <= cd) bi = i; else break;
        return bi >= 0 ? st.mean[bi] : null;
      }
      return st.mean[idx];
    });
  });
  const selX = [], selY = [];
  facRows.forEach((f, fi) => {
    cohorts.forEach((c, ci) => { if (selMap[ci].has(f.col)) { selX.push(ci); selY.push(fi); } });
  });
  const el = document.getElementById("rollingHeat");
  const chartH = Math.max(420, facRows.length * 16);
  const minW = Math.max(700, cohortSelectates.length * 46);
  const chartW = Math.max(minW, (el.clientWidth || minW) - 4);
  el.style.overflowX = "auto";
  const famBoundaries = [];
  for (let i = 0; i < famSpans.length - 1; i++) {
    famBoundaries.push({
      type: "line", x0: -0.5, x1: cohortSelectates.length - 0.5,
      y0: famSpans[i].start + famSpans[i].count - 0.5,
      y1: famSpans[i].start + famSpans[i].count - 0.5,
      line: {color: "#2d3a4d", width: 1.5, dash: "dot"},
    });
  }
  const yLabels = facRows.map((f) => `${famLabel(f.fam)} · ${f.name}`);
  const traces = [{
    type: "heatmap", z, x: cohortSelectates, y: yLabels,
    colorscale: [[0, "#16a34a"], [0.5, "#3a4452"], [1, "#dc2626"]],
    zmin: -0.08, zmax: 0.08,
    hovertemplate: "%{y} @ %{x}<br>60日IC=%{z:.4f}<extra></extra>",
    showscale: true,
    colorbar: {title: {text: "60日IC", font: {family: LAYOUT.font.family}}, orientation: "h", x: 0.5, xanchor: "center",
      y: -0.22, yanchor: "top", len: 0.5, thickness: 14, tickfont: {family: LAYOUT.font.family, size: 10}},
  }];
  if (selX.length) {
    traces.push({
      type: "scatter", x: selX.map((i) => cohortSelectates[i]), y: selY.map((i) => yLabels[i]),
      mode: "markers",
      marker: {symbol: "square-open", size: 13, color: "#000000", line: {width: 2, color: "#000"}},
      hoverinfo: "skip", showlegend: false,
    });
  }
  const titleSuffix = scope === "current" ? ` · 仅当前周期保留的 ${currentSel.size} 个因子` : "";
  Plotly.react(el, traces, {
    ...LAYOUT, width: chartW, height: chartH,
    title: `${state.summary[state.index].label} · 周度 cohort × 因子（60日滚动IC，黑框=当次入选建模）${titleSuffix}`,
    margin: {...LAYOUT.margin, l: 190, b: 120, t: 60, r: 30},
    xaxis: {type: "category", tickangle: 45, tickfont: {family: LAYOUT.font.family, size: 9}, gridcolor: "#2d3a4d", automargin: true, nticks: Math.min(20, cohortSelectates.length)},
    yaxis: {type: "category", autorange: "reversed", tickfont: {family: LAYOUT.font.family, size: 9}, gridcolor: "#2d3a4d", automargin: true},
    shapes: famBoundaries, annotations: [],
  }, {responsive: false, displayModeBar: true});
  const sm = r.screen_mode || "ic";
  const tw = r.train_window || 250;
  const sw = r.screen_window || r.life_win || 60;
  const mt = r.model_type === "xgb" ? "XGBoost" : "线性回归"
  const metaTxt = (sm === "lifecycle"
    ? `共 ${cohorts.length} 次 cohort · ${mt} · 生命周期筛选(仅 healthy) · 筛选窗口${sw}日 · 训练窗口${tw}日 · 偏离阈值 ${r.life_kthr || 1.5}σ · 持续${r.life_dur || 20}天 · unknown 回退 |IC|>0.02`
    : `共 ${cohorts.length} 次 cohort · ${mt} · IC 筛选 · 筛选窗口${sw}日 · 训练窗口${tw}日 · 阈值 |IC|>0.02`) + (scope === "current" ? ` · 当前周期保留 ${currentSel.size} 个因子` : "");
  document.getElementById("rollingMeta").textContent = metaTxt;
}

function renderCohortBar(r) {
  const cohorts = r.cohorts;
  const cohortSelectates = cohorts.map((c) => c.cohort_date);
  Plotly.react("rollingBar", [{
    type: "bar", x: cohortSelectates, y: cohorts.map((c) => c.n_factors),
    marker: {color: "#4cc4ff"},
    text: cohorts.map((c) => c.n_factors), textposition: "outside",
    textfont: {family: LAYOUT.font.family, size: 10, color: "#9fb2c4"},
  }], {
    ...LAYOUT, title: "每次建模入选因子数",
    margin: {...LAYOUT.margin, b: 90, t: 40},
    xaxis: {type: "category", tickangle: 45, tickfont: {family: LAYOUT.font.family, size: 10}, gridcolor: "#e6ecf3", automargin: true, nticks: Math.min(20, cohortSelectates.length)},
    yaxis: {...LAYOUT.yaxis, title: "入选因子数", zeroline: true},
  }, {responsive: true});
}

function renderCohortSelect(r) {
  const sel = document.getElementById("cohortSelect");
  sel.innerHTML = "";
  r.cohorts.forEach((c) => {
    const o = document.createElement("option");
    o.value = c.cohort_date;
    o.textContent = `${c.cohort_date} (${c.n_factors}因子)`;
    sel.appendChild(o);
  });
  if (r.cohorts.length) sel.value = r.cohorts[r.cohorts.length - 1].cohort_date;
}

/**
 * 因子分组收益图已迁移到「因子单测」页（factorLab.js）；
 * 本页不再渲染多因子对比图。以下函数保留导出供潜在复用。
 */
export async function renderCohortGroupReturns() {
  const el = document.getElementById("cohortGroupReturns");
  const noteEl = document.getElementById("cohortGrNote");
  if (!el) return;
  const r = state.rolling[state.index];
  const sel = document.getElementById("cohortSelect");
  if (!r || !r.cohorts || !sel || !sel.value) { el.innerHTML = ""; return; }
  const scope = document.getElementById("rollingScope").value;
  const currentDate = r.cohorts.length ? r.cohorts[r.cohorts.length - 1].cohort_date : sel.value;
  const targetDate = scope === "current" ? currentDate : sel.value;
  const c = r.cohorts.find((x) => x.cohort_date === targetDate);
  if (!c) { el.innerHTML = ""; return; }
  const freqSel = document.getElementById("cohortGrFreq");
  const pctSel = document.getElementById("cohortGrPct");
  const freq = freqSel ? freqSel.value : "W";
  const topPct = pctSel ? pctSel.value : "0.2";
  const factors = c.selected.slice(0, 12); // 图例最多 12 个因子，避免糊成一团
  if (noteEl) {
    noteEl.textContent = `cohort ${targetDate} · ${factors.length}/${c.selected.length} 个因子（按筛选IC排序取前12） · 每期 Top ${Math.round(topPct*100)}% 做多 − Bottom ${Math.round(topPct*100)}% 做空`;
  }
  if (!factors.length) { el.innerHTML = ""; return; }
  Plotly.react(el, [], {...LAYOUT, title: "加载中..."}, {responsive: true});
  const results = await Promise.all(
    factors.map((f) => api.factorGroupReturns(state.index, f.name, freq, topPct).catch(() => null))
  );
  // 所有因子共用时间轴（取最长的一条；缺失日当 0 处理会在对冲语义下失真，这里直接对齐到最长序列）
  let dates = [];
  for (const d of results) if (d && !d.error && d.dates.length > dates.length) dates = d.dates;
  const dateIdx = new Map(dates.map((x, i) => [x, i]));
  const traces = [];
  const POS_COLOR = "rgba(220,38,38,.85)";   // 正收益 = 红（A股习惯）
  const NEG_COLOR = "rgba(22,163,74,.85)";   // 负收益 = 绿
  factors.forEach((f, i) => {
    const d = results[i];
    if (!d || d.error) return;
    const y = new Array(dates.length).fill(null);
    d.dates.forEach((x, j) => { const k = dateIdx.get(x); if (k != null) y[k] = d.rets_pct[j]; });
    const yPos = y.map((v) => (v != null && v > 0 ? v : null));
    const yNeg = y.map((v) => (v != null && v <= 0 ? v : null));
    const ic = c.selected.find((s) => s.name === f.name)?.ic;
    const label = ic == null ? f.name : `${f.name}(${ic > 0 ? "+" : ""}${ic.toFixed(3)})`;
    const per = freq === "W" ? "周" : "日";
    traces.push({
      type: "bar", name: label, x: dates, y: yPos,
      marker: {color: POS_COLOR},
      hovertemplate: `%{fullData.name}<br>${per} %{x}: +%{y:.2f}%<extra></extra>`,
      offsetgroup: i, legendgroup: label,
    });
    traces.push({
      type: "bar", name: label, x: dates, y: yNeg,
      marker: {color: NEG_COLOR},
      hovertemplate: `%{fullData.name}<br>${per} %{x}: %{y:.2f}%<extra></extra>`,
      offsetgroup: i, legendgroup: label, showlegend: false,
    });
  });
  if (!traces.length) {
    Plotly.react(el, [], {...LAYOUT, title: "无数据"}, {responsive: true});
    return;
  }
  Plotly.react(el, traces, {
    ...LAYOUT,
    title: `入选因子多空收益（${freq === "W" ? "按周" : "按天"}，Top${Math.round(topPct*100)}% − Bottom${Math.round(topPct*100)}%，%）`,
    barmode: "group",
    height: 460,
    margin: {...LAYOUT.margin, b: 90, t: 50},
    legend: {font: {family: LAYOUT.font.family, size: 10}, orientation: "h", y: -0.18},
    xaxis: {type: "category", tickangle: 45, tickfont: {family: LAYOUT.font.family, size: 9}, gridcolor: "#e6ecf3", automargin: true, nticks: Math.min(24, dates.length)},
    yaxis: {...LAYOUT.yaxis, title: "多空收益 %", zeroline: true, zerolinecolor: "#64748b"},
  }, {responsive: true});
}

/** 渲染当前选中 cohort 的入选因子明细表（按 60 日 IC 均值排序）。 */
export function renderCohortTable() {
  const r = state.rolling[state.index];
  const sel = document.getElementById("cohortSelect");
  if (!r || !r.cohorts || !sel.value) {
    document.getElementById("cohortTable").innerHTML = "";
    return;
  }
  const scope = document.getElementById("rollingScope").value;
  const currentDate = r.cohorts.length ? r.cohorts[r.cohorts.length - 1].cohort_date : sel.value;
  const targetDate = scope === "current" ? currentDate : sel.value;
  sel.disabled = scope === "current";
  if (sel.value !== targetDate) sel.value = targetDate;
  const c = r.cohorts.find((x) => x.cohort_date === targetDate);
  if (!c) return;
  const sort = state.cohortSort || {col: "ic", dir: -1};
  const rows = c.selected.slice();
  if (sort.col === "ic") {
    rows.sort((a, b) => {
      const va = a.ic == null ? -1e9 : a.ic;
      const vb = b.ic == null ? -1e9 : b.ic;
      return sort.dir === 1 ? va - vb : vb - va;
    });
  }
  const arrow = sort.col === "ic" ? (sort.dir === 1 ? "▲" : "▼") : "↕";
  const body = rows.map((s, i) => {
    const ic = s.ic;
    const cls = ic == null ? "" : (Math.abs(ic) >= IC_FAIL ? (ic > 0 ? "pos" : "neg") : "");
    const dirTxt = ic == null ? "–" : (ic > 0 ? "正向" : "反向");
    return html`<tr>
      <td>${i + 1}</td>
      <td><a class="factor-jump" data-factor="${s.name}" href="#">${s.name}</a></td>
      <td><span style="color:${famColor(s.family)}">●</span> ${famLabel(s.family)}</td>
      <td class="${cls}">${fmtN(ic, 4)}</td>
      <td>${dirTxt}</td>
    </tr>`;
  }).join("");
  document.getElementById("cohortTable").innerHTML = html`<table class="ctable"><thead><tr>
    <th>#</th><th>因子</th><th>主族</th>
    <th data-sort="ic" class="sortable" title="点击按 60 日 IC 均值排序">筛选IC(60日均值) ${arrow}</th>
    <th>方向</th>
  </tr></thead><tbody>${raw(body)}</tbody></table>`;
  const noteEl = document.getElementById("cohortTableNote");
  if (noteEl) {
    noteEl.textContent = scope === "current"
      ? `当前显示最新 cohort（${currentDate}）的入选因子，与热力图“当前周期保留”保持一致。`
      : "点击因子名称，可选择跳转到「单日横截面」或「因子生命周期」页面";
  }
}

function sortCohort(col) {
  const s = state.cohortSort || {col: "ic", dir: -1};
  if (s.col === col) s.dir = -s.dir;
  else { s.col = col; s.dir = -1; }
  state.cohortSort = s;
  renderCohortTable();
}

// ---- 因子跳转菜单（Page D 专用，避免与全局 factorMenu 冲突） ----
let menuEl = null;
let closeHandler = null;

function openFactorMenu(name, x, y, onJumpA, onJumpE) {
  if (!menuEl) {
    menuEl = document.createElement("div");
    menuEl.className = "factor-jump-menu";
    document.body.appendChild(menuEl);
  }
  menuEl.innerHTML = html`<div class="fjm-title">跳转到：${name}</div>
    <button data-act="A" class="fjm-item">📊 单日横截面</button>
    <button data-act="E" class="fjm-item">🩺 因子生命周期</button>`;
  menuEl.style.display = "block";
  menuEl.style.left = x + "px";
  menuEl.style.top = y + "px";
  requestAnimationFrame(() => {
    const r = menuEl.getBoundingClientRect();
    if (r.right > window.innerWidth) menuEl.style.left = (window.innerWidth - r.width - 8) + "px";
    if (r.bottom > window.innerHeight) menuEl.style.top = (window.innerHeight - r.height - 8) + "px";
  });
  menuEl.querySelectorAll("button").forEach((b) => {
    b.onclick = (ev) => {
      ev.stopPropagation();
      closeFactorMenu();
      if (b.dataset.act === "A") onJumpA(name);
      else onJumpE(name);
    };
  });
  if (closeHandler) document.removeEventListener("click", closeHandler);
  closeHandler = (e) => { if (!menuEl.contains(e.target)) closeFactorMenu(); };
  setTimeout(() => document.addEventListener("click", closeHandler), 0);
}

function closeFactorMenu() {
  if (menuEl) menuEl.style.display = "none";
  if (closeHandler) {
    document.removeEventListener("click", closeHandler);
    closeHandler = null;
  }
}
