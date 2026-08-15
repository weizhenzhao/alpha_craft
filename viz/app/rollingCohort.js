// 滚动建模因子筛选（热图 + cohort 表）
/** @typedef {import('./types.js').RollingData} RollingData */
/** @typedef {import('./types.js').Cohort} Cohort */
/** @typedef {import('./types.js').CohortHandlers} CohortHandlers */
import {state} from "./state.js";
import {api} from "./api.js";
import {FAM_ORDER, LAYOUT, ROLL_WIN_D, IC_FAIL} from "./constants.js";
import {html, raw, fmtN, famColor, groupByFamily} from "./utils.js";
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
  const fams = FAM_ORDER.filter((f) => g[f]);
  const scope = document.getElementById("rollingScope").value;
  const everSel = new Set();
  if (scope === "selected") cohorts.forEach((c) => c.selected.forEach((s) => everSel.add(s.col)));
  const facRows = [];
  const famSpans = [];
  let cursor = 0;
  for (const fam of fams) {
    const fs = g[fam].filter((f) => scope !== "selected" || everSel.has(f.col));
    if (!fs.length) continue;
    famSpans.push({fam, start: cursor, count: fs.length});
    for (const f of fs) facRows.push(f);
    cursor += fs.length;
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
  const famAnnot = famSpans.map((sp) => ({
    x: -0.6, y: sp.start + sp.count / 2 - 0.5, xref: "x", yref: "y",
    text: sp.fam, showarrow: false, font: {family: LAYOUT.font.family, size: 10, color: famColor(sp.fam)}, textangle: -90,
  }));
  const traces = [{
    type: "heatmap", z, x: cohortSelectates, y: facRows.map((f) => f.name),
    colorscale: [[0, "#ff7b72"], [0.5, "#3a4452"], [1, "#7ee787"]],
    zmin: -0.08, zmax: 0.08,
    hovertemplate: "%{y} @ %{x}<br>60日IC=%{z:.4f}<extra></extra>",
    showscale: true,
    colorbar: {title: {text: "60日IC", font: {family: LAYOUT.font.family}}, orientation: "h", x: 0.5, xanchor: "center",
      y: -0.22, yanchor: "top", len: 0.5, thickness: 14, tickfont: {family: LAYOUT.font.family, size: 10}},
  }];
  if (selX.length) {
    traces.push({
      type: "scatter", x: selX.map((i) => cohortSelectates[i]), y: selY.map((i) => facRows[i].name),
      mode: "markers",
      marker: {symbol: "square-open", size: 13, color: "#000000", line: {width: 2, color: "#000"}},
      hoverinfo: "skip", showlegend: false,
    });
  }
  Plotly.react(el, traces, {
    ...LAYOUT, width: chartW, height: chartH,
    title: `${state.summary[state.index].label} · 周度 cohort × 因子（60日滚动IC，黑框=当次入选建模）`,
    margin: {...LAYOUT.margin, l: 150, b: 120, t: 60, r: 30},
    xaxis: {type: "category", tickangle: 45, tickfont: {family: LAYOUT.font.family, size: 9}, gridcolor: "#2d3a4d", automargin: true, nticks: Math.min(20, cohortSelectates.length)},
    yaxis: {type: "category", autorange: "reversed", tickfont: {family: LAYOUT.font.family, size: 8}, gridcolor: "#2d3a4d", automargin: true},
    shapes: famBoundaries, annotations: famAnnot,
  }, {responsive: false, displayModeBar: true});
  const sm = r.screen_mode || "ic";
  const metaTxt = sm === "lifecycle"
    ? `共 ${cohorts.length} 次 cohort · 生命周期筛选(仅 healthy) · 筛选窗口${r.life_win || 60}日 · 训练窗口250日 · 偏离阈值 ${r.life_kthr || 1.5}σ · 持续${r.life_dur || 20}天 · unknown 回退 |IC|>0.02`
    : `共 ${cohorts.length} 次 cohort · IC 筛选 · 筛选窗口60日 · 训练窗口250日 · 阈值 |IC|>0.02`;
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

/** 渲染当前选中 cohort 的入选因子明细表（按 60 日 IC 均值排序）。 */
export function renderCohortTable() {
  const r = state.rolling[state.index];
  const sel = document.getElementById("cohortSelect");
  if (!r || !r.cohorts || !sel.value) {
    document.getElementById("cohortTable").innerHTML = "";
    return;
  }
  const c = r.cohorts.find((x) => x.cohort_date === sel.value);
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
      <td><span style="color:${famColor(s.family)}">●</span> ${s.family}</td>
      <td class="${cls}">${fmtN(ic, 4)}</td>
      <td>${dirTxt}</td>
    </tr>`;
  }).join("");
  document.getElementById("cohortTable").innerHTML = html`<table class="ctable"><thead><tr>
    <th>#</th><th>因子</th><th>主族</th>
    <th data-sort="ic" class="sortable" title="点击按 60 日 IC 均值排序">筛选IC(60日均值) ${arrow}</th>
    <th>方向</th>
  </tr></thead><tbody>${raw(body)}</tbody></table>`;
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
