// 因子生命周期监控（带宽法 / CUSUM / 联合检测）
/** @typedef {import('./types.js').LifeResult} LifeResult */
/** @typedef {import('./types.js').CusumResult} CusumResult */
/** @typedef {import('./types.js').LifeStatus} LifeStatus */
import {state} from "./state.js";
import {FAM_ORDER, ST_COLOR, ST_TAG} from "./constants.js";
import {groupByFamily} from "./utils.js";
import {rollingStats, baseSeries, worse} from "./stats.js";
import {renderLifecycleChart, renderCumIc, renderLifecycleBar, alignLifecycle} from "./lifecycleChart.js";

// ---- 因子下拉 ----
/** 重建生命周期页的因子下拉，按主族分组。 */
export function buildLifecycleFactorSelect() {
  const sel = document.getElementById("lifecycleFactor");
  sel.innerHTML = "";
  const g = groupByFamily(state.factors);
  for (const fam of FAM_ORDER) {
    if (!g[fam]) continue;
    const og = document.createElement("optgroup");
    og.label = fam;
    for (const f of g[fam]) {
      const o = document.createElement("option");
      o.value = f.name;
      o.textContent = f.name;
      og.appendChild(o);
    }
    sel.appendChild(og);
  }
  sel.value = state.lifecycleFactor || "alpha046";
}

/** 初始化生命周期页：因子下拉、4 个滑块（窗口/阈值/持续天数/监控点）、方法切换。 */
export function initLifecycle() {
  buildLifecycleFactorSelect();
  const onSlider = (id, valId, fn) => {
    const el = document.getElementById(id);
    el.oninput = () => {
      document.getElementById(valId).textContent = el.value;
      fn();
    };
  };
  onSlider("lifecycleWin", "lifecycleWinVal", renderLifecycle);
  onSlider("lifecycleThr", "lifecycleThrVal", renderLifecycle);
  onSlider("lifecycleDur", "lifecycleDurVal", renderLifecycle);
  onSlider("lifecycleDay", "lifecycleDayVal", renderLifecycle);
  document.getElementById("lifecycleFactor").onchange = renderLifecycle;
  document.querySelectorAll("#lifecycleMethod button").forEach((b) => {
    b.onclick = () => {
      document.querySelectorAll("#lifecycleMethod button").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      renderLifecycle();
    };
  });
  window.addEventListener("resize", alignLifecycle);
}

// ---- 带宽法生命周期 ----
/**
 * 带宽法生命周期检测：滚动 IC 均值偏离基准 kThrσ 且持续 durDays 天 → warning/degraded/failed。
 * @param {string} factorName @param {number} win @param {number} kThr @param {number} durDays
 * @returns {LifeResult|null}
 */
function computeLife(factorName, win, kThr, durDays) {
  const s = state.icCache && state.icCache[factorName];
  if (!s) return null;
  const ic = s.rank_ic, dates = s.dates, n = ic.length;
  const roll = rollingStats(ic, win);
  const rollStd = rollingStats(roll.mean, 250);   // 滚动均值的实测 std（含自相关）
  const baseMean = baseSeries(roll.mean, 250);     // 滚动基准
  const status = new Array(n).fill("healthy");
  let warnStreak = 0, degrStreak = 0;
  for (let i = 0; i < n; i++) {
    if (roll.mean[i] == null || baseMean[i] == null || rollStd.std[i] == null) continue;
    const lb = baseMean[i] - kThr * rollStd.std[i];
    const lb2 = baseMean[i] - 1.5 * rollStd.std[i];
    const absLow = Math.abs(roll.mean[i]) < 0.02;
    if (absLow || roll.mean[i] < lb2) { degrStreak++; warnStreak = 0; }
    else if (roll.mean[i] < lb) { warnStreak++; degrStreak = 0; }
    else { warnStreak = 0; degrStreak = 0; }
    let st = "healthy";
    if (absLow && degrStreak >= durDays) st = "failed";
    else if (degrStreak >= durDays) st = "degraded";
    else if (warnStreak >= Math.max(5, durDays / 2)) st = "warning";
    else if (warnStreak > 0 || degrStreak > 0) st = "warning";
    status[i] = st;
  }
  return {dates, ic, rollMean: roll.mean, icStd: roll.std, rollStd: rollStd.std, baseMean, status};
}

// ---- CUSUM 检测 ----
/**
 * CUSUM 检测：累积 (滚动IC - 基准) 的负向偏离，对缓慢失效更灵敏。
 * @param {string} factorName @param {number} win @param {number} kThr @param {number} durDays
 * @returns {CusumResult|null}
 */
function cusumDetect(factorName, win, kThr, durDays) {
  const s = state.icCache && state.icCache[factorName];
  if (!s) return null;
  const ic = s.rank_ic, dates = s.dates, n = ic.length;
  const roll = rollingStats(ic, win);
  const baseMean = baseSeries(roll.mean, 250);
  const cs = new Array(n).fill(null), status = new Array(n).fill("healthy");
  let c = 0, streak = 0;
  const thr = 0.02;
  for (let i = 0; i < n; i++) {
    if (roll.mean[i] == null || baseMean[i] == null) { cs[i] = c; continue; }
    c = Math.min(0, c + (roll.mean[i] - baseMean[i]));
    cs[i] = c;
    if (c < -thr * kThr) streak++; else streak = 0;
    let st = "healthy";
    if (Math.abs(roll.mean[i]) < 0.02 && streak >= durDays) st = "failed";
    else if (streak >= durDays) st = "degraded";
    else if (c < -thr * kThr * 0.6) st = "warning";
    status[i] = st;
  }
  return {dates, ic, rollMean: roll.mean, icStd: roll.std, rollStd: null, baseMean, status, cusum: cs};
}

// ---- 主渲染 ----
/**
 * 渲染生命周期页：根据当前方法（band/cusum/combo）计算状态序列，
 * 输出 KPI 卡片 + 生命周期图 + 状态条 + 累计 IC 曲线。
 */
export function renderLifecycle() {
  const name = document.getElementById("lifecycleFactor").value;
  const win = parseInt(document.getElementById("lifecycleWin").value);
  const kThr = parseFloat(document.getElementById("lifecycleThr").value);
  const durDays = parseInt(document.getElementById("lifecycleDur").value);
  const method = document.querySelector("#lifecycleMethod button.active").dataset.m;
  renderLifecycleLogic(method);
  let r;
  if (method === "cusum") r = cusumDetect(name, win, kThr, durDays);
  else r = computeLife(name, win, kThr, durDays);
  if (method === "combo") {
    const r2 = cusumDetect(name, win, kThr, durDays);
    if (r && r2) for (let i = 0; i < r.status.length; i++) r.status[i] = worse(r.status[i], r2.status[i]);
  }
  if (!r) {
    document.getElementById("lifecycleKpis").innerHTML = "";
    document.getElementById("lifecycleChart").innerHTML = '<div class="err">无该因子 IC 数据</div>';
    return;
  }
  const {cur, startIdx} = clampLifecycleDay(r);
  renderLifecycleKpis(r, cur, win, kThr);
  renderLifecycleChart(r, startIdx, cur, name, method, kThr);
  renderLifecycleBar(r, startIdx, cur);
  renderCumIc(r, startIdx, cur);
}

function renderLifecycleLogic(method) {
  const el = document.getElementById("lifecycleLogic");
  if (method === "band") {
    el.innerHTML = "<b>标准差带宽法</b>：带宽分母用<b>滚动 IC 均值自身的实测 std</b>（含自相关，约 σ/√N_eff），而非日 IC std。日 IC std≈0.065 会让带宽≈±0.1，因子失效（IC→0）永远碰不到下界；滚动均值 std≈0.009~0.013，IC 从 0.045 跌到 0 时 Z≈-5，立刻触发。基准用<b>滚动 250 日均值</b>（非上线初期），避免顺境锚定误伤。";
  } else if (method === "cusum") {
    el.innerHTML = "<b>CUSUM 检验</b>：累积 (滚动IC - 基准) 的负向偏离，对缓慢失效更灵敏、延迟更低；缺点是对突发噪声也可能累积，需配合持续天数确认。";
  } else {
    el.innerHTML = "<b>联合检测</b>：带宽法 + CUSUM 取两者状态的较严重者，降低误报。";
  }
}

function clampLifecycleDay(r) {
  const lifecycleDay = document.getElementById("lifecycleDay");
  lifecycleDay.max = r.dates.length - 1;
  if (+lifecycleDay.value > +lifecycleDay.max) lifecycleDay.value = lifecycleDay.max;
  const startIdx = Math.max(0, r.dates.findIndex((d) => d >= "2025-01-01"));
  lifecycleDay.min = startIdx;
  if (+lifecycleDay.value < startIdx) lifecycleDay.value = startIdx;
  document.getElementById("lifecycleDayVal").textContent = lifecycleDay.value;
  const cur = Math.min(r.dates.length - 1, +lifecycleDay.value);
  return {cur, startIdx};
}

function renderLifecycleKpis(r, cur, win, kThr) {
  const icNow = r.ic[cur], rollNow = r.rollMean[cur], baseNow = r.baseMean[cur];
  const stdNow = r.rollStd ? r.rollStd[cur] : null;
  const z = (rollNow != null && baseNow != null && stdNow != null && stdNow > 1e-9)
    ? (rollNow - baseNow) / stdNow : null;
  const icir = (r.icStd && r.icStd[cur] != null && r.icStd[cur] > 1e-9 && rollNow != null)
    ? rollNow / r.icStd[cur] : null;
  const stNow = r.status[cur];
  const stTag = ST_TAG[stNow] || ["info", "–"];
  document.getElementById("lifecycleKpis").innerHTML = [
    kpi("当日 IC", icNow, icNow == null ? "–" : (icNow >= 0 ? "正向" : "负向"),
      icNow == null ? "info" : (icNow >= 0 ? "good" : "bad")),
    kpi("滚动 IC 均值", rollNow, `${win} 日窗口`, "info"),
    kpi("历史 IC 均值", baseNow, "滚动 250 日基准", "info"),
    kpi("Z-Score", z, z == null ? "–" : (Math.abs(z) < kThr ? "正常" : (z < 0 ? "偏离下界" : "偏离上界")),
      z == null ? "info" : (Math.abs(z) < kThr ? "good" : "bad")),
    kpi("ICIR", icir, icir == null ? "–" : (icir > 0.5 ? "Good" : icir > 0 ? "一般" : "差"),
      icir == null ? "info" : (icir > 0.5 ? "good" : icir > 0 ? "warn" : "bad")),
    kpi("状态", null, stTag[1], stTag[0], true),
  ].join("");
}

function kpi(lab, val, tag, cls, isStatus) {
  const v = isStatus ? "" : (val == null ? "–" : (Math.abs(val) >= 0.1 ? val.toFixed(3) : val.toFixed(4)));
  return `<div class="kpi"><div class="lab">${lab}</div><div class="val ${isStatus ? cls : ""}">${isStatus ? tag.split(" ")[0] : v}</div><div class="tag ${cls}">${tag}</div></div>`;
}
