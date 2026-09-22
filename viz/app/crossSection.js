// 单日横截面 + 模型选股（SHAP 在 crossSectionShap.js）
/** @typedef {import('./types.js').Factor} Factor */
/** @typedef {import('./types.js').CrossData} CrossData */
/** @typedef {import('./types.js').CrossRow} CrossRow */
/** @typedef {import('./types.js').QuintileRow} QuintileRow */
import {state} from "./state.js";
import {api} from "./api.js";
import {LAYOUT, UP_COLOR, DOWN_COLOR} from "./constants.js";
import {
  html, raw, fmtN, fmtPctRaw, pillClass, groupByFamily,
  signClass, signedPct, famLabel, familyOrder,
} from "./utils.js";
import {showStockModal} from "./stockModal.js";
import {renderCrossSectionShap} from "./crossSectionShap.js";

function bindStockLinks(el) {
  el.querySelectorAll(".stock-link").forEach((a) => {
    a.onclick = () => showStockModal(a.dataset.code, a.textContent);
  });
}

// ---- 因子下拉 ----
/**
 * 重建横截面页的因子下拉，按主族分组。
 * @param {Set<string>|null} healthySet - 仅显示健康因子；null/空集 = 显示全部
 */
export function buildCrossSectionFactorSelect(healthySet) {
  const sel = document.getElementById("crossSectionFactor");
  const prev = sel.value;
  sel.innerHTML = "";
  const g = groupByFamily(state.factors);
  const useSet = healthySet && healthySet.size > 0;
  let first = null;
  for (const fam of familyOrder(g)) {
    const fs = useSet ? g[fam].filter((f) => healthySet.has(f.name)) : g[fam];
    if (!fs.length) continue;
    const og = document.createElement("optgroup");
    og.label = famLabel(fam);
    for (const f of fs) {
      const o = document.createElement("option");
      o.value = f.name;
      o.textContent = f.name;
      og.appendChild(o);
      if (!first) first = f.name;
    }
    sel.appendChild(og);
  }
  sel.value = (prev && (!useSet || healthySet.has(prev))) ? prev : (first || "alpha046");
  sel.onchange = renderCrossSection;
}

// ---- 健康因子列表 ----
/** 拉取并应用健康因子列表，更新下拉与徽章。无日期时清空。 */
export async function refreshCrossSectionFactors() {
  const date = document.getElementById("crossSectionDate").value;
  const badge = document.getElementById("crossSectionHealthyBadge");
  if (!date) {
    if (badge) badge.textContent = "";
    buildCrossSectionFactorSelect(null);
    return;
  }
  if (badge) {
    badge.className = "pill warn";
    badge.textContent = "加载健康因子...";
  }
  try {
    const d = await api.healthyFactors(state.index, date);
    if (d && d.factors) {
      buildCrossSectionFactorSelect(new Set(d.factors));
      if (badge) {
        badge.className = "pill good";
        badge.textContent = `仅 healthy ${d.n_healthy}/${d.n_total} · 训练日 ${d.train_date}`;
      }
      return;
    }
  } catch (e) { /* 静默回退到全量 */ }
  buildCrossSectionFactorSelect(null);
  if (badge) badge.textContent = "";
}

// ---- 日期下拉 ----
/** 加载当前股票池的可用交易日，按月分组倒序填充日期下拉。 */
export async function loadCrossSectionDates() {
  const sel = document.getElementById("crossSectionDate");
  const cur = sel.value;
  sel.innerHTML = "";
  let dates = [];
  try {
    const d = await api.dates(state.index);
    dates = Array.isArray(d) ? d : [];
  } catch (e) {
    console.error("loadCrossSectionDates", e);
  }
  const byMonth = {};
  for (const x of dates) {
    const m = x.date.slice(0, 7);
    (byMonth[m] = byMonth[m] || []).push(x);
  }
  for (const m of Object.keys(byMonth).sort().reverse()) {
    const og = document.createElement("optgroup");
    og.label = m;
    for (let i = byMonth[m].length - 1; i >= 0; i--) {
      const x = byMonth[m][i];
      const o = document.createElement("option");
      o.value = x.date;
      o.textContent = x.date + (x.has_return ? "" : " (末日·持仓收益待更新)");
      og.appendChild(o);
    }
    sel.appendChild(og);
  }
  const last = state.summary[state.index]?.last_date || "";
  sel.value = cur || last || "";
  if (!sel.value) sel.value = last;
}

// ---- 日期变化：先按当前因子立刻重画，再异步刷新健康因子 ----
/** 日期切换：先立刻按当前因子重画横截面，再异步刷新健康因子列表（避免表格看起来没随日期变）。 */
export async function onCrossSectionDateChange() {
  renderCrossSection();
  const prev = document.getElementById("crossSectionFactor").value;
  await refreshCrossSectionFactors();
  if (document.getElementById("crossSectionFactor").value !== prev) renderCrossSection();
}

// ---- IC 缓存加载 ----
/** 加载当前股票池的 IC 时序缓存（{factorName -> {dates, rank_ic}}），写入 state.icCache。 */
export async function loadICCache() {
  state.icCache = await api.ic(state.index);
}

// ---- 主渲染 ----
/**
 * 渲染横截面页：模型选股表 + SHAP 归因 + 5 分组柱图 + Top10/Bottom10 表。
 * 用 crossSectionSeq 序号防止旧请求覆盖新数据。
 */
export function renderCrossSection() {
  const date = document.getElementById("crossSectionDate").value;
  const factor = document.getElementById("crossSectionFactor").value;
  if (!date || !factor) return;
  const seq = ++state.crossSectionSeq;
  renderCrossSectionModelPicks(date);
  renderCrossSectionShap(date);
  const badge = document.getElementById("crossSectionIcBadge");
  badge.className = "pill";
  badge.textContent = "加载中...";
  const cap = document.getElementById("crossSectionTableCap");
  if (cap) cap.textContent = `${factor} · 持仓日 ${date} · 加载中...`;
  api.cross(state.index, date, factor)
    .then((d) => {
      if (seq !== state.crossSectionSeq) return;
      if (d.error) {
        document.getElementById("crossSectionNote").innerHTML = `<span class="err">${d.error}</span>`;
        document.getElementById("crossSectionTopTable").innerHTML = "";
        document.getElementById("crossSectionFullTable").innerHTML = "";
        if (cap) cap.textContent = "";
        Plotly.purge("crossSectionQuintile");
        badge.textContent = "";
        return;
      }
      const note = document.getElementById("crossSectionNote");
      const sigTxt = d.signal_date ? ` · 信号日 ${d.signal_date} 收盘因子` : "";
      if (!d.has_return) {
        note.innerHTML = `<span class="err">该持仓日收益尚未入库（末日），持仓日涨跌幅列显示"待更新"。${sigTxt}</span>`;
      } else {
        note.textContent = `共 ${d.n_stocks} 只股票 · 信号日 ${d.signal_date} 因子 → 持仓日 ${d.hold_date} 收益 · IC=${fmtN(d.ic)} · RankIC=${fmtN(d.rank_ic)}`;
      }
      badge.className = `pill ${d.rank_ic == null ? "warn" : pillClass(d.rank_ic)}`;
      badge.textContent = `RankIC ${fmtN(d.rank_ic)}`;
      if (cap) cap.textContent = `${d.factor} · 持仓日 ${d.hold_date} · 信号日 ${d.signal_date} · 共 ${d.n_stocks} 只`;
      renderQuintile(d.quintile, !d.has_return);
      renderCrossTables(d);
    })
    .catch((e) => {
      if (seq !== state.crossSectionSeq) return;
      document.getElementById("crossSectionNote").innerHTML = `<span class="err">加载失败: ${e.message}</span>`;
    });
}

// ---- 5 分组柱状图 ----
function renderQuintile(quintile, noReturn) {
  const el = document.getElementById("crossSectionQuintile");
  if (noReturn || !quintile || !quintile.length) {
    try { Plotly.purge(el); } catch (e) {}
    el.innerHTML = '<div class="loading">该持仓日收益尚未入库（末日），无法计算分组收益。请选有持仓收益的持仓日。</div>';
    return;
  }
  try { Plotly.purge(el); } catch (e) {}
  el.innerHTML = "";
  const x = quintile.map((q) => `${q.group} (${q.count}只)`);
  const y = quintile.map((q) => q.mean_ret_pct);
  const colors = y.map((v) => (v >= 0 ? UP_COLOR : DOWN_COLOR));
  const trace = {
    type: "bar", x, y, marker: {color: colors},
    text: y.map((v) => (v >= 0 ? "+" : "") + v.toFixed(3) + "%"),
    textposition: "outside", textfont: {size: 10, color: "#9fb2c4"},
    width: Array(quintile.length).fill(0.6),
  };
  const layout = {
    ...LAYOUT,
    title: "5 分组平均持仓日收益（Q1=因子值最高 → Q5=最低）",
    barmode: "group",
    xaxis: {type: "category", gridcolor: "#2d3a4d", tickfont: {size: 11}},
    yaxis: {...LAYOUT.yaxis, title: "持仓日平均涨跌幅 %", zeroline: true},
    showlegend: false,
  };
  try {
    Plotly.react(el, [trace], layout, {responsive: true});
  } catch (e) {
    el.innerHTML = `<div class="err">绘图失败: ${e.message}<br>分组数据: ${JSON.stringify(quintile)}</div>`;
  }
}

// ---- Top10 + Bottom10 / 全量表 ----
function renderCrossTables(d) {
  const rows = d.rows || [];
  const n = rows.length;
  const top = rows.slice(0, 10).map((r, i) => ({...r, rank: i + 1, band: "top"}));
  const bot = rows.slice(-10).map((r, i) => ({...r, rank: n - 10 + i + 1, band: "bot"}));
  renderTable("crossSectionTopTable", top.concat(bot), d.has_return, {splitAfter: 10, n});
  renderTable("crossSectionFullTable", rows.map((r, i) => ({...r, rank: i + 1})), d.has_return, null);
}

function renderTable(id, rows, hasReturn, opt) {
  const el = document.getElementById(id);
  if (!rows.length) { el.innerHTML = ""; return; }
  const head = html`<table><thead><tr>
    <th class="l">#</th><th class="l">代码</th><th class="l">名称</th><th class="l">行业</th><th>因子值</th>
    ${hasReturn ? raw("<th>持仓日涨跌幅</th>") : raw("")}
  </tr></thead><tbody>`;
  const body = rows.map((r, i) => {
    const split = (opt && opt.splitAfter && i === opt.splitAfter)
      ? html`<tr class="split"><td class="l" colspan="${hasReturn ? 6 : 5}">—— 以下为因子值最低 10 只（全市场第 ${opt.n - 9}–${opt.n} 名）——</td></tr>`
      : "";
    const rk = r.rank != null ? r.rank : (i + 1);
    const retCell = hasReturn
      ? html`<td class="${signClass(r.ret)}">${r.ret == null ? "待更新" : fmtPctRaw(r.ret)}</td>`
      : raw("");
    return split + html`<tr>
      <td class="l">${rk}</td><td class="l">${r.code}</td>
      <td class="l">${r.name || ""}</td><td class="l">${r.industry || ""}</td>
      <td>${fmtN(r.factor, 4)}</td>${retCell}
    </tr>`;
  }).join("");
  el.innerHTML = head + body + "</tbody></table>";
}

// ---- 模型选股表 ----
function renderCrossSectionModelPicks(date) {
  const noteEl = document.getElementById("crossSectionPicksNote");
  const el = document.getElementById("crossSectionPicks");
  noteEl.textContent = "加载模型选股...";
  el.innerHTML = "";
  api.modelPicks(state.index, date)
    .then((d) => {
      if (d.error) {
        noteEl.innerHTML = `<span class="err">${d.error}</span>`;
        el.innerHTML = "";
        return;
      }
      if (d.predict_syncing) {
        noteEl.innerHTML = `信号日 <b>${d.signal_date}</b> 收盘后预测 · 持仓日 <b>${d.hold_date}</b> 持仓 · <span class="pill warn">预测文件落后于数据，正在后台重算…约1分钟后自动刷新</span>`;
        pollPredictSync(date);
      }
      const portStr = d.portfolio_ret == null ? "（当日收益待更新）" : signedPct(d.portfolio_ret);
      const portCls = signClass(d.portfolio_ret);
      noteEl.innerHTML = `信号日 <b>${d.signal_date}</b> 收盘后预测 · 持仓日 <b>${d.hold_date}</b> 持仓 · 组合持仓日收益 <b class="${portCls}">${portStr}</b> · 共 ${d.n} 只`;
      const body = (d.picks || []).map((p, i) => html`<tr>
        <td>${i + 1}</td><td>${p.code}</td>
        <td class="l"><a class="stock-link" data-code="${p.code}">${p.name || ""}</a></td>
        <td>${p.industry || ""}</td>
        <td class="${signClass(p.pred)}">${p.pred == null ? "–" : signedPct(p.pred)}</td>
        <td class="${signClass(p.ret)}">${p.ret == null ? "待更新" : signedPct(p.ret)}</td>
        <td>${p.mcap == null ? "–" : p.mcap.toLocaleString()}</td>
      </tr>`).join("");
      el.innerHTML = html`<table class="ctable"><thead><tr>
        <th>#</th><th>代码</th><th class="l">名称</th><th>行业</th>
        <th>预测涨幅</th><th>持仓日实际涨幅</th><th>总市值(万元)</th>
      </tr></thead><tbody>${raw(body)}</tbody></table>`;
      bindStockLinks(el);
    })
    .catch((e) => {
      noteEl.innerHTML = `<span class="err">加载失败: ${e.message}</span>`;
    });
}

// predict 自愈轮询：后端重算完成后自动重渲染选股表
let _predSyncTimer = null;
function pollPredictSync(date) {
  if (_predSyncTimer) return;
  _predSyncTimer = setInterval(async () => {
    let s;
    try { s = await api.predictSyncStatus(); } catch (e) { return; }
    if (!s || s.running) return;
    clearInterval(_predSyncTimer);
    _predSyncTimer = null;
    renderCrossSectionModelPicks(date);   // 重算完成，重新拉取
  }, 5000);
}
