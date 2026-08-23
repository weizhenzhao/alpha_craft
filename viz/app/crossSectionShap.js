// Page A 的 SHAP 归因：表格 + 卡片网格
import {state} from "./state.js";
import {api} from "./api.js";
import {html, raw, signClass, signedPct, famColor, famLabel} from "./utils.js";

const RANK_LAB = ["贡献最大", "第二大", "第三大"];

function shapCell(f) {
  if (!f) return "–";
  const cls = f.shap_pct >= 0 ? "pos" : "neg";
  const sign = f.shap_pct >= 0 ? "+" : "";
  const mean = f.meaning ? html`<div class="fm">${f.meaning}</div>` : raw("");
  return html`<div class="shap-cell">
    <div class="fn">${f.name}</div>
    <div class="fm">${famLabel(f.family)}</div>
    ${mean}
    <div class="${cls}">${sign}${f.shap_pct.toFixed(4)}%</div>
  </div>`;
}

export function renderCrossSectionShap(date) {
  const noteEl = document.getElementById("crossSectionShapNote");
  const tableEl = document.getElementById("crossSectionShapTable");
  const gridEl = document.getElementById("crossSectionShapGrid");
  noteEl.textContent = "加载 SHAP 归因...";
  tableEl.innerHTML = "";
  gridEl.innerHTML = "";
  api.shap(state.index, date)
    .then((d) => {
      if (d.error) {
        noteEl.innerHTML = `<span class="err">${d.error}</span>`;
        return;
      }
      noteEl.innerHTML = `持仓日 <b>${d.hold_date}</b> · 信号日 <b>${d.signal_date}</b> · cohort <b>${d.cohort_date}</b>（${d.n_factors} 因子 / 全市场 ${d.n_stocks} 只）· 按有向 SHAP 降序取前三 · pred = baseline + ΣSHAP`;
      const picks = d.picks || [];
      tableEl.innerHTML = renderShapTable(picks);
      gridEl.innerHTML = renderShapGrid(picks);
    })
    .catch((e) => {
      noteEl.innerHTML = `<span class="err">加载失败: ${e.message}</span>`;
    });
}

function renderShapTable(picks) {
  const body = picks.map((p, i) => {
    const t = p.top3 || [];
    return html`<tr>
      <td>${i + 1}</td><td class="l">${p.code}</td><td class="l">${p.name || ""}</td>
      <td class="${signClass(p.pred)}">${p.pred == null ? "–" : signedPct(p.pred)}</td>
      <td>${shapCell(t[0])}</td><td>${shapCell(t[1])}</td><td>${shapCell(t[2])}</td>
    </tr>`;
  }).join("");
  return html`<table class="ctable"><thead><tr>
    <th>#</th><th class="l">代码</th><th class="l">名称</th><th>预测涨幅</th>
    <th>贡献最大</th><th>第二大</th><th>第三大</th>
  </tr></thead><tbody>${raw(body)}</tbody></table>`;
}

function renderShapGrid(picks) {
  return picks.map((p, i) => {
    const factors = (p.top_factors && p.top_factors.length)
      ? p.top_factors.slice(0, 3)
      : (p.top3 || []);
    const maxAbs = Math.max(1e-9, ...factors.map((f) => Math.abs(f.shap_pct)));
    const rows = factors.map((f, k) => {
      const w = Math.round(Math.abs(f.shap_pct) / maxAbs * 100);
      const col = f.family ? famColor(f.family) : (f.shap_pct >= 0 ? "#dc2626" : "#16a34a");
      const cls = f.shap_pct >= 0 ? "pos" : "neg";
      const sign = f.shap_pct >= 0 ? "+" : "";
      const meanTxt = f.meaning ? ` · ${f.meaning}` : "";
      return html`<div class="shap-row">
        <span class="rk">${RANK_LAB[k]}</span>
        <span class="fn">${f.name}</span>
        <div>
          <div class="meta">${famLabel(f.family)}${raw(meanTxt)}</div>
          <div class="shap-barwrap"><div class="shap-bar" style="width:${w}%;background:${col}"></div></div>
        </div>
        <span class="shap-sv ${cls}">${sign}${f.shap_pct.toFixed(4)}%</span>
      </div>`;
    }).join("");
    return html`<div class="shap-stock">
      <div class="shap-stock-hd">
        <span class="nm">${i + 1}. ${p.name || p.code}</span>
        <span class="cd">${p.code}</span>
        <span class="ind">${p.industry || ""}</span>
        <span class="${signClass(p.pred)}">预测 ${p.pred == null ? "–" : signedPct(p.pred)}</span>
      </div>
      ${raw(rows)}
    </div>`;
  }).join("");
}
