// 股票详情弹窗：K 线 + 成交量 + MACD
/** @typedef {import('./types.js').KlineData} KlineData */
import {state} from "./state.js";
import {api} from "./api.js";
import {LAYOUT, UP_COLOR, DOWN_COLOR, UP_FILL, DOWN_FILL} from "./constants.js";
import {escapeHtml, signedPct, signClass} from "./utils.js";

let modalState = {code: null, name: null, days: 120};

/** 初始化股票弹窗：关闭按钮、遮罩点击、Esc、区间按钮。 */
export function initStockModal() {
  document.getElementById("stockModalClose").onclick = closeStockModal;
  document.getElementById("stockModal").addEventListener("click", (e) => {
    if (e.target.id === "stockModal") closeStockModal();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && document.getElementById("stockModal").style.display !== "none") {
      closeStockModal();
    }
  });
  document.querySelectorAll("#stockModalRange button").forEach((b) => {
    b.onclick = () => {
      if (modalState.code) showStockModal(modalState.code, modalState.name, +b.dataset.days);
    };
  });
}

/**
 * 打开股票弹窗并加载 K 线。
 * @param {string} code - 股票代码 @param {string} [name] @param {number} [days=120]
 */
export function showStockModal(code, name, days) {
  days = days || modalState.days || 120;
  modalState = {code, name, days};
  const modal = document.getElementById("stockModal");
  const title = document.getElementById("stockModalTitle");
  const chartEl = document.getElementById("stockChart");
  modal.style.display = "flex";
  title.innerHTML = `${escapeHtml(name || code)} <span class="modal-sub">${escapeHtml(code)} · 加载中...</span>`;
  chartEl.innerHTML = '<div class="loading">加载行情数据...</div>';
  document.querySelectorAll("#stockModalRange button").forEach((b) => {
    b.classList.toggle("active", +b.dataset.days === +days);
  });
  api.stockKline(state.index, code, days)
    .then((d) => {
      if (d.error) {
        chartEl.innerHTML = `<div class="err">加载失败: ${escapeHtml(d.error)}</div>`;
        return;
      }
      modalState.name = d.name || name;
      const label = state.summary[state.index]?.label || state.index;
      title.innerHTML = `${escapeHtml(d.name || name || code)} <span class="modal-sub">${escapeHtml(code)} · 近 ${d.days} 日 · ${escapeHtml(label)}</span>`;
      renderStockChart(d);
    })
    .catch((e) => {
      chartEl.innerHTML = `<div class="err">加载失败: ${escapeHtml(e.message)}</div>`;
    });
}

function closeStockModal() {
  const modal = document.getElementById("stockModal");
  const chartEl = document.getElementById("stockChart");
  modal.style.display = "none";
  try { Plotly.purge(chartEl); } catch (e) {}
  chartEl.innerHTML = "";
}

function buildTraces(d) {
  const kl = d.kline, mc = d.macd;
  const x = kl.map((k) => k.dt);
  const candle = {
    type: "candlestick", x, open: kl.map((k) => k.open), high: kl.map((k) => k.high),
    low: kl.map((k) => k.low), close: kl.map((k) => k.close), name: "K线",
    increasing: {line: {color: UP_COLOR}, fillcolor: UP_COLOR},
    decreasing: {line: {color: DOWN_COLOR}, fillcolor: DOWN_COLOR},
    xaxis: "x", yaxis: "y",
  };
  const volColors = kl.map((k) => (k.pct >= 0 ? UP_FILL : DOWN_FILL));
  const vol = {
    type: "bar", x, y: kl.map((k) => k.vol), marker: {color: volColors},
    name: "成交量(万股)", xaxis: "x", yaxis: "y2", showlegend: false,
  };
  const barColors = mc.map((m) => (m.bar >= 0 ? UP_FILL : DOWN_FILL));
  const macdBar = {
    type: "bar", x, y: mc.map((m) => m.bar), marker: {color: barColors},
    name: "MACD柱", xaxis: "x", yaxis: "y3", showlegend: false,
  };
  const difLine = {
    type: "scatter", mode: "lines", x, y: mc.map((m) => m.dif), name: "DIF",
    line: {color: "#2563eb", width: 1.6}, xaxis: "x", yaxis: "y3",
  };
  const deaLine = {
    type: "scatter", mode: "lines", x, y: mc.map((m) => m.dea), name: "DEA",
    line: {color: "#d97706", width: 1.6}, xaxis: "x", yaxis: "y3",
  };
  return [candle, vol, macdBar, difLine, deaLine];
}

function buildLayout() {
  return {
    ...LAYOUT, title: "",
    margin: {l: 56, r: 20, t: 8, b: 50},
    height: 560,
    grid: {rows: 3, columns: 1, pattern: "independent", roworder: "top to bottom"},
    xaxis: {type: "category", tickangle: -45, tickfont: {size: 9}, rangeslider: {visible: false}, gridcolor: "#e6ecf3"},
    yaxis: {domain: [0.55, 1.0], title: "价格(元)", gridcolor: "#e6ecf3", zerolinecolor: "#dde4ee"},
    yaxis2: {domain: [0.38, 0.55], title: "量(万股)", gridcolor: "#e6ecf3", zerolinecolor: "#dde4ee"},
    yaxis3: {domain: [0.0, 0.38], title: "MACD", gridcolor: "#e6ecf3", zeroline: true, zerolinecolor: "#9aa8bd"},
    legend: {orientation: "h", y: 1.04, x: 0.5, xanchor: "center"},
    showlegend: true,
  };
}

function renderStockChart(d) {
  const el = document.getElementById("stockChart");
  try { Plotly.purge(el); } catch (e) {}
  el.innerHTML = "";
  Plotly.react(el, buildTraces(d), buildLayout(), {responsive: true, displayModeBar: true});
}
