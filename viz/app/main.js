// 入口：初始化、页面切换、股票池切换
import {state} from "./state.js";
import {api} from "./api.js";
import {INDEX_KEYS} from "./constants.js";
import {
  renderCrossSection, refreshCrossSectionFactors, loadCrossSectionDates, loadICCache,
  onCrossSectionDateChange, buildCrossSectionFactorSelect,
} from "./crossSection.js";
import {initRollingCohort, renderRollingCohort} from "./rollingCohort.js";
import {initLifecycle, renderLifecycle} from "./lifecycle.js";
import {initStockModal, showStockModal} from "./stockModal.js";
import {initUpdateBtn} from "./updateBtn.js";

// 页面 key（data-page 属性值）→ 对应 section 元素 id + 渲染函数
const PAGES = {
  "cross-section": {elId: "pageCrossSection", render: renderCrossSection},
  "rolling-cohort": {elId: "pageRollingCohort", render: renderRollingCohort},
  "lifecycle": {elId: "pageLifecycle", render: renderLifecycle},
};
const DEFAULT_PAGE = "rolling-cohort";

async function init() {
  state.factors = await api.factors();
  state.summary = await api.summary();
  buildIndexTabs();
  initCrossSection();
  initRollingCohort({onJumpA: jumpToCrossSection, onJumpE: jumpToLifecycle});
  initLifecycle();
  initStockModal();
  initUpdateBtn({onRefresh: refreshAfterUpdate});
  await loadICCache();
  await loadCrossSectionDates();
  await refreshCrossSectionFactors();
  switchPage(pageFromHash());
}

function initCrossSection() {
  document.getElementById("crossSectionDate").onchange = onCrossSectionDateChange;
  buildCrossSectionFactorSelect(null);
}

function buildIndexTabs() {
  const el = document.getElementById("indexTabs");
  el.innerHTML = "";
  for (const k of INDEX_KEYS) {
    const d = document.createElement("div");
    d.className = "tab" + (k === state.index ? " active" : "");
    d.textContent = state.summary[k]?.label || k;
    d.onclick = async () => {
      state.index = k;
      buildIndexTabs();
      await loadICCache();
      await loadCrossSectionDates();
      await refreshCrossSectionFactors();
      renderCrossSection();
      renderRollingCohort();
      renderLifecycle();
    };
    el.appendChild(d);
  }
}

// 顶部 page-btn 切换
document.querySelectorAll(".page-btn").forEach((b) => {
  b.onclick = () => switchPage(b.dataset.page);
});

function switchPage(page) {
  const cfg = PAGES[page];
  if (!cfg) return;
  document.querySelectorAll(".page-btn").forEach((x) => x.classList.remove("active"));
  const btn = [...document.querySelectorAll(".page-btn")].find((x) => x.dataset.page === page);
  if (btn) btn.classList.add("active");
  document.querySelectorAll(".page").forEach((p) => p.classList.remove("active"));
  document.getElementById(cfg.elId).classList.add("active");
  cfg.render();
  if (location.hash !== "#" + page) history.replaceState(null, "", "#" + page);
}

// URL hash → 页面（支持直接通过 URL 打开指定页面，用于截图等场景）
function pageFromHash() {
  const h = location.hash.replace(/^#/, "");
  return PAGES[h] ? h : DEFAULT_PAGE;
}

// ---- 因子跳转（从滚动 cohort 表点击触发） ----
function jumpToCrossSection(name) {
  const sel = document.getElementById("crossSectionFactor");
  if (!sel) return;
  const has = () => [...sel.options].some((o) => o.value === name);
  // 下拉默认只显示当前 healthy 因子；跳转的因子可能不在其中 → 回退为全量列表
  if (!has()) {
    buildCrossSectionFactorSelect(null);
    const badge = document.getElementById("crossSectionHealthyBadge");
    if (badge) {
      badge.className = "pill warn";
      badge.textContent = "已切换为全部因子（该因子不在当前 healthy 列表）";
    }
  }
  if (!has()) return;
  sel.value = name;
  switchPage("cross-section");
  document.getElementById("pageCrossSection").scrollIntoView({behavior: "smooth", block: "start"});
}

function jumpToLifecycle(name) {
  const sel = document.getElementById("lifecycleFactor");
  if (!sel) return;
  let exists = false;
  for (const o of sel.options) if (o.value === name) { exists = true; break; }
  if (!exists) return;
  sel.value = name;
  state.lifecycleFactor = name;
  switchPage("lifecycle");
  renderLifecycle();
  document.getElementById("pageLifecycle").scrollIntoView({behavior: "smooth", block: "start"});
}

// ---- 更新数据后刷新当前页 ----
async function refreshAfterUpdate() {
  try { state.summary = await api.summary(); } catch (e) {}
  buildIndexTabs();
  await loadICCache();
  await loadCrossSectionDates();
  await refreshCrossSectionFactors();
  const active = document.querySelector(".page-btn.active");
  const page = active ? active.dataset.page : DEFAULT_PAGE;
  PAGES[page]?.render?.();
}

// 暴露给浏览器控制台调试（可选）
window.__alphaCraft = {state, api, showStockModal};

init();
