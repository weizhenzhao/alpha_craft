// "更新数据" 按钮：后台跑 9 步流水线（含大盘择时），前端轮询进度，完成后刷新当前页
import {state} from "./state.js";
import {api} from "./api.js";

let updateTimer = null;

/**
 * 初始化"更新数据"按钮。页面刷新时若后台仍在跑，自动恢复轮询。
 * @param {import('./types.js').UpdateHandlers} handlers
 */
export function initUpdateBtn({onRefresh}) {
  const btn = document.getElementById("updateBtn");
  if (!btn) return;
  btn.onclick = () => triggerUpdate(onRefresh);
  // 页面刷新时若后台仍在跑，恢复轮询
  api.updateStatus()
    .then((s) => { if (s && s.running) pollUpdate(onRefresh); })
    .catch(() => {});
}

async function triggerUpdate(onRefresh) {
  const btn = document.getElementById("updateBtn");
  const idx = state.index;
  const label = state.summary[idx]?.label || idx;
  if (!confirm(`将拉取 ${label} 最新行情并重算因子/预测，约需 10-20 分钟。现在开始？`)) return;
  btn.disabled = true;
  btn.classList.remove("done", "err");
  btn.classList.add("busy");
  btn.textContent = "更新中…";
  document.getElementById("updateStatus").textContent = "正在启动…";
  try {
    const r = await api.updateData(idx);
    if (r && (r.ok || r.busy)) { pollUpdate(onRefresh); return; }
    setUpdateBtnResult(false, r?.error || "启动失败");
  } catch (e) {
    setUpdateBtnResult(false, String(e));
  }
}

function pollUpdate(onRefresh) {
  if (updateTimer) clearInterval(updateTimer);
  const btn = document.getElementById("updateBtn");
  const st = document.getElementById("updateStatus");
  updateTimer = setInterval(async () => {
    let s;
    try { s = await api.updateStatus(); } catch (e) { return; }
    if (!s) return;
    if (s.running) {
      btn.classList.add("busy");
      btn.textContent = `更新中 (${s.step_i + 1}/${s.n_steps})`;
      st.textContent = s.step || "";
    } else {
      clearInterval(updateTimer);
      updateTimer = null;
      setUpdateBtnResult(!s.error, s.error ? s.error : "完成");
      if (!s.error) onRefresh();
    }
  }, 2500);
}

function setUpdateBtnResult(ok, msg) {
  const btn = document.getElementById("updateBtn");
  const st = document.getElementById("updateStatus");
  btn.classList.remove("busy");
  btn.classList.add(ok ? "done" : "err");
  btn.textContent = ok ? "更新完成" : "更新失败";
  st.textContent = ok ? "数据已更新到最新" : `失败：${msg}`;
  setTimeout(() => {
    btn.disabled = false;
    btn.classList.remove("done", "err");
    btn.textContent = "更新数据";
    if (ok) st.textContent = "";
  }, ok ? 4000 : 8000);
}
