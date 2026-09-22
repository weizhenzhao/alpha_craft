// 策略回测页控制条：重跑回测（后台跑 _bt_demo.py）+ 手动刷新 iframe + 可选每日 17:10 自动重跑
import { api } from "./api.js";
import { state } from "./state.js";

let pollTimer = null;   // 轮询 /api/bt_report/status 的 interval
let autoTimer = null;   // 每日 17:10 定时重跑的 setTimeout

const $ = (id) => document.getElementById(id);

function setStatus(text, cls) {
  const el = $("btRegenStatus");
  if (!el) return;
  el.textContent = text;
  el.className = "pill" + (cls ? " " + cls : "");
}

function renderLog(lines) {
  const el = $("btRegenLog");
  if (!el) return;
  if (!lines || !lines.length) { el.style.display = "none"; el.textContent = ""; return; }
  el.style.display = "block";
  el.textContent = lines.join("\n");
  el.scrollTop = el.scrollHeight;
}

/** 完成后刷新 iframe（加时间戳绕过缓存） */
function reloadFrame() {
  const frame = $("btReportFrame");
  if (!frame) return;
  const target = `/bt_report?index=${state.index}&_=${Date.now()}`;
  frame.setAttribute("src", target);
}

async function poll() {
  try {
    const st = await api.btStatus();
    if (!st) return;
    if (st.running) {
      setStatus("重算中…", "warn");
      renderLog(st.log);
      const btn = $("btRegenBtn");
      if (btn) btn.disabled = true;
      return;
    }
    // 不在跑 → 停轮询
    if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
    const btn = $("btRegenBtn");
    if (btn) btn.disabled = false;
    if (st.error) {
      setStatus(`失败 ${st.error}`, "bad");
      renderLog(st.log);   // 保留日志方便排错
      return;
    }
    if (st.finished_at) {
      setStatus(`完成 ${st.finished_at.replace("T", " ")}`, "good");
      renderLog(null);
      reloadFrame();
    } else {
      setStatus("空闲");
      renderLog(null);
    }
  } catch (e) {
    console.warn("btStatus poll error", e);
  }
}

async function startRegen() {
  const btn = $("btRegenBtn");
  if (btn) btn.disabled = true;
  try {
    const r = await api.btRegen(state.index);
    if (r && r.busy) {
      setStatus("已有任务在跑", "warn");
    } else if (r && r.ok) {
      setStatus("重算中…", "warn");
      const logEl = $("btRegenLog");
      if (logEl) { logEl.style.display = "block"; logEl.textContent = "已提交后台任务，等待输出…"; }
    } else {
      setStatus(r && r.error ? r.error : "启动失败", "bad");
      if (btn) btn.disabled = false;
      return;
    }
    if (!pollTimer) pollTimer = setInterval(poll, 2000);
  } catch (e) {
    setStatus(String(e), "bad");
    if (btn) btn.disabled = false;
  }
}

// ---- 每日 17:10 自动重跑（页面开着才生效，纯前端定时） ----
function scheduleAuto() {
  if (autoTimer) { clearTimeout(autoTimer); autoTimer = null; }
  const cb = $("btAutoRun");
  if (!cb || !cb.checked) return;
  const now = new Date();
  const target = new Date(now);
  target.setHours(17, 10, 0, 0);
  if (target <= now) target.setDate(target.getDate() + 1);  // 已过今天 17:10 → 排明天
  autoTimer = setTimeout(() => {
    startRegen();
    scheduleAuto();  // 排下一天
  }, target - now);
}

export function initBtReport() {
  const btn = $("btRegenBtn");
  const refresh = $("btRefreshBtn");
  const cb = $("btAutoRun");
  if (btn && !btn.dataset.bound) {
    btn.dataset.bound = "1";
    btn.addEventListener("click", startRegen);
  }
  if (refresh && !refresh.dataset.bound) {
    refresh.dataset.bound = "1";
    refresh.addEventListener("click", reloadFrame);
  }
  if (cb && !cb.dataset.bound) {
    cb.dataset.bound = "1";
    // 记住勾选状态
    cb.checked = localStorage.getItem("btAutoRun") === "1";
    cb.addEventListener("change", () => {
      localStorage.setItem("btAutoRun", cb.checked ? "1" : "0");
      scheduleAuto();
    });
    scheduleAuto();
  }
  // 页面加载时若后台已有任务在跑 → 恢复轮询显示
  poll();
}
