// "更新数据" 按钮：后台跑盘后流水线（含滚动训练、申万二级行业、预测），前端轮询进度，完成后刷新当前页
// 支持选择更新池：单池（沪深300/中证500/中证1000）或全部池依次更新（共用一次确认）
import {state} from "../core/state.js";
import {api} from "../core/api.js";
import {INDEX_KEYS} from "../constants.js";

let updateTimer = null;

/**
 * 初始化"更新数据"按钮。页面刷新时若后台仍在跑，自动恢复轮询。
 * @param {import('../core/types.js').UpdateHandlers} handlers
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

/** index -> 中文标签（summary 加载失败时回退到 key 本身） */
function indexLabel(idx) {
  return state.summary[idx]?.label || idx;
}

/**
 * 弹出选择池的对话框。返回选中的 index 数组（顺序与 INDEX_KEYS 一致），取消返回 null。
 * 默认勾选当前 tab 对应的池。
 */
function pickIndices() {
  const checked = new Set([state.index]);
  const rows = INDEX_KEYS.map((k) =>
    `<label style="display:flex;align-items:center;gap:8px;padding:5px 2px;font-size:13px;cursor:pointer">
       <input type="checkbox" data-idx="${k}" ${checked.has(k) ? "checked" : ""}>
       <span>${indexLabel(k)}</span>
       <span style="color:var(--txt2,#8b98ab);font-size:11px">factor_cache_${k}</span>
     </label>`).join("");
  const html = `<div style="text-align:left;max-width:340px;margin:0 auto">
    <div style="margin-bottom:6px;font-size:13px">选择要更新的股票池（约每池 10-20 分钟，依次执行）：</div>
    ${rows}
    <label style="display:flex;align-items:center;gap:8px;padding:7px 2px 2px;font-size:13px;cursor:pointer;border-top:1px dashed var(--border,#2d3646);margin-top:7px">
      <input type="checkbox" id="updAll">
      <b>全部池（上面三个全选）</b>
    </label>
  </div>`;
  // 用原生 confirm 无法承载复选框，改用一次性插入的 dialog
  let dlg = document.getElementById("updatePickDialog");
  if (!dlg) {
    dlg = document.createElement("dialog");
    dlg.id = "updatePickDialog";
    dlg.style.cssText = "border:1px solid var(--border,#2d3646);border-radius:12px;background:var(--panel,#161b22);color:var(--txt,#e6edf3);padding:20px 24px";
    dlg.innerHTML = `
      ${html}
      <div style="display:flex;gap:10px;justify-content:flex-end;margin-top:16px">
        <button id="updCancel" style="padding:6px 16px;border-radius:7px;border:1px solid var(--border,#2d3646);background:var(--panel2,#1c2330);color:var(--txt,#e6edf3);cursor:pointer;font-family:inherit">取消</button>
        <button id="updOk" style="padding:6px 16px;border-radius:7px;border:1px solid var(--accent,#4494f8);background:var(--accent,#4494f8);color:#fff;cursor:pointer;font-weight:600;font-family:inherit">开始更新</button>
      </div>`;
    document.body.appendChild(dlg);
  } else {
    // 复用 dialog：只刷新复选框区域（保持默认勾选跟随当前 tab）
    dlg.querySelector('div[style*="text-align:left"]')?.remove();
    dlg.insertAdjacentHTML("afterbegin", html);
  }
  const all = dlg.querySelector("#updAll");
  const boxes = [...dlg.querySelectorAll("input[data-idx]")];
  all.onchange = () => boxes.forEach((b) => { b.checked = all.checked; });
  boxes.forEach((b) => { b.onchange = () => { all.checked = boxes.every((x) => x.checked); }; });

  return new Promise((resolve) => {
    const done = (val) => { dlg.close(); cleanup(); resolve(val); };
    const onCancel = () => done(null);
    const onOk = () => {
      const sel = INDEX_KEYS.filter((k) => boxes.find((b) => b.dataset.idx === k)?.checked);
      done(sel.length ? sel : null);
    };
    const onKey = (e) => { if (e.key === "Escape") done(null); };
    function cleanup() {
      dlg.querySelector("#updCancel").removeEventListener("click", onCancel);
      dlg.querySelector("#updOk").removeEventListener("click", onOk);
      dlg.removeEventListener("cancel", onCancel);
      document.removeEventListener("keydown", onKey);
    }
    dlg.querySelector("#updCancel").addEventListener("click", onCancel);
    dlg.querySelector("#updOk").addEventListener("click", onOk);
    dlg.addEventListener("cancel", onCancel);  // Esc / 右上角关闭
    document.addEventListener("keydown", onKey);
    dlg.showModal();
  });
}

async function triggerUpdate(onRefresh) {
  const btn = document.getElementById("updateBtn");
  const picked = await pickIndices();
  if (!picked) return;  // 用户取消
  const label = picked.length === INDEX_KEYS.length ? "全部池" : picked.map(indexLabel).join("、");
  const est = picked.length >= 3 ? "约 30-60 分钟（三池依次）" : `约需 10-20 分钟`;
  if (!confirm(`将更新 ${label}：拉取最新行情并重算因子/预测，${est}。现在开始？`)) return;
  btn.disabled = true;
  btn.classList.remove("done", "err");
  btn.classList.add("busy");
  btn.textContent = "更新中…";
  document.getElementById("updateStatus").textContent = "正在启动…";
  try {
    // 后端同一时刻只允许一条更新流水线，多池在前端依次排队触发
    const r = await api.updateData(picked[0]);
    if (r && (r.ok || r.busy)) {
      if (picked.length > 1) queueRest(picked.slice(1));
      pollUpdate(onRefresh);
      return;
    }
    setUpdateBtnResult(false, r?.error || "启动失败");
  } catch (e) {
    setUpdateBtnResult(false, String(e));
  }
}

// 多池排队：把剩余池追加到当前流水线日志触发的轮询里，当前池完成后自动启动下一个
let pendingIndices = [];

function queueRest(rest) { pendingIndices = rest; }

async function startNextPending(onRefresh) {
  const next = pendingIndices.shift();
  if (!next) return false;
  try {
    const r = await api.updateData(next);
    if (r && (r.ok || r.busy)) {
      pollUpdate(onRefresh);
      return true;
    }
    setUpdateBtnResult(false, r?.error || `启动 ${indexLabel(next)} 失败`);
  } catch (e) {
    setUpdateBtnResult(false, String(e));
  }
  return false;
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
      const idx = s.index ? indexLabel(s.index) : "";
      btn.textContent = `更新中${idx ? `·${idx}` : ""} (${s.step_i + 1}/${s.n_steps})`;
      st.textContent = s.step || "";
    } else {
      clearInterval(updateTimer);
      updateTimer = null;
      // error 为 "完成，但有 N 个软步骤失败: ..." 时视为部分成功，仍刷新页面
      const softFail = s.error && s.error.startsWith("完成，但有");
      // 还有排队的池 → 不置结果态，直接启动下一个并继续轮询
      if ((softFail || !s.error) && pendingIndices.length) {
        const started = await startNextPending(onRefresh);
        if (started) return;
      }
      setUpdateBtnResult(!s.error || softFail, s.error ? s.error : "完成");
      if (!s.error || softFail) onRefresh();
    }
  }, 2500);
}

function setUpdateBtnResult(ok, msg) {
  pendingIndices = [];  // 失败时不继续排队，避免带病连跑
  const btn = document.getElementById("updateBtn");
  const st = document.getElementById("updateStatus");
  btn.classList.remove("busy");
  btn.classList.add(ok ? "done" : "err");
  btn.textContent = ok ? "更新完成" : "更新失败";
  st.textContent = ok ? (msg && msg !== "完成" ? msg : "数据已更新到最新") : `失败：${msg}`;
  setTimeout(() => {
    btn.disabled = false;
    btn.classList.remove("done", "err");
    btn.textContent = "更新数据";
    if (ok) st.textContent = "";
  }, ok ? 4000 : 8000);
}
