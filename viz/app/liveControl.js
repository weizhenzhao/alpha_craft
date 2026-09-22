// 「实盘控制」页：live_daemon 启停 + live_pipeline 手动触发 + 急停开关
import {api} from "./api.js";

let pollTimer = null;

/** 切到「实盘控制」页时刷新一次状态（main.js PAGES.render 用）。 */
export function refreshLiveControl() {
  refresh();
}

export function initLiveControl() {
  const startBtn = document.getElementById("daemonStartBtn");
  const stopBtn = document.getElementById("daemonStopBtn");
  if (!startBtn) return;  // 页面元素不存在（旧构建）

  startBtn.onclick = async () => {
    setDaemonBtns(true);
    try { await api.daemonStart(); } catch (e) { showPill("daemonState", String(e), "bad"); }
    refresh();
  };
  stopBtn.onclick = async () => {
    if (!confirm("确定停止 live_daemon？停止后不再自动下单/巡检。")) return;
    try { await api.daemonStop(); } catch (e) { showPill("daemonState", String(e), "bad"); }
    refresh();
  };

  // 只绑定「实盘控制」页内的 pipeline 按钮；其他页面也有 .pl-btn（如策略回测页的重跑按钮），
  // 不能全局绑定，否则会误触发 live_pipeline
  document.querySelectorAll("#pageLiveControl .pl-btn[data-mode]").forEach((b) => {
    b.onclick = () => runPipeline(b.dataset.mode);
  });

  document.getElementById("killOnBtn").onclick = async () => {
    if (!confirm("开启急停：daemon 将不再执行任何下单动作。确认？")) return;
    try { await api.killSwitch("0"); } catch (e) { /* ignore */ }
    refresh();
  };
  document.getElementById("killOffBtn").onclick = async () => {
    try { await api.killSwitch("1"); } catch (e) { /* ignore */ }
    refresh();
  };

  refresh();
}

async function runPipeline(mode) {
  const hints = {
    daily: "跑盘后全流程（约10-20分钟，拉聚宽数据）？",
    open: "⚠ 真实下单（模拟账户）：先卖后买。确认执行？",
    buy: "⚠ 真实买入下单（模拟账户）。确认执行？",
    sell: "执行一轮卖出巡检（止盈/到期，真实下单）？",
    status: "查询 QMT 持仓/委托/资金（只读）？",
    ping: "测试 QMT 连通性？",
    test_order: "挂一张不成交的限价单并自动撤单（验证链路）？",
  };
  if (!confirm(hints[mode] || `执行 live_pipeline.sh ${mode}？`)) return;
  setPlBtns(true);
  showPill("plState", "启动中…", "warn");
  try {
    const r = await api.pipelineRun(mode === "open" ? "sell" : mode);
    if (mode === "open") {
      // open = sell 成功后接 buy（简化：直接再触发 buy；卖单/买单幂等由台账保证）
      await new Promise((res) => setTimeout(res, 1500));
      await api.pipelineRun("buy");
    }
    if (r && r.busy) showPill("plState", "已有任务在跑", "warn");
    else if (r && !r.ok && r.error) showPill("plState", r.error, "bad");
    else showPill("plState", "已启动", "good");
  } catch (e) {
    showPill("plState", String(e), "bad");
    setPlBtns(false);
  }
}

let refreshing = false;
async function refresh() {
  if (refreshing) return;
  refreshing = true;
  let s;
  try { s = await api.daemonStatus(); } catch (e) { refreshing = false; return; }
  refreshing = false;
  if (!s) return;

  // daemon 区
  const state = document.getElementById("daemonState");
  const pid = document.getElementById("daemonPid");
  if (s.running) {
    showPill("daemonState", "运行中", "good");
    pid.textContent = `pid ${s.pid}`;
  } else {
    showPill("daemonState", "已停止", "bad");
    pid.textContent = "";
  }
  setDaemonBtns(s.running);
  const dlog = document.getElementById("daemonLog");
  if (s.log && s.log.length) dlog.textContent = s.log.join("\n");

  // 手动任务区
  const job = s.job || {};
  const pl = document.getElementById("plState");
  if (job.running) {
    showPill("plState", `${job.mode} 执行中…`, "warn");
    setPlBtns(true);
  } else if (job.rc !== null && job.rc !== undefined) {
    showPill("plState", job.error ? `${job.mode} 失败（${job.error}）` : `${job.mode} 完成`, job.error ? "bad" : "good");
    setPlBtns(false);
  } else {
    setPlBtns(false);
  }
  const plog = document.getElementById("plLog");
  if (job.log && job.log.length) plog.textContent = job.log.join("\n");

  // 急停
  const kill = document.getElementById("killState");
  if (s.kill_switch_on) showPill("killState", "急停开启（不下单）", "bad");
  else showPill("killState", "自动交易开启", "good");

  // 有活动（daemon 运行中或任务执行中）就轮询
  if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
  if (s.running || job.running) pollTimer = setInterval(refresh, 3000);
}

function setDaemonBtns(running) {
  const b = document.getElementById("daemonStartBtn");
  if (b) b.disabled = running;
  const s = document.getElementById("daemonStopBtn");
  if (s) s.disabled = !running;
}

function setPlBtns(busy) {
  // 只操作「实盘控制」页内的 pipeline 按钮，不影响其他页面的 .pl-btn 按钮
  document.querySelectorAll("#pageLiveControl .pl-btn[data-mode]").forEach((b) => { b.disabled = busy; });
}

function showPill(id, text, cls) {
  const el = document.getElementById(id);
  if (!el) return;
  el.textContent = text;
  el.className = "pill " + (cls || "");
}
