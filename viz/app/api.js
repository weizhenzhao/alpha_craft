// 后端 API 封装：fetchJson 带 AbortController 防并发竞态
/** @typedef {import('./types.js').Factor} Factor */
/** @typedef {import('./types.js').SummaryEntry} SummaryEntry */
/** @typedef {import('./types.js').IcSeries} IcSeries */
/** @typedef {import('./types.js').DateEntry} DateEntry */
/** @typedef {import('./types.js').CrossData} CrossData */
/** @typedef {import('./types.js').ModelPicksData} ModelPicksData */
/** @typedef {import('./types.js').ShapData} ShapData */
/** @typedef {import('./types.js').RollingData} RollingData */
/** @typedef {import('./types.js').KlineData} KlineData */
/** @typedef {import('./types.js').HealthyFactorsData} HealthyFactorsData */

const controllers = new Map();

/**
 * fetch + JSON 解析。同 key 的新请求会 abort 上一个未完成的旧请求，避免并发竞态。
 * @param {string} url - 请求地址
 * @param {{key?: string}} [opts] - key 相同的请求互斥（如切换股票池时旧 IC 缓存请求被取消）
 * @returns {Promise<any>} 解析后的 JSON
 */
export async function fetchJson(url, {key} = {}) {
  if (key) {
    const prev = controllers.get(key);
    if (prev) prev.abort();
    const ctrl = new AbortController();
    controllers.set(key, ctrl);
    try {
      const r = await fetch(url, {signal: ctrl.signal, cache: "no-store"});
      return await parseJsonResponse(r);
    } finally {
      if (controllers.get(key) === ctrl) controllers.delete(key);
    }
  }
  const r = await fetch(url, {cache: "no-store"});
  return await parseJsonResponse(r);
}

/** 解析 JSON；HTTP 非 2xx 时抛出后端 error 字段，避免调用方把 `{error}` 当数组迭代。 */
async function parseJsonResponse(r) {
  let data = null;
  try {
    data = await r.json();
  } catch {
    if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
    throw new Error("invalid JSON");
  }
  if (!r.ok) {
    const msg = data && data.error ? data.error : `${r.status} ${r.statusText}`;
    throw new Error(msg);
  }
  return data;
}

/** @param {Record<string, string|number>} params */
const qs = (params) =>
  Object.entries(params).map(([k, v]) => `${k}=${encodeURIComponent(v)}`).join("&");

/**
 * 后端 API 集合。每个方法对应 server.py 的一个 GET 路由。
 * 带 key 的方法会自动取消同 key 旧请求。
 */
export const api = {
  /** @returns {Promise<Factor[]>} */
  factors: () => fetchJson("/api/factors"),
  /** @returns {Promise<Object<string, SummaryEntry>>} */
  summary: () => fetchJson("/api/summary"),
  /** @param {string} index @returns {Promise<Object<string, IcSeries>>} */
  ic: (index) => fetchJson(`/api/ic?${qs({index})}`, {key: `ic:${index}`}),
  /** @param {string} index @returns {Promise<DateEntry[]>} */
  dates: (index) => fetchJson(`/api/dates?${qs({index})}`, {key: `dates:${index}`}),
  /** @param {string} index @param {string} date @param {string} factor @returns {Promise<CrossData>} */
  cross: (index, date, factor) =>
    fetchJson(`/api/cross?${qs({index, date, factor})}`, {key: "cross"}),
  /** @param {string} index @param {string} factor @param {string} freq D|W @param {number} topPct @returns {Promise<any>} */
  factorGroupReturns: (index, factor, freq, topPct) =>
    fetchJson(`/api/factor_group_returns?${qs({index, factor, freq, top_pct: topPct})}`, {key: "fgr"}),
  /** @param {string} index @param {string} date @returns {Promise<HealthyFactorsData>} */
  healthyFactors: (index, date) =>
    fetchJson(`/api/healthy_factors?${qs({index, date})}`, {key: "healthy"}),
  /** @param {string} index @param {string} date @returns {Promise<ModelPicksData>} */
  modelPicks: (index, date) =>
    fetchJson(`/api/model_picks?${qs({index, date})}`, {key: "picks"}),
  /** @param {string} index @param {string} date @returns {Promise<ShapData>} */
  shap: (index, date, model) =>
    fetchJson(`/api/shap?${qs({index, date, ...(model ? {model} : {})})}`, {key: "shap"}),
  /** @param {string} index @param {string} [model] @returns {Promise<RollingData>} */
  rolling: (index, model) =>
    fetchJson(`/api/rolling?${qs({index, ...(model ? {model} : {})})}`, {key: `rolling:${index}`}),
  /** @param {string} index @param {string} code @param {number} days @returns {Promise<KlineData>} */
  stockKline: (index, code, days) =>
    fetchJson(`/api/stock_kline?${qs({index, code, days})}`, {key: "kline"}),
  /** @param {string} index @returns {Promise<{ok?: boolean, busy?: boolean, error?: string}>} */
  updateData: (index) => fetchJson(`/api/update_data?${qs({index})}`),
  /** @returns {Promise<{running: boolean, step?: string, step_i?: number, n_steps?: number, error?: string}>} */
  updateStatus: () => fetchJson("/api/update_status"),
  // ---- 实盘控制（live_daemon / live_pipeline）----
  daemonStart: () => fetchJson("/api/live/daemon_start"),
  daemonStop: () => fetchJson("/api/live/daemon_stop"),
  /** @returns {Promise<{running: boolean, pid?: number, log: string[], kill_switch_on: boolean, job: Object}>} */
  daemonStatus: () => fetchJson("/api/live/daemon_status", {key: "live"}),
  /** @param {string} mode daily|buy|sell|status|ping|test_order */
  pipelineRun: (mode) => fetchJson(`/api/live/pipeline?${qs({mode})}`),
  killSwitch: (setTo) => fetchJson(`/api/live/kill_switch${setTo ? `?set=${setTo}` : ""}`),
  /** @returns {Promise<{running: boolean, error?: string|null, finished_at?: string|null}>} */
  predictSyncStatus: () => fetchJson("/api/predict_sync_status"),
  // ---- 策略回测报告重算 ----
  /** @param {string} index @returns {Promise<{ok?: boolean, busy?: boolean, started?: boolean, error?: string}>} */
  btRegen: (index) => fetchJson(`/api/bt_report/regen?${qs({index})}`),
  /** @returns {Promise<{running: boolean, log?: string[], error?: string|null, finished_at?: string|null}>} */
  btStatus: () => fetchJson("/api/bt_report/status", {key: "bt"}),
};
