// 滚动统计 + IC 颜色映射。合并了原 rollingStats / rollingArr / icirColor / icCellColor。
/** @typedef {import('./types.js').RollingStats} RollingStats */
import {
  IC_FAIL, IC_STRONG, ICIR_FAIL, MIN_COUNT, MIN_COVERAGE, BASE_WIN, ST_RANK,
} from "./constants.js";

/**
 * 统一的滚动均值/标准差。窗口内非空值不足（< max(MIN_COUNT, win*MIN_COVERAGE)）时该位置为 null。
 * @param {(number|null)[]} series - 输入序列
 * @param {number} win - 滚动窗口大小
 * @param {{icir?: boolean}} [opts] - icir=true 时额外返回 ICIR（mean/std）
 * @returns {RollingStats} {mean, std, icir?}
 */
export function rollingStats(series, win, {icir = false} = {}) {
  const n = series.length;
  const mean = new Array(n).fill(null);
  const std = new Array(n).fill(null);
  const icirArr = icir ? new Array(n).fill(null) : null;
  for (let i = 0; i < n; i++) {
    const lo = Math.max(0, i - win + 1);
    const w = [];
    for (let j = lo; j <= i; j++) if (series[j] != null) w.push(series[j]);
    if (w.length >= Math.max(MIN_COUNT, win * MIN_COVERAGE)) {
      const m = w.reduce((a, b) => a + b, 0) / w.length;
      const sd = Math.sqrt(w.reduce((a, b) => a + (b - m) * (b - m), 0) / w.length);
      mean[i] = m;
      std[i] = sd;
      if (icir) icirArr[i] = sd > 1e-9 ? m / sd : 0;
    }
  }
  return icir ? {mean, std, icir: icirArr} : {mean, std};
}

/**
 * 长窗口基准均值（用于因子生命周期的"顺境锚定"对照）。
 * 窗口内非空值数 < win 时返回 null（上线初期不锚定）。
 * @param {(number|null)[]} series
 * @param {number} [win=BASE_WIN]
 * @returns {(number|null)[]}
 */
export function baseSeries(series, win = BASE_WIN) {
  const n = series.length;
  const out = new Array(n).fill(null);
  for (let i = 0; i < n; i++) {
    const lo = Math.max(0, i - win + 1);
    const w = [];
    for (let j = lo; j <= i; j++) if (series[j] != null) w.push(series[j]);
    if (w.length >= BASE_WIN) out[i] = w.reduce((a, b) => a + b, 0) / w.length;
  }
  return out;
}

/**
 * RGB 线性插值。
 * @param {number} t - 0..1
 * @param {[number, number, number]} start - 起始 RGB
 * @param {[number, number, number]} end - 终止 RGB
 * @returns {string} "rgb(r,g,b)"
 */
function gradient(t, start, end) {
  const r = Math.round(start[0] + t * (end[0] - start[0]));
  const g = Math.round(start[1] + t * (end[1] - start[1]));
  const b = Math.round(start[2] + t * (end[2] - start[2]));
  return `rgb(${r},${g},${b})`;
}

/**
 * ICIR 着色：|v|<ICIR_FAIL(0.3) 灰；正→白绿；负→品红。
 * @param {number|null} v
 * @returns {string} CSS color
 */
export function icirColor(v) {
  if (v == null) return "#3a4452";
  const a = Math.abs(v);
  if (a < ICIR_FAIL) return "#3a4452";
  const t = Math.min(1, (a - ICIR_FAIL) / (1 - ICIR_FAIL));
  return v > 0
    ? gradient(t, [126, 231, 135], [255, 255, 255])
    : gradient(t, [255, 123, 114], [255, 126, 255]);
}

/**
 * 热图单元格着色：|v|<IC_FAIL(0.02) 失效灰；正→绿；负→红。
 * @param {number|null} v
 * @returns {string} CSS color
 */
export function icCellColor(v) {
  if (v == null) return "#262d3a";
  const a = Math.abs(v);
  if (a < IC_FAIL) return "#3a4452";
  const t = Math.min(1, (a - IC_FAIL) / (IC_STRONG - IC_FAIL));
  return v > 0
    ? gradient(t, [60, 90, 90], [126, 231, 135])
    : gradient(t, [90, 60, 70], [255, 123, 114]);
}

/**
 * 取两个生命周期状态中较严重者。
 * @param {import('./types.js').LifeStatus} a
 * @param {import('./types.js').LifeStatus} b
 * @returns {import('./types.js').LifeStatus}
 */
export function worse(a, b) {
  return ST_RANK[a] >= ST_RANK[b] ? a : b;
}
