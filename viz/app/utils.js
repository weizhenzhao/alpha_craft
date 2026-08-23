// HTML 转义 + 模板字符串 + 通用格式化
import {FAM_COLOR, FAM_LABEL, FAM_ORDER} from "./constants.js";

/**
 * 转义 HTML 特殊字符（& < > " '）。
 * @param {any} s
 * @returns {string}
 */
export function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

const RAW = Symbol("raw");

/**
 * 标记一段已经安全的 HTML，避免被 html`` 二次转义。
 * 带 toString() 以便直接赋给 innerHTML 或参与字符串拼接。
 * @param {any} s
 * @returns {{[symbol]: boolean, s: string, toString(): string}}
 */
export function raw(s) {
  const str = String(s);
  return {[RAW]: true, s: str, toString: () => str};
}

/**
 * html`<td>${x}</td>` —— 所有插值自动转义；用 raw() 包裹可跳过转义。
 * 返回值也是 raw()，因此嵌套 html`` 调用可安全组合（内层不会被外层二次转义）。
 * @param {string[]} strings - 模板静态部分
 * @param {...any} vals - 插值（raw() 对象跳过转义，其余转义）
 * @returns {{[symbol]: boolean, s: string, toString(): string}}
 */
export function html(strings, ...vals) {
  let out = strings[0];
  for (let i = 0; i < vals.length; i++) {
    const v = vals[i];
    out += (v != null && typeof v === "object" && v[RAW]) ? v.s : escapeHtml(v == null ? "" : v);
    out += strings[i + 1];
  }
  return raw(out);
}

/**
 * 格式化数字，null 返回 "–"。
 * @param {number|null|undefined} v
 * @param {number} [d=3] - 小数位
 * @returns {string}
 */
export function fmtN(v, d = 3) {
  return v == null ? "–" : v.toFixed(d);
}

/**
 * 格式化百分比，带正负号。null 返回 "–"。
 * @param {number|null|undefined} v
 * @param {number} [d=3] - 小数位
 * @returns {string} 如 "+1.234%" / "-0.500%" / "–"
 */
export function fmtPctRaw(v, d = 3) {
  return v == null ? "–" : (v >= 0 ? "+" : "") + v.toFixed(d) + "%";
}

/**
 * pill 状态 class：|v|>=0.5 good，<0.2 warn，其余空。
 * @param {number|null} v
 * @returns {""|"good"|"warn"}
 */
export function pillClass(v) {
  if (v == null) return "";
  const a = Math.abs(v);
  return a >= 0.5 ? "good" : a < 0.2 ? "warn" : "";
}

/**
 * 取因子的主族名，缺省 "other"。
 * @param {{family?: string}} f
 * @returns {string}
 */
export function famOf(f) {
  return f.family || "other";
}

/**
 * 按主族分组因子。
 * @param {{family?: string}[]} factors
 * @returns {Object<string, {family?: string}[]>}
 */
export function groupByFamily(factors) {
  const g = {};
  for (const f of factors) (g[famOf(f)] = g[famOf(f)] || []).push(f);
  return g;
}

/**
 * 取主族配色。
 * @param {string} family
 * @returns {string} CSS color
 */
export function famColor(family) {
  return FAM_COLOR[family] || "#6e7681";
}

/**
 * 主族的中文展示名；未知族原样返回（保证新族出现时界面仍可显示）。
 * @param {string} family
 * @returns {string}
 */
export function famLabel(family) {
  return FAM_LABEL[family] || family || "其他";
}

/**
 * 族排序：FAM_ORDER 中存在的族按序在前，数据里出现的未知族追加在后。
 * 避免数据侧新增族时前端静默丢因子。
 * @param {Object<string, unknown>} g - groupByFamily 的结果
 * @returns {string[]}
 */
export function familyOrder(g) {
  const known = FAM_ORDER.filter((f) => g[f]);
  const unknown = Object.keys(g).filter((f) => !FAM_ORDER.includes(f)).sort();
  return known.concat(unknown);
}

/**
 * pos/neg class，常用于涨跌幅着色。null 返回空串。
 * @param {number|null|undefined} v
 * @returns {""|"pos"|"neg"}
 */
export function signClass(v) {
  return v == null ? "" : (v >= 0 ? "pos" : "neg");
}

/**
 * 带正负号的百分比字符串。null 返回 "–"。
 * @param {number|null|undefined} v
 * @param {number} [d=3]
 * @returns {string}
 */
export function signedPct(v, d = 3) {
  return v == null ? "–" : (v >= 0 ? "+" : "") + v.toFixed(d) + "%";
}
