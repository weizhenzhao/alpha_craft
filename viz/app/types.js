// 共享 JSDoc 类型定义。本文件无运行时导出，仅供 IDE/类型检查器读取。
// 在其他模块顶部用 `/** @typedef {import('./types.js').Factor} Factor */` 引入。

/** @typedef {{name: string, col: string, family: string, meaning?: string}} Factor */

/** @typedef {{label: string, last_date: string, last_date_with_return: string, n_dates: number}} SummaryEntry */

/** @typedef {{dates: string[], rank_ic: (number|null)[]}} IcSeries */

/** @typedef {{date: string, has_return: boolean}} DateEntry */

/** @typedef {{group: string, count: number, mean_ret_pct: number}} QuintileRow */

/** @typedef {{code: string, name: string, industry: string|null, factor: number, ret: number|null, rank?: number, band?: string}} CrossRow */

/** @typedef {{
 *   error?: string,
 *   signal_date: string, hold_date: string, has_return: boolean,
 *   n_stocks: number, ic: number|null, rank_ic: number|null, factor: string,
 *   quintile: QuintileRow[], rows: CrossRow[]
 * }} CrossData */

/** @typedef {{
 *   code: string, name: string, industry: string|null,
 *   pred: number|null, ret: number|null, mcap: number|null
 * }} ModelPick */

/** @typedef {{
 *   error?: string, signal_date: string, hold_date: string,
 *   portfolio_ret: number|null, n: number, picks: ModelPick[]
 * }} ModelPicksData */

/** @typedef {{rank: number, label: string, col: string, name: string, family: string, meaning: string, shap: number, shap_pct: number}} ShapFactor */

/** @typedef {{name: string, family: string, meaning: string, shap: number, shap_pct: number}} ShapTopFactor */

/** @typedef {{
 *   code: string, name: string, industry: string|null,
 *   pred: number|null, pred_raw: number, shap_sum: number,
 *   top3: ShapFactor[], top_factors: ShapTopFactor[]
 * }} ShapPick */

/** @typedef {{
 *   error?: string, hold_date: string, signal_date: string, cohort_date: string,
 *   n_factors: number, n_stocks: number, picks: ShapPick[]
 * }} ShapData */

/** @typedef {{cohort_date: string, n_factors: number, selected: {col: string, name: string, family: string, ic: number|null}[]}} Cohort */

/** @typedef {{
 *   error?: string, path?: string, cohorts: Cohort[],
 *   screen_mode?: "ic"|"lifecycle", life_win?: number, life_kthr?: number, life_dur?: number
 * }} RollingData */

/** @typedef {{dt: string, open: number, high: number, low: number, close: number, vol: number, pct: number}} KlineBar */

/** @typedef {{dt: string, dif: number, dea: number, bar: number}} MacdPoint */

/** @typedef {{
 *   error?: string, code: string, name: string, index: string, days: number,
 *   kline: KlineBar[], macd: MacdPoint[]
 * }} KlineData */

/** @typedef {{factors: string[], n_healthy: number, n_total: number, train_date: string}} HealthyFactorsData */

/** @typedef {{
 *   index: string, factors: Factor[], summary: Object<string, SummaryEntry>,
 *   icCache: Object<string, IcSeries>|null, lifecycleFactor: string,
 *   cohortSort: {col: string, dir: number}, rolling: Object<string, RollingData>,
 *   crossSectionSeq: number
 * }} AppState */

/** @typedef {"healthy"|"warning"|"degraded"|"failed"} LifeStatus */

/** @typedef {{
 *   dates: string[], ic: (number|null)[], rollMean: (number|null)[],
 *   icStd: (number|null)[], rollStd: (number|null)[]|null,
 *   baseMean: (number|null)[], status: LifeStatus[]
 * }} LifeResult */

/** @typedef {LifeResult & {cusum: (number|null)[]}} CusumResult */

/** @typedef {(self: string) => void} JumpHandler */

/** @typedef {{onJumpA: JumpHandler, onJumpE: JumpHandler}} CohortHandlers */

/** @typedef {{onRefresh: () => Promise<void>}} UpdateHandlers */

/** @typedef {{mean: (number|null)[], std: (number|null)[], icir?: (number|null)[]}} RollingStats */
