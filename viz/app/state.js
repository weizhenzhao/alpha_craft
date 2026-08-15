// 全局可变状态。模块间共享，直接 mutate 后调用对应 render。
/** @typedef {import('./types.js').AppState} AppState */

/** @type {AppState} */
export const state = {
  index: "csi300",
  factors: [],
  summary: {},
  icCache: null,
  lifecycleFactor: "alpha046",   // 生命周期页当前因子
  cohortSort: {col: "ic", dir: -1},
  rolling: {},                   // index -> /api/rolling 缓存
  crossSectionSeq: 0,            // 横截面页请求序号，防并发竞态
};
