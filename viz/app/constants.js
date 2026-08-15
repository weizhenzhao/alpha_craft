// 全局静态常量：股票池、因子主族配色、Plotly 默认布局、阈值
export const INDEX_KEYS = ["csi300", "csi500", "csi1000"];

export const FAM_ORDER = [
  "量价背离", "均值趋势", "反转", "动能", "ATR波动",
  "回归残差", "估值", "规模", "基本面", "其他",
];

export const FAM_COLOR = {
  "量价背离": "#4cc4ff", "均值趋势": "#7ee787", "反转": "#f0c674",
  "动能": "#ff7b72", "ATR波动": "#d2a8ff", "回归残差": "#79c0ff",
  "估值": "#ffa657", "规模": "#a5d6ff", "基本面": "#56d4dd",
  "其他": "#6e7681",
};

export const LAYOUT = {
  paper_bgcolor: "rgba(0,0,0,0)",
  plot_bgcolor: "rgba(0,0,0,0)",
  font: {family: "Noto Sans CJK SC, WenQuanYi Zen Hei, sans-serif", color: "#6b7a90", size: 11},
  margin: {l: 50, r: 20, t: 30, b: 40},
  xaxis: {gridcolor: "#e6ecf3", zerolinecolor: "#dde4ee"},
  yaxis: {gridcolor: "#e6ecf3", zerolinecolor: "#dde4ee"},
  legend: {orientation: "h", y: -0.2},
};

// 阈值
export const IC_FAIL = 0.02;        // |IC| 低于此 = 失效灰
export const IC_STRONG = 0.08;       // |IC| 颜色饱和上限
export const ICIR_FAIL = 0.3;        // |ICIR| 低于此 = 中性灰
export const BASE_WIN = 250;        // 基准/二阶滚动窗口
export const ROLL_WIN_D = 60;        // Page D 热图默认滚动窗口
export const MIN_COVERAGE = 0.6;    // 滚动窗口最小非空比例
export const MIN_COUNT = 10;         // 滚动窗口最小非空绝对数
export const CUSUM_THR = 0.02;       // CUSUM 触发阈值

// 因子生命周期状态
export const ST_COLOR = {
  healthy: "#16a34a", warning: "#f59e0b",
  degraded: "#f97316", failed: "#dc2626",
};

export const ST_TAG = {
  healthy: ["good", "Healthy 健康"],
  warning: ["warn", "Warning 预警"],
  degraded: ["warn", "Degraded 衰退"],
  failed: ["bad", "Failed 失效"],
};

export const ST_RANK = {healthy: 0, warning: 1, degraded: 2, failed: 3};

// K 线颜色
export const UP_COLOR = "#16a34a";
export const DOWN_COLOR = "#dc2626";
