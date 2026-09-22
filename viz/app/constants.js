// 全局静态常量：股票池、因子主族配色、Plotly 默认布局、阈值
export const INDEX_KEYS = ["csi300"];  // 中证500/1000 先藏，只看沪深300

// 因子主族：与 factor_gen/build_factor_category_map.py 的 7 类英文分类对齐
// （factors.json 的 family 字段就是这些英文 key；展示层用 FAM_LABEL 转中文）
export const FAM_ORDER = [
  "momentum", "mean_reversion", "volatility", "volume_price", "liquidity", "fundamental", "other",
];

export const FAM_LABEL = {
  momentum: "动量/趋势",
  mean_reversion: "均值回归/超跌",
  volatility: "波动/振幅",
  volume_price: "量价关系",
  liquidity: "流动性/换手",
  fundamental: "基本面/规模/估值",
  other: "其他",
};

export const FAM_COLOR = {
  momentum: "#ff7b72", mean_reversion: "#7ee787", volatility: "#d2a8ff",
  volume_price: "#4cc4ff", liquidity: "#56d4dd", fundamental: "#f0b457", other: "#6e7681",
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

// K 线 / 涨跌：A 股惯例涨红跌蓝
export const UP_COLOR = "#dc2626";
export const DOWN_COLOR = "#16a34a";
export const UP_FILL = "rgba(220,38,38,.55)";
export const DOWN_FILL = "rgba(22,163,74,.55)";
