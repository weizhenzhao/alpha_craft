#!/bin/bash
#
# 每日盘后全流程（聚宽 jq 数据源）
#
# 指数/基本面/行业/日频 panel → alpha → cache → 滚动训练 → predict
# → 沪深300情绪 → 刷新大盘择时页
#
# 用法:
#   ./daily_pipeline.sh
#   ALPHA_UNIVERSE=csi300 ./daily_pipeline.sh
#   ./daily_pipeline.sh 2>&1 | tee logs/daily_pipeline_$(date +%Y%m%d_%H%M).log
#
# crontab（周一至周五 17:00）:
#   0 17 * * 1-5 cd /root/autodl-tmp/alpha_craft && ./daily_pipeline.sh
#
# 环境变量:
#   JQ_USER / JQ_PASSWORD   聚宽账号（必需）
#   ALPHA_UNIVERSE          csi300|csi500|csi800，默认 csi800
#   JQ_LAST_DAYS            日更回看交易日数，默认 5
#   ROLLING_TRAIN_WIN       滚动训练窗口（交易日），默认 250
#
set -e
export PATH="/root/miniconda3/bin:$PATH"
export INDUSTRY_SOURCE=sw  # 统一使用申万一级行业分类
cd "$(dirname "$0")"
PROJECT_DIR="$(pwd)"
LOG_PREFIX="[daily_pipeline]"

for arg in "$@"; do
    case "$arg" in
        --help|-h)
            sed -n '2,22p' "$0"
            exit 0
            ;;
        --realtime)
            echo "$LOG_PREFIX 已取消盘中模式，请直接跑盘后：./daily_pipeline.sh" >&2
            exit 2
            ;;
    esac
done

# universe 切换：ALPHA_UNIVERSE=csi300|csi500|csi800（默认 csi800）
UNIVERSE="${ALPHA_UNIVERSE:-csi800}"
export ALPHA_UNIVERSE="$UNIVERSE"
if [[ "$UNIVERSE" == "csi800" ]]; then
    INDEX_DATA="data/csi800_jq/csi800_jq_index_daily.csv"
    STOCK_ALL="data/csi800_jq/csi800_jq_stock_daily.csv"
    SW_INDUSTRY_CSV="data/csi800_jq/csi800_sw_industry.csv"
    PREDICT_OUT="data/predict/predict_linear.csv"
    CACHE_DIR="factor_cache"
    ALPHA_DIR="alphas/Alphas191/2026"
else
    INDEX_DATA="data/${UNIVERSE}_jq/${UNIVERSE}_jq_index_daily.csv"
    STOCK_ALL="data/${UNIVERSE}_jq/${UNIVERSE}_jq_stock_daily.csv"
    SW_INDUSTRY_CSV="data/${UNIVERSE}_jq/${UNIVERSE}_sw_industry.csv"
    PREDICT_OUT="data/predict/predict_${UNIVERSE}_linear.csv"
    CACHE_DIR="factor_cache_${UNIVERSE}"
    ALPHA_DIR="alphas/${UNIVERSE}/Alphas191/2026"
fi
FUNDAMENTALS_DIR="data_daily/jq_fundamentals_${UNIVERSE}"
INDUSTRY_DIR="data_daily/sw_industry_${UNIVERSE}"
JQ_LAST_DAYS="${JQ_LAST_DAYS:-5}"

echo "$LOG_PREFIX universe=${UNIVERSE}"
echo "$LOG_PREFIX ========== 开始执行 $(date '+%Y-%m-%d %H:%M:%S') =========="

# ===========================================================================
# 收盘后正式流程
# ===========================================================================
echo "$LOG_PREFIX 模式: 收盘后正式流程"
echo "$LOG_PREFIX 数据源: 聚宽 jq（指数 + jq_fundamentals + jq_industry + jq_daily → 股票 panel），回看 ${JQ_LAST_DAYS} 个交易日"

# ---------------------------------------------------------------------------
# 步骤 1/8: 聚宽中证800 指数日频（增量）
# ---------------------------------------------------------------------------
echo "$LOG_PREFIX [1/8] 执行 jq_index_daily.py 增量更新指数..."
if ! python3 data_daily/jq_index_daily.py --append --last-days "$JQ_LAST_DAYS" --universe "$UNIVERSE"; then
    echo "$LOG_PREFIX 错误: jq_index_daily.py 执行失败（请检查 JQ_USER/JQ_PASSWORD 及网络）"
    exit 1
fi
if [[ ! -f "$INDEX_DATA" ]]; then
    echo "$LOG_PREFIX 错误: 未找到 $INDEX_DATA"
    exit 1
fi
echo "$LOG_PREFIX 指数数据 $INDEX_DATA 已更新"

# ---------------------------------------------------------------------------
# 步骤 2/8: 聚宽基本面 csv（增量）
# ---------------------------------------------------------------------------
echo "$LOG_PREFIX [2/8] 执行 jq_stock_fundamentals.py 增量更新基本面..."
if ! python3 data_daily/jq_stock_fundamentals.py --last-days "$JQ_LAST_DAYS" --universe "$UNIVERSE"; then
    echo "$LOG_PREFIX 错误: jq_stock_fundamentals.py 执行失败"
    exit 1
fi
if [[ ! -d "$FUNDAMENTALS_DIR" ]]; then
    echo "$LOG_PREFIX 错误: 未找到目录 $FUNDAMENTALS_DIR"
    exit 1
fi
echo "$LOG_PREFIX 基本面目录 $FUNDAMENTALS_DIR 已更新"

# ---------------------------------------------------------------------------
# 步骤 3/8: 申万一级行业 csv（增量，统一行业分类口径）
# ---------------------------------------------------------------------------
echo "$LOG_PREFIX [3/8] 执行 jq_stock_industry.py 增量更新申万一级行业..."
if ! python3 data_daily/jq_stock_industry.py \
    --level sw_l1 --output-dir "$INDUSTRY_DIR" --panel-csv "$SW_INDUSTRY_CSV" \
    --last-days "$JQ_LAST_DAYS" --universe "$UNIVERSE"; then
    echo "$LOG_PREFIX 错误: jq_stock_industry.py 执行失败"
    exit 1
fi
if [[ ! -f "$SW_INDUSTRY_CSV" ]]; then
    echo "$LOG_PREFIX 错误: 未找到 $SW_INDUSTRY_CSV"
    exit 1
fi
echo "$LOG_PREFIX 申万行业 panel $SW_INDUSTRY_CSV 已更新"

# ---------------------------------------------------------------------------
# 步骤 4/8: jq 日频 xlsx（data_daily/jq_daily/行情序列*.xlsx，仅行情）
# ---------------------------------------------------------------------------
echo "$LOG_PREFIX [4/8] 执行 jqdata_daily.py 导出 jq_daily xlsx..."
if ! python3 data_daily/jqdata_daily.py --last-days "$JQ_LAST_DAYS" --universe "$UNIVERSE"; then
    echo "$LOG_PREFIX 错误: jqdata_daily.py 执行失败（请检查 JQ_USER/JQ_PASSWORD 及网络）"
    exit 1
fi
echo "$LOG_PREFIX jq_daily xlsx 已更新"

# ---------------------------------------------------------------------------
# 步骤 5/8: 从 jq_daily xlsx + 基本面 csv 合并成分股 panel（增量）
# ---------------------------------------------------------------------------
echo "$LOG_PREFIX [5/8] 执行 jq_stock_daily.py（--source jq-daily）合并股票 panel..."
if ! python3 data_daily/jq_stock_daily.py --source jq-daily --append --last-days "$JQ_LAST_DAYS" --universe "$UNIVERSE"; then
    echo "$LOG_PREFIX 错误: jq_stock_daily.py 执行失败"
    echo "$LOG_PREFIX 提示: 确认 jq_daily xlsx 与 $FUNDAMENTALS_DIR 已有对应日期"
    exit 1
fi
if [[ ! -f "$STOCK_ALL" ]]; then
    echo "$LOG_PREFIX 错误: 未找到 $STOCK_ALL"
    exit 1
fi
echo "$LOG_PREFIX 股票 panel $STOCK_ALL 已更新"

# ---------------------------------------------------------------------------
# 步骤 6/8: 计算 alpha 因子
# ---------------------------------------------------------------------------
echo "$LOG_PREFIX [6/8] 进入 factor_gen 执行 run_alphas191_incremental.py..."
cd "$PROJECT_DIR/factor_gen"
# 按因子缓存实际入模列计算（勿再写死 125 个：缓存多出来的 alpha001 漏一天会让 cache_update 拒写）
if ! python3 run_alphas191_incremental.py --workers 6 --alpha-from-cache --universe "$UNIVERSE"; then
    echo "$LOG_PREFIX 错误: run_alphas191_incremental.py 执行失败"
    exit 1
fi
cd "$PROJECT_DIR"
echo "$LOG_PREFIX alpha 因子计算完毕"

# ---------------------------------------------------------------------------
# 步骤 7/8: 增量更新 factor_cache（不做线性回归；权重需定期离线跑 factor_train_raw）
# ---------------------------------------------------------------------------
echo "$LOG_PREFIX [7/8] 执行 factor_cache_update.py 更新因子缓存..."
cd "$PROJECT_DIR/factor_gen"
if ! python3 factor_cache_update.py --dates latest --workers 6 --universe "$UNIVERSE"; then
    echo "$LOG_PREFIX 错误: factor_cache_update.py 执行失败"
    exit 1
fi
cd "$PROJECT_DIR"
echo "$LOG_PREFIX factor_cache 增量更新完毕"

# ---------------------------------------------------------------------------
# 步骤 7.5/8: 滚动训练（周度到期才重训；筛因子用生命周期 healthy）
# 训练窗口由 ROLLING_TRAIN_WIN 控制，默认 250 个交易日
# 每日运行但未到期时会自动跳过（rolling_train.py 内置到期检查）
# ---------------------------------------------------------------------------
echo "$LOG_PREFIX [7.5/8] 执行 rolling_train.py（滚动训练，周度到期重训，train_win=${ROLLING_TRAIN_WIN:-250}）..."
cd "$PROJECT_DIR/factor_gen"
if ! python3 rolling_train.py --universe "$UNIVERSE" --train-win "${ROLLING_TRAIN_WIN:-250}"; then
    echo "$LOG_PREFIX 警告: rolling_train.py 执行失败，将沿用已有 rolling_weights.json"
fi
cd "$PROJECT_DIR"
echo "$LOG_PREFIX 滚动训练检查完毕"

# ---------------------------------------------------------------------------
# 步骤 8/8: 收益预测
# ---------------------------------------------------------------------------
echo "$LOG_PREFIX [8/8] 执行 factor_predict.py 预测..."
cd "$PROJECT_DIR/factor_gen"
if ! python3 factor_predict.py --top 5 --start-date 2025-01-01 --end-date 2026-12-31 --vol-lambda 0 --future-days 1 --universe "$UNIVERSE" --out "$PREDICT_OUT"; then
    echo "$LOG_PREFIX 错误: factor_predict.py 执行失败"
    exit 1
fi
cd "$PROJECT_DIR"
echo "$LOG_PREFIX 预测完毕，结果已保存到 $PREDICT_OUT"

# 一致性断言：predict 成品必须比因子缓存新（防中断补跑留下的旧 CSV）
python3 scripts/predict_sync_check.py --universe "$UNIVERSE" || \
    echo "$LOG_PREFIX 警告: predict 与缓存不一致，建议 scripts/predict_sync_check.py --fix"

# ---------------------------------------------------------------------------
# 步骤 9: 沪深300 情绪指标（大盘择时页只用 csi300；融资融券常滞后，回看 JQ_LAST_DAYS）
# ---------------------------------------------------------------------------
echo "$LOG_PREFIX [9] 执行 jq_sentiment_daily.py 更新沪深300情绪（大盘择时）..."
if ! python3 data_daily/jq_sentiment_daily.py --universe csi300 --last-days "$JQ_LAST_DAYS"; then
    echo "$LOG_PREFIX 错误: jq_sentiment_daily.py 执行失败（大盘择时页未更新）"
    exit 1
fi
echo "$LOG_PREFIX 情绪数据 data/csi300_jq/csi300_sentiment_daily.csv 已更新"

# ---------------------------------------------------------------------------
# 步骤 10: 刷新大盘择时报告（viz「大盘择时」页）
# ---------------------------------------------------------------------------
echo "$LOG_PREFIX [10] 执行 regen_echarts_report.py 刷新大盘择时页..."
if ! python3 scripts/regen_echarts_report.py; then
    echo "$LOG_PREFIX 错误: regen_echarts_report.py 执行失败"
    exit 1
fi
echo "$LOG_PREFIX 大盘择时报告 docs/sentiment_timing_study/echarts_report.html 已更新"

echo "$LOG_PREFIX ========== 全部完成 $(date '+%Y-%m-%d %H:%M:%S') =========="
