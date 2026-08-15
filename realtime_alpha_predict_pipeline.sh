#!/bin/bash
#
# 盘中实时 + alpha 增量 + cache 更新 + 预测流程
#
# 数据流：
#   ths_realtime_quotes.py  → data_daily/jq_daily/行情序列YYYYMMDD.xlsx（同花顺快照）
#   ths_realtime_quotes.py  → data/csi800_jq_index_daily.csv（指数直接合并，按日期覆盖）
#   jq_stock_fundamentals.py → data_daily/jq_fundamentals/基本面序列YYYYMMDD.csv
#   jq_stock_daily.py --source jq-daily --append --last-days 1 → data/csi800_jq_stock_daily.csv
#   run_alphas191_incremental.py → alphas/Alphas191/2026/
#   factor_cache_update.py → factor_cache/factor_values.parquet（增量）
#   factor_predict.py → data/predict_linear.csv
#
# 说明：
#   - 本脚本前半部分与 realtime_pipeline.sh 完全一致：同花顺实时行情 + 聚宽基本面 + 合并股票 panel
#   - 后半部分追加 alpha 因子计算、factor_cache 增量更新、收益预测
#   - 盘后请运行 postclose_pipeline.sh 用聚宽数据恢复一致性
#
# 用法:
#   ./realtime_alpha_predict_pipeline.sh                          # 默认（前台）
#   ./realtime_alpha_predict_pipeline.sh 2>&1 | tee realtime_alpha_predict_$(date +%Y%m%d_%H%M).log  # 带日志
#   nohup ./realtime_alpha_predict_pipeline.sh > realtime_alpha_predict.log 2>&1 &  # 后台执行
#
# crontab（盘中 14:45 执行一次，仅工作日）:
#   45 14 * * 1-5 cd /root/autodl-tmp/alpha_craft && ./realtime_alpha_predict_pipeline.sh
#
# 环境变量:
#   JQ_USER / JQ_PASSWORD   聚宽账号（jq_stock_fundamentals 必需）
#   THS_REFRESH_TOKEN       同花顺 refresh_token（默认用脚本内置）
#   TRADE_DATE              交易日 YYYY-MM-DD，默认今天（非交易日取最近一个）

set -e
export PATH="/root/miniconda3/bin:$PATH"
export INDUSTRY_SOURCE=sw  # 统一使用申万一级行业分类
cd "$(dirname "$0")"
PROJECT_DIR="$(pwd)"
LOG_PREFIX="[realtime_alpha_predict]"

# universe 切换：ALPHA_UNIVERSE=csi300|csi500|csi800（默认 csi800）
UNIVERSE="${ALPHA_UNIVERSE:-csi800}"
export ALPHA_UNIVERSE="$UNIVERSE"
if [[ "$UNIVERSE" == "csi800" ]]; then
    STOCK_ALL="data/csi800_jq/csi800_jq_stock_daily.csv"
    INDEX_DATA="data/csi800_jq/csi800_jq_index_daily.csv"
    THS_INDEX_CODE="000906.SH"
    PREDICT_OUT="data/predict/predict_linear.csv"
else
    STOCK_ALL="data/${UNIVERSE}_jq/${UNIVERSE}_jq_stock_daily.csv"
    INDEX_DATA="data/${UNIVERSE}_jq/${UNIVERSE}_jq_index_daily.csv"
    THS_INDEX_CODE="${UNIVERSE/csi/000}"  # csi300→000300, csi500→000500 (近似，下面修正)
    if [[ "$UNIVERSE" == "csi300" ]]; then THS_INDEX_CODE="000300.SH"; fi
    if [[ "$UNIVERSE" == "csi500" ]]; then THS_INDEX_CODE="000905.SH"; fi
    PREDICT_OUT="data/predict/predict_${UNIVERSE}_linear.csv"
fi
JQ_DAILY_DIR="data_daily/jq_daily_${UNIVERSE}"
FUNDAMENTALS_DIR="data_daily/jq_fundamentals_${UNIVERSE}"

echo "$LOG_PREFIX universe=${UNIVERSE}"
echo "$LOG_PREFIX ========== 开始执行 $(date '+%Y-%m-%d %H:%M:%S') =========="
echo "$LOG_PREFIX 模式: 盘中实时 + alpha 增量 + cache 更新 + 预测"

# ---------------------------------------------------------------------------
# 步骤 1/6: 同花顺实时行情
#   - 股票：写 data_daily/jq_daily_{u}/行情序列YYYYMMDD.xlsx（同花顺快照）
#   - 指数：直接合并到 {u}_jq_index_daily.csv（按日期覆盖）
# ---------------------------------------------------------------------------
echo "$LOG_PREFIX [1/6] 执行 ths_realtime_quotes.py 拉同花顺实时行情..."
THS_ARGS="--no-merge-panel --codes-index $THS_INDEX_CODE --index-csv $INDEX_DATA"
if [[ -n "${TRADE_DATE:-}" ]]; then
    THS_ARGS="$THS_ARGS --trade-date $TRADE_DATE"
fi
if [[ -n "${THS_REFRESH_TOKEN:-}" ]]; then
    THS_ARGS="$THS_ARGS --refresh-token $THS_REFRESH_TOKEN"
fi
if ! python3 ths_realtime_quotes.py $THS_ARGS; then
    echo "$LOG_PREFIX 错误: ths_realtime_quotes.py 执行失败（请检查 THS_REFRESH_TOKEN、网络、是否交易时段）"
    exit 1
fi
echo "$LOG_PREFIX 同花顺实时行情已处理：股票快照 → $JQ_DAILY_DIR/，指数 → $INDEX_DATA"

# ---------------------------------------------------------------------------
# 步骤 2/6: 聚宽基本面 csv（实时流程也需要，jq_stock_daily.py 合并时会用）
# ---------------------------------------------------------------------------
echo "$LOG_PREFIX [2/6] 执行 jq_stock_fundamentals.py 拉当日基本面..."
if ! JQ_USER="${JQ_USER:-}" JQ_PASSWORD="${JQ_PASSWORD:-}" \
    python3 data_daily/jq_stock_fundamentals.py --last-days 1 --universe "$UNIVERSE"; then
    echo "$LOG_PREFIX 错误: jq_stock_fundamentals.py 执行失败（请检查 JQ_USER/JQ_PASSWORD 及网络）"
    exit 1
fi
if [[ ! -d "$FUNDAMENTALS_DIR" ]]; then
    echo "$LOG_PREFIX 错误: 未找到目录 $FUNDAMENTALS_DIR"
    exit 1
fi
echo "$LOG_PREFIX 基本面目录 $FUNDAMENTALS_DIR 已更新"

# ---------------------------------------------------------------------------
# 步骤 3/6: 合并股票 panel（从 jq_daily xlsx + 基本面 csv → {u}_jq_stock_daily.csv）
# ---------------------------------------------------------------------------
echo "$LOG_PREFIX [3/6] 执行 jq_stock_daily.py 合并股票 panel..."
if ! python3 data_daily/jq_stock_daily.py --source jq-daily --append --last-days 1 --overwrite --universe "$UNIVERSE"; then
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
# 步骤 4/6: 增量计算 alpha 因子（基于最新实时 panel）
# ---------------------------------------------------------------------------
echo "$LOG_PREFIX [4/6] 进入 factor_gen 执行 run_alphas191_incremental.py..."
cd "$PROJECT_DIR/factor_gen"
ALPHA_LIST="alpha192,alpha114,alpha140,alpha046,alpha163,alpha171,alpha184,alpha041,alpha048,alpha026,alpha121,alpha168,alpha196,alpha111,alpha012,alpha008,alpha099,alpha025,alpha042,alpha166,alpha142,alpha120,alpha037,alpha054,alpha061,alpha185,alpha098,alpha002,alpha156,alpha004,alpha062,alpha006,alpha183,alpha035,alpha072,alpha038,alpha108,alpha086,alpha039,alpha033,alpha007,alpha170,alpha165,alpha005,alpha032,alpha164,alpha016,alpha091,alpha015,alpha064,alpha144,alpha087,alpha136,alpha113,alpha182,alpha154,alpha103,alpha125,alpha157,alpha105,alpha056,alpha073,alpha104,alpha130,alpha191,alpha123,alpha092,alpha181,alpha148,alpha141,alpha085,alpha077,alpha127,alpha115,alpha013,alpha076,alpha129,alpha186,alpha119,alpha101,alpha107,alpha180,alpha068,alpha169,alpha028,alpha151,alpha152,alpha179,alpha060,alpha146,alpha044,alpha074,alpha084,alpha155,alpha058,alpha094,alpha135,alpha131,alpha075,alpha132,alpha036,alpha177,alpha134,alpha116,alpha122,alpha010,alpha145,alpha176,alpha188,alpha069,alpha011,alpha021,alpha162,alpha043,alpha045,alpha200,alpha178,alpha022,alpha109,alpha198,alpha117,alpha159,alpha158,alpha124,alpha205"
if ! python3 run_alphas191_incremental.py --workers 8 --alpha "$ALPHA_LIST" --overwrite --universe "$UNIVERSE"; then
    echo "$LOG_PREFIX 错误: run_alphas191_incremental.py 执行失败"
    exit 1
fi
cd "$PROJECT_DIR"
echo "$LOG_PREFIX alpha 因子增量计算完毕（基于实时 panel）"

# ---------------------------------------------------------------------------
# 步骤 5/6: 增量更新 factor_cache
# ---------------------------------------------------------------------------
echo "$LOG_PREFIX [5/6] 执行 factor_cache_update.py 更新因子缓存..."
cd "$PROJECT_DIR/factor_gen"
if ! python3 factor_cache_update.py --dates latest --workers 8 --overwrite --universe "$UNIVERSE"; then
    echo "$LOG_PREFIX 错误: factor_cache_update.py 执行失败"
    exit 1
fi
cd "$PROJECT_DIR"
echo "$LOG_PREFIX factor_cache 增量更新完毕"

# ---------------------------------------------------------------------------
# 步骤 6/6: 收益预测
# ---------------------------------------------------------------------------
echo "$LOG_PREFIX [6/6] 执行 factor_predict.py 预测..."
cd "$PROJECT_DIR/factor_gen"
if ! python3 factor_predict.py --top 5 --start-date 2025-01-01 --end-date 2026-12-31 --vol-lambda 0 --future-days 1 --universe "$UNIVERSE" --out "$PREDICT_OUT"; then
    echo "$LOG_PREFIX 错误: factor_predict.py 执行失败"
    exit 1
fi
cd "$PROJECT_DIR"
echo "$LOG_PREFIX 预测完毕，结果已保存到 $PREDICT_OUT"

echo "$LOG_PREFIX ========== 全部完成 $(date '+%Y-%m-%d %H:%M:%S') =========="
echo "$LOG_PREFIX 提示: 盘后请运行 ./postclose_pipeline.sh 用聚宽数据恢复一致性"
