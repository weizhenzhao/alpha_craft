#!/bin/bash
#
# 盘中实时流程（同花顺 iFinD 实时行情 + 聚宽基本面）
#
# 数据流：
#   ths_realtime_quotes.py  → data_daily/jq_daily/行情序列YYYYMMDD.xlsx（同花顺快照）
#   ths_realtime_quotes.py  → data/csi800_jq_index_daily.csv（指数直接合并，按日期覆盖）
#   jq_stock_fundamentals.py → data_daily/jq_fundamentals/基本面序列YYYYMMDD.csv
#   jq_stock_daily.py --source jq-daily --append --last-days 1 → data/csi800_jq_stock_daily.csv
#
# 说明：
#   - 股票实时快照写到 jq_daily 按日 xlsx，不直接合并到 csi800_jq_stock_daily.csv
#     由 jq_stock_daily.py 统一合并，避免数据源混杂
#   - 指数实时数据直接合并到 csi800_jq_index_daily.csv（按日期覆盖，盘后聚宽会再覆盖）
#   - 盘后请运行 postclose_pipeline.sh 用聚宽数据恢复一致性
#
# 用法:
#   ./realtime_pipeline.sh                          # 默认（前台）
#   ./realtime_pipeline.sh 2>&1 | tee realtime_$(date +%Y%m%d_%H%M).log  # 带日志
#   nohup ./realtime_pipeline.sh > realtime.log 2>&1 &  # 后台执行
#
# crontab（盘中尾盘 14:50 执行一次）：
#   50 14 * * 1-5 cd /root/autodl-tmp/alpha_craft && ./realtime_pipeline.sh
#
# 环境变量:
#   JQ_USER / JQ_PASSWORD   聚宽账号（jq_stock_fundamentals 必需）
#   THS_REFRESH_TOKEN       同花顺 refresh_token（默认用脚本内置）
#   TRADE_DATE              交易日 YYYY-MM-DD，默认今天（非交易日取最近一个）

set -e
export PATH="/root/miniconda3/bin:$PATH"
cd "$(dirname "$0")"
PROJECT_DIR="$(pwd)"
LOG_PREFIX="[realtime_pipeline]"

STOCK_ALL="data/csi800_jq_stock_daily.csv"
INDEX_DATA="data/csi800_jq_index_daily.csv"
JQ_DAILY_DIR="data_daily/jq_daily"
FUNDAMENTALS_DIR="data_daily/jq_fundamentals"

echo "$LOG_PREFIX ========== 开始执行 $(date '+%Y-%m-%d %H:%M:%S') =========="
echo "$LOG_PREFIX 模式: 盘中实时（同花顺 iFinD + 聚宽基本面）"

# ---------------------------------------------------------------------------
# 步骤 1/3: 同花顺实时行情
#   - 股票：写 data_daily/jq_daily/行情序列YYYYMMDD.xlsx（同花顺快照）
#   - 指数：直接合并到 data/csi800_jq_index_daily.csv（按日期覆盖）
# ---------------------------------------------------------------------------
echo "$LOG_PREFIX [1/3] 执行 ths_realtime_quotes.py 拉同花顺实时行情..."
THS_ARGS="--no-merge-panel"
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
# 步骤 2/3: 聚宽基本面 csv（实时流程也需要，jq_stock_daily.py 合并时会用）
# ---------------------------------------------------------------------------
echo "$LOG_PREFIX [2/3] 执行 jq_stock_fundamentals.py 拉当日基本面..."
if ! JQ_USER="${JQ_USER:-}" JQ_PASSWORD="${JQ_PASSWORD:-}" \
    python3 data_daily/jq_stock_fundamentals.py --last-days 1; then
    echo "$LOG_PREFIX 错误: jq_stock_fundamentals.py 执行失败（请检查 JQ_USER/JQ_PASSWORD 及网络）"
    exit 1
fi
if [[ ! -d "$FUNDAMENTALS_DIR" ]]; then
    echo "$LOG_PREFIX 错误: 未找到目录 $FUNDAMENTALS_DIR"
    exit 1
fi
echo "$LOG_PREFIX 基本面目录 $FUNDAMENTALS_DIR 已更新"

# ---------------------------------------------------------------------------
# 步骤 3/3: 合并股票 panel（从 jq_daily xlsx + 基本面 csv → csi800_jq_stock_daily.csv）
# ---------------------------------------------------------------------------
echo "$LOG_PREFIX [3/3] 执行 jq_stock_daily.py 合并股票 panel..."
if ! python3 data_daily/jq_stock_daily.py --source jq-daily --append --last-days 1; then
    echo "$LOG_PREFIX 错误: jq_stock_daily.py 执行失败"
    echo "$LOG_PREFIX 提示: 确认 jq_daily xlsx 与 $FUNDAMENTALS_DIR 已有对应日期"
    exit 1
fi
if [[ ! -f "$STOCK_ALL" ]]; then
    echo "$LOG_PREFIX 错误: 未找到 $STOCK_ALL"
    exit 1
fi
echo "$LOG_PREFIX 股票 panel $STOCK_ALL 已更新"

echo "$LOG_PREFIX ========== 实时流程完成 $(date '+%Y-%m-%d %H:%M:%S') =========="
echo "$LOG_PREFIX 提示: 盘后请运行 ./postclose_pipeline.sh 用聚宽数据恢复一致性"
