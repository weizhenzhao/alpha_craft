#!/bin/bash
#
# 盘后正式流程（聚宽 jq 数据源，覆盖盘中同花顺快照）
#
# 数据流：
#   jqdata_daily.py          → data_daily/jq_daily/行情序列YYYYMMDD.xlsx（覆盖同花顺快照）
#   jq_index_daily.py        → data/csi800_jq_index_daily.csv（指数增量，覆盖同花顺实时）
#   jq_stock_fundamentals.py → data_daily/jq_fundamentals/基本面序列YYYYMMDD.csv
#   jq_stock_daily.py --source jq-daily --append --last-days 1 → data/csi800_jq_stock_daily.csv
#
# 说明：
#   - 本流程用聚宽数据覆盖盘中同花顺快照，恢复 panel 数据一致性
#   - 建议周一至周五 17:00 执行（收盘后，周六周日不触发）
#   - 若盘中未运行 realtime_pipeline.sh，本流程可独立执行
#
# 用法:
#   ./postclose_pipeline.sh                          # 默认（前台）
#   ./postclose_pipeline.sh 2>&1 | tee postclose_$(date +%Y%m%d_%H%M).log  # 带日志
#   nohup ./postclose_pipeline.sh > postclose.log 2>&1 &  # 后台执行
#
# crontab（收盘后 17:00 执行）：
#   0 17 * * 1-5 cd /root/autodl-tmp/alpha_craft && ./postclose_pipeline.sh
#
# 环境变量:
#   JQ_USER / JQ_PASSWORD   聚宽账号（必需）
#   JQ_START / JQ_END        指定起止日期（YYYY-MM-DD），最高优先级，
#                            用于补跑/覆盖特定交易日（如盘后未替换的某几天）
#                            仅设 JQ_END 时起止同日；仅设 JQ_START 时 end=JQ_START。
#   JQ_LAST_DAYS            可选：回看最近 N 个交易日；设置后优先于"默认当天"。
#                            不设任何日期变量时，默认用当天日期（--start today --end today）。
#   示例:
#     ./postclose_pipeline.sh                                   # 默认当天
#     JQ_START=2026-07-09 JQ_END=2026-07-10 ./postclose_pipeline.sh
#     JQ_LAST_DAYS=3 ./postclose_pipeline.sh

set -e
export PATH="/root/miniconda3/bin:$PATH"
cd "$(dirname "$0")"
PROJECT_DIR="$(pwd)"
LOG_PREFIX="[postclose_pipeline]"

INDEX_DATA="data/csi800_jq_index_daily.csv"
STOCK_ALL="data/csi800_jq_stock_daily.csv"
JQ_DAILY_DIR="data_daily/jq_daily"
FUNDAMENTALS_DIR="data_daily/jq_fundamentals"
JQ_LAST_DAYS="${JQ_LAST_DAYS:-}"

# 日期参数优先级: JQ_START/JQ_END > JQ_LAST_DAYS > 默认当天
if [[ -n "${JQ_START:-}" || -n "${JQ_END:-}" ]]; then
    _start="${JQ_START:-$JQ_END}"
    _end="${JQ_END:-$JQ_START}"
    DATE_ARGS="--start ${_start} --end ${_end}"
    DATE_MODE="指定区间 ${_start} ~ ${_end}（覆盖该区间每个交易日）"
elif [[ -n "${JQ_LAST_DAYS}" ]]; then
    DATE_ARGS="--last-days ${JQ_LAST_DAYS}"
    DATE_MODE="回看 ${JQ_LAST_DAYS} 个交易日"
else
    _today="$(date '+%Y-%m-%d')"
    DATE_ARGS="--start ${_today} --end ${_today}"
    DATE_MODE="默认当天 ${_today}"
fi

echo "$LOG_PREFIX ========== 开始执行 $(date '+%Y-%m-%d %H:%M:%S') =========="
echo "$LOG_PREFIX 模式: 盘后正式流程（聚宽 jq 数据源，覆盖盘中同花顺快照）"
echo "$LOG_PREFIX ${DATE_MODE}"

# ---------------------------------------------------------------------------
# 步骤 1/4: 聚宽日频行情 xlsx（覆盖 jq_daily 中的同花顺快照）
# ---------------------------------------------------------------------------
echo "$LOG_PREFIX [1/4] 执行 jqdata_daily.py 导出聚宽日频 xlsx..."
if ! JQ_USER="${JQ_USER:-}" JQ_PASSWORD="${JQ_PASSWORD:-}" \
    python3 data_daily/jqdata_daily.py $DATE_ARGS; then
    echo "$LOG_PREFIX 错误: jqdata_daily.py 执行失败（请检查 JQ_USER/JQ_PASSWORD 及网络）"
    exit 1
fi
echo "$LOG_PREFIX 聚宽日频 xlsx 已更新（覆盖盘中同花顺快照）→ $JQ_DAILY_DIR"

# ---------------------------------------------------------------------------
# 步骤 2/4: 聚宽中证800 指数日频（增量写入 csv，覆盖同花顺实时）
# ---------------------------------------------------------------------------
echo "$LOG_PREFIX [2/4] 执行 jq_index_daily.py 增量更新指数..."
if ! JQ_USER="${JQ_USER:-}" JQ_PASSWORD="${JQ_PASSWORD:-}" \
    python3 data_daily/jq_index_daily.py --append $DATE_ARGS; then
    echo "$LOG_PREFIX 错误: jq_index_daily.py 执行失败（请检查 JQ_USER/JQ_PASSWORD 及网络）"
    exit 1
fi
if [[ ! -f "$INDEX_DATA" ]]; then
    echo "$LOG_PREFIX 错误: 未找到 $INDEX_DATA"
    exit 1
fi
echo "$LOG_PREFIX 指数数据 $INDEX_DATA 已更新（覆盖同花顺实时）"

# ---------------------------------------------------------------------------
# 步骤 3/4: 聚宽基本面 csv（增量）
# ---------------------------------------------------------------------------
echo "$LOG_PREFIX [3/4] 执行 jq_stock_fundamentals.py 增量更新基本面..."
if ! JQ_USER="${JQ_USER:-}" JQ_PASSWORD="${JQ_PASSWORD:-}" \
    python3 data_daily/jq_stock_fundamentals.py $DATE_ARGS; then
    echo "$LOG_PREFIX 错误: jq_stock_fundamentals.py 执行失败"
    exit 1
fi
if [[ ! -d "$FUNDAMENTALS_DIR" ]]; then
    echo "$LOG_PREFIX 错误: 未找到目录 $FUNDAMENTALS_DIR"
    exit 1
fi
echo "$LOG_PREFIX 基本面目录 $FUNDAMENTALS_DIR 已更新"

# ---------------------------------------------------------------------------
# 步骤 4/4: 合并股票 panel（从 jq_daily xlsx + 基本面 csv → csi800_jq_stock_daily.csv）
# ---------------------------------------------------------------------------
echo "$LOG_PREFIX [4/4] 执行 jq_stock_daily.py 合并股票 panel..."
if ! python3 data_daily/jq_stock_daily.py --source jq-daily --append $DATE_ARGS; then
    echo "$LOG_PREFIX 错误: jq_stock_daily.py 执行失败"
    echo "$LOG_PREFIX 提示: 确认 jq_daily xlsx 与 $FUNDAMENTALS_DIR 已有对应日期"
    exit 1
fi
if [[ ! -f "$STOCK_ALL" ]]; then
    echo "$LOG_PREFIX 错误: 未找到 $STOCK_ALL"
    exit 1
fi
echo "$LOG_PREFIX 股票 panel $STOCK_ALL 已更新（聚宽数据）"

echo "$LOG_PREFIX ========== 盘后流程完成 $(date '+%Y-%m-%d %H:%M:%S') =========="
echo "$LOG_PREFIX panel 数据已恢复为聚宽数据，可继续执行 alpha 计算 + 预测"
