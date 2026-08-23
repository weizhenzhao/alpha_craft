#!/bin/bash
#
# 每日全流程（聚宽 jq 数据源，不依赖 iFinD / ths_realtime）
#
# 两种模式：
#   1) 收盘后正式流程（默认）：8 步，拉正式日频 panel → alpha → cache → predict
#      建议周一至周五 17:00 执行（收盘后，周六周日不触发）
#
#   2) 盘中实时流程（--realtime）：4 步，用 jq_realtime_quotes 拉实时分钟行情
#      增量合并 panel → 增量 alpha → cache → predict
#      建议尾盘 14:50 执行一次，辅助尾盘决策（分钟级，非 tick）
#      注：实时模式假设成分股/行业/基本面 csv 已由收盘后流程或历史运行生成
#
# 用法:
#   ./daily_pipeline.sh              # 收盘后正式流程（前台）
#   ./daily_pipeline.sh --realtime   # 盘中实时流程
#   REALTIME=1 ./daily_pipeline.sh   # 盘中实时流程（等价 --realtime）
#   ./daily_pipeline.sh 2>&1 | tee daily_pipeline_$(date +%Y%m%d_%H%M).log  # 带日志
#   nohup ./daily_pipeline.sh > daily_pipeline.log 2>&1 &  # 后台执行



# 盘中尾盘 14:50 跑一次实时预测
# ./daily_pipeline.sh --realtime

# 收盘后 17:00 跑正式流程
# ./daily_pipeline.sh

# 带 crontab：
# 50 14 * * 1-5 cd /root/autodl-tmp/alpha_craft && ./daily_pipeline.sh --realtime
# 0  17 * * 1-5 cd /root/autodl-tmp/alpha_craft && ./daily_pipeline.sh


#
# 环境变量:
#   JQ_USER / JQ_PASSWORD   聚宽账号（jq_index_daily / jq_stock_fundamentals / jq_stock_industry / jqdata_daily / jq_realtime_quotes 必需）
#   JQ_LAST_DAYS            日更回看交易日数，默认 5（覆盖节假日）
#   ROLLING_TRAIN_WIN       滚动训练窗口（交易日），默认 250；例如 500
#   REALTIME                =1 时启用盘中实时流程（等价 --realtime）
#







set -e
export PATH="/root/miniconda3/bin:$PATH"
export INDUSTRY_SOURCE=sw  # 统一使用申万一级行业分类
cd "$(dirname "$0")"
PROJECT_DIR="$(pwd)"
LOG_PREFIX="[daily_pipeline]"

# 解析 --realtime 参数
REALTIME_FLAG="${REALTIME:-0}"
for arg in "$@"; do
    case "$arg" in
        --realtime) REALTIME_FLAG=1 ;;
        --help|-h)
            sed -n '2,30p' "$0"
            exit 0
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
# 盘中实时流程：jq_realtime_quotes → 增量 alpha → cache → predict
# ===========================================================================
if [[ "$REALTIME_FLAG" == "1" ]]; then
    echo "$LOG_PREFIX 模式: 盘中实时（--realtime），分钟级行情增量合并 panel"
    echo "$LOG_PREFIX 数据源: 聚宽 jq get_price(1m) 实时聚合"

    # ---------------------------------------------------------------------------
    # 步骤 R1/4: 聚宽实时行情（股票 1m 聚合 + 指数 1m 聚合）
    # 增量合并到 csi800_jq_stock_daily.csv 与 csi800_jq_index_daily.csv
    # ---------------------------------------------------------------------------
    echo "$LOG_PREFIX [R1/4] 执行 jq_realtime_quotes.py 拉实时行情并合并 panel..."
    if ! python3 data_daily/jq_realtime_quotes.py --merge-panel --no-xlsx --panel-csv "$STOCK_ALL" --index-csv "$INDEX_DATA"; then
        echo "$LOG_PREFIX 错误: jq_realtime_quotes.py 执行失败（请检查 JQ_USER/JQ_PASSWORD、网络、是否交易时段）"
        exit 1
    fi
    if [[ ! -f "$STOCK_ALL" ]]; then
        echo "$LOG_PREFIX 错误: 未找到 $STOCK_ALL"
        exit 1
    fi
    echo "$LOG_PREFIX 实时行情已增量合并 → $STOCK_ALL + $INDEX_DATA"

    # ---------------------------------------------------------------------------
    # 步骤 R2/4: 增量计算 alpha 因子（基于最新实时 panel）
    # ---------------------------------------------------------------------------
    echo "$LOG_PREFIX [R2/4] 进入 factor_gen 执行 run_alphas191_incremental.py..."
    cd "$PROJECT_DIR/factor_gen"
    ALPHA_LIST="alpha192,alpha114,alpha140,alpha046,alpha163,alpha171,alpha184,alpha041,alpha048,alpha026,alpha121,alpha168,alpha196,alpha111,alpha012,alpha008,alpha099,alpha025,alpha042,alpha166,alpha142,alpha120,alpha037,alpha054,alpha061,alpha185,alpha098,alpha002,alpha156,alpha004,alpha062,alpha006,alpha183,alpha035,alpha072,alpha038,alpha108,alpha086,alpha039,alpha033,alpha007,alpha170,alpha165,alpha005,alpha032,alpha164,alpha016,alpha091,alpha015,alpha064,alpha144,alpha087,alpha136,alpha113,alpha182,alpha154,alpha103,alpha125,alpha157,alpha105,alpha056,alpha073,alpha104,alpha130,alpha191,alpha123,alpha092,alpha181,alpha148,alpha141,alpha085,alpha077,alpha127,alpha115,alpha013,alpha076,alpha129,alpha186,alpha119,alpha101,alpha107,alpha180,alpha068,alpha169,alpha028,alpha151,alpha152,alpha179,alpha060,alpha146,alpha044,alpha074,alpha084,alpha155,alpha058,alpha094,alpha135,alpha131,alpha075,alpha132,alpha036,alpha177,alpha134,alpha116,alpha122,alpha010,alpha145,alpha176,alpha188,alpha069,alpha011,alpha021,alpha162,alpha043,alpha045,alpha200,alpha178,alpha022,alpha109,alpha198,alpha117,alpha159,alpha158,alpha124,alpha205"
    if ! python3 run_alphas191_incremental.py --workers 4 --alpha "$ALPHA_LIST" --universe "$UNIVERSE"; then
        echo "$LOG_PREFIX 错误: run_alphas191_incremental.py 执行失败"
        exit 1
    fi
    cd "$PROJECT_DIR"
    echo "$LOG_PREFIX alpha 因子增量计算完毕（基于实时 panel）"

    # ---------------------------------------------------------------------------
    # 步骤 R3/4: 增量更新 factor_cache
    # ---------------------------------------------------------------------------
    echo "$LOG_PREFIX [R3/4] 执行 factor_cache_update.py 更新因子缓存..."
    cd "$PROJECT_DIR/factor_gen"
    if ! python3 factor_cache_update.py --dates latest --workers 4 --universe "$UNIVERSE"; then
        echo "$LOG_PREFIX 错误: factor_cache_update.py 执行失败"
        exit 1
    fi
    cd "$PROJECT_DIR"
    echo "$LOG_PREFIX factor_cache 增量更新完毕"

    # ---------------------------------------------------------------------------
    # 步骤 R4/4: 收益预测
    # ---------------------------------------------------------------------------
    echo "$LOG_PREFIX [R4/4] 执行 factor_predict.py 预测..."
    cd "$PROJECT_DIR/factor_gen"
    if ! python3 factor_predict.py --top 5 --start-date 2025-01-01 --end-date 2026-12-31 --vol-lambda 0 --future-days 1 --universe "$UNIVERSE" --out "$PREDICT_OUT"; then
        echo "$LOG_PREFIX 错误: factor_predict.py 执行失败"
        exit 1
    fi
    cd "$PROJECT_DIR"
    echo "$LOG_PREFIX 预测完毕，结果已保存到 $PREDICT_OUT"

    echo "$LOG_PREFIX ========== 实时流程完成 $(date '+%Y-%m-%d %H:%M:%S') =========="
    exit 0
fi

# ===========================================================================
# 收盘后正式流程（默认）：8 步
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
ALPHA_LIST="alpha192,alpha114,alpha140,alpha046,alpha163,alpha171,alpha184,alpha041,alpha048,alpha026,alpha121,alpha168,alpha196,alpha111,alpha012,alpha008,alpha099,alpha025,alpha042,alpha166,alpha142,alpha120,alpha037,alpha054,alpha061,alpha185,alpha098,alpha002,alpha156,alpha004,alpha062,alpha006,alpha183,alpha035,alpha072,alpha038,alpha108,alpha086,alpha039,alpha033,alpha007,alpha170,alpha165,alpha005,alpha032,alpha164,alpha016,alpha091,alpha015,alpha064,alpha144,alpha087,alpha136,alpha113,alpha182,alpha154,alpha103,alpha125,alpha157,alpha105,alpha056,alpha073,alpha104,alpha130,alpha191,alpha123,alpha092,alpha181,alpha148,alpha141,alpha085,alpha077,alpha127,alpha115,alpha013,alpha076,alpha129,alpha186,alpha119,alpha101,alpha107,alpha180,alpha068,alpha169,alpha028,alpha151,alpha152,alpha179,alpha060,alpha146,alpha044,alpha074,alpha084,alpha155,alpha058,alpha094,alpha135,alpha131,alpha075,alpha132,alpha036,alpha177,alpha134,alpha116,alpha122,alpha010,alpha145,alpha176,alpha188,alpha069,alpha011,alpha021,alpha162,alpha043,alpha045,alpha200,alpha178,alpha022,alpha109,alpha198,alpha117,alpha159,alpha158,alpha124,alpha205"
if ! python3 run_alphas191_incremental.py --workers 4 --alpha "$ALPHA_LIST" --universe "$UNIVERSE"; then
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
if ! python3 factor_cache_update.py --dates latest --workers 4 --universe "$UNIVERSE"; then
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

echo "$LOG_PREFIX ========== 全部完成 $(date '+%Y-%m-%d %H:%M:%S') =========="
