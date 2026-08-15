#!/bin/bash
# alpha_craft orchestrator — crontab entry point.
#
#   ./orchestrator.sh realtime   # 工作流 A：盘中实时预测 + 链式分析
#   ./orchestrator.sh postclose  # 工作流 B：盘后聚宽覆盖 + 链式分析
#
# crontab（周一至周五，自动跳过周末）：
#   50 14 * * 1-5  cd /root/autodl-tmp/alpha_craft && ./tools/orchestrator.sh realtime  >>logs/orchestrator_$(date +\%Y\%m\%d).log 2>&1
#   0  17 * * 1-5  cd /root/autodl-tmp/alpha_craft && ./tools/orchestrator.sh postclose >>logs/orchestrator_$(date +\%Y\%m\%d).log 2>&1
#
# 环境变量（建议在 ~/.alpha_craft.env 里 export，cron 里 source 它）：
#   CURSOR_API_KEY   链式分析必需；缺失则软跳过分析、不阻塞数据流水线
#   JQ_USER / JQ_PASSWORD   聚宽账号
#   ALPHA_CRAFT_MODEL 可选，默认 auto
set -euo pipefail
export PATH="/root/miniconda3/bin:$PATH"
cd "$(dirname "$0")/.."
PROJECT_DIR="$(pwd)"
PY="${ALPHA_CRAFT_PYTHON:-/root/miniconda3/bin/python3}"
TS="$(date '+%Y-%m-%d %H:%M:%S')"
LOGDIR="$PROJECT_DIR/logs"; mkdir -p "$LOGDIR"

MODE="${1:-}"
if [[ "$MODE" != "realtime" && "$MODE" != "postclose" ]]; then
    echo "[$TS] 用法: $0 {realtime|postclose}" >&2
    exit 2
fi

# 跳过周末（cron 的 1-5 已限制，这里再保险一次）
DOW="$(date +%u)"
if [[ "$DOW" -ge 6 ]]; then
    echo "[$TS] 周末，跳过 $MODE" >&2
    exit 0
fi

# 加载可选 env 文件
[[ -f "$HOME/.alpha_craft.env" ]] && set -a && . "$HOME/.alpha_craft.env" && set +a

# 防并发
LOCK="$LOGDIR/orchestrator_${MODE}.lock"
exec 9>"$LOCK"
if ! flock -n 9; then
    echo "[$TS] 另一个 $MODE 实例正在运行，跳过" >&2
    exit 0
fi

echo "[$TS] ========== orchestrator $MODE 开始 =========="

case "$MODE" in
    realtime)
        WF="$PY -m tools.cli workflow-realtime"
        ;;
    postclose)
        WF="$PY -m tools.cli workflow-postclose"
        ;;
esac

if $WF; then
    echo "[$TS] $MODE 数据流水线成功，触发链式分析..."
    # 软失败：分析挂了不影响已成功的数据流水线
    "$PY" tools/trigger_analysis.py || \
        echo "[$TS] trigger_analysis 退出 $?，分析可在 Cursor 里手动重跑" >&2
    echo "[$TS] ========== orchestrator $MODE 完成 =========="
    exit 0
else
    RC=$?
    echo "[$TS] $MODE 数据流水线失败 (exit $RC)，跳过分析。查看 logs/tools_$(date +%Y-%m-%d).log 定位失败步骤" >&2
    echo "[$TS] ========== orchestrator $MODE 失败 =========="
    exit $RC
fi
