#!/bin/bash
# 安装实盘定时任务：盘后出清单 + 开盘自动连 QMT 下单。
#   ./scripts/install_cron_live.sh          # 交互确认
#   ./scripts/install_cron_live.sh --yes    # 直接写入
#
# 交易日（周一至周五）:
#   17:05  ./live_pipeline.sh         数据更新 + 选股清单
#    9:25  ./live_pipeline.sh auto    连 QMT → 先卖后买
#   14:50  ./live_pipeline.sh sell    尾盘再扫一遍止盈/到期
set -e
cd "$(dirname "$0")/.."
PROJECT_DIR="$(pwd)"
mkdir -p "$PROJECT_DIR/logs"

MARKER="live_pipeline.sh"
LINES=(
  "5 17 * * 1-5 cd $PROJECT_DIR && ./live_pipeline.sh >> logs/live.log 2>&1"
  "25 9 * * 1-5 cd $PROJECT_DIR && ./live_pipeline.sh auto >> logs/live.log 2>&1"
  "50 14 * * 1-5 cd $PROJECT_DIR && ./live_pipeline.sh sell >> logs/live.log 2>&1"
)

echo "将添加以下 crontab 任务:"
printf '  %s\n' "${LINES[@]}"
echo ""

if [[ "${1:-}" != "--yes" ]]; then
    read -p "是否继续? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "已取消"
        exit 0
    fi
fi

if crontab -l 2>/dev/null | grep -q "$MARKER"; then
    echo "已有 live_pipeline 任务，请手动检查: crontab -l"
    crontab -l 2>/dev/null | grep "$MARKER" || true
    exit 0
fi

(crontab -l 2>/dev/null; printf '%s\n' "${LINES[@]}") | crontab -
echo "已写入 crontab。查看: crontab -l"
echo "Mac 睡眠时 cron 不会跑，交易日请保持开机且 QMT HTTP 服务在虚拟机里开着。"
