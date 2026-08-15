#!/bin/bash
# 安装每日 17:00 定时任务
# 用法: ./scripts/install_cron_daily_pipeline.sh

set -e
cd "$(dirname "$0")/.."
PROJECT_DIR="$(pwd)"

# 创建日志目录
mkdir -p "$PROJECT_DIR/logs"

# 生成 crontab 行（1-5 = 周一到周五，周六周日不触发）
CRON_LINE="0 17 * * 1-5 cd $PROJECT_DIR && ./daily_pipeline.sh >> logs/daily_pipeline.log 2>&1"

echo "将添加以下 crontab 任务:"
echo "  $CRON_LINE"
echo ""
read -p "是否继续? (y/n) " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "已取消"
    exit 0
fi

# 检查是否已存在
if crontab -l 2>/dev/null | grep -q "daily_pipeline.sh"; then
    echo "检测到已有 daily_pipeline 任务，请手动编辑: crontab -e"
    exit 1
fi

# 添加新任务
(crontab -l 2>/dev/null; echo "$CRON_LINE") | crontab -
echo "已添加 crontab 任务。查看: crontab -l"
