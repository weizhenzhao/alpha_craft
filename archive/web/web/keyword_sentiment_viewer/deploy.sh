#!/usr/bin/env bash
# 以本目录为根构建并启动容器。
#
# 与在仓库根目录本地运行等价（示例）：
#   export MOONSHOT_API_KEY='sk-...'
#   python3 web/keyword_sentiment_viewer/live_server.py \\
#     --port 8765 --interval 5 --level C --max-items 3 --model moonshot-v1-8k
#
# Docker：若存在 .env（含 MOONSHOT_API_KEY），会 source 后以 build-arg 写入镜像；
# 运行时使用镜像内 CMD（含上述 interval / level / max-items / model，host 为 0.0.0.0）。
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${IMAGE:-keyword-sentiment-viewer:latest}"
PORT="${PORT:-8765}"

cd "$SCRIPT_DIR"

if [[ -f "$SCRIPT_DIR/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$SCRIPT_DIR/.env"
  set +a
fi

docker build \
  --build-arg MOONSHOT_API_KEY="${MOONSHOT_API_KEY:-}" \
  --build-arg KIMI_API_KEY="${KIMI_API_KEY:-}" \
  -t "$IMAGE" .

exec docker run --rm \
  -p "${PORT}:8765" \
  "$IMAGE"
