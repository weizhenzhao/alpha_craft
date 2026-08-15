# keyword_sentiment_viewer：静态页 + SSE + 财联社实时 + Kimi
#
# 构建以本目录为 context：
#   cd web/keyword_sentiment_viewer
#
# 将 Kimi 密钥写入镜像（与本地 export MOONSHOT_API_KEY 后再跑 live_server 等价）：
#   docker build \
#     --build-arg MOONSHOT_API_KEY=sk-... \
#     -t keyword-sentiment-viewer:latest .
#
# 或在本目录准备好 .env 后：./deploy.sh
#
# 默认启动参数对齐本地：
#   python3 web/keyword_sentiment_viewer/live_server.py \\
#     --port 8765 --interval 5 --level C --max-items 3 --model moonshot-v1-8k
# 容器内需监听 0.0.0.0。
#
# 警告：密钥会留在镜像配置层中，切勿推送公共仓库。
#
# 运行：
#   docker run --rm -p 8765:8765 keyword-sentiment-viewer:latest

FROM python:3.11-slim-bookworm

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

COPY requirements-docker.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY . /app/

ARG MOONSHOT_API_KEY=
ARG KIMI_API_KEY=
ENV MOONSHOT_API_KEY=${MOONSHOT_API_KEY} \
    KIMI_API_KEY=${KIMI_API_KEY}

EXPOSE 8765

CMD ["python", "live_server.py", "--host", "0.0.0.0", "--port", "8765", "--interval", "5", "--level", "C", "--max-items", "3", "--model", "moonshot-v1-8k"]
