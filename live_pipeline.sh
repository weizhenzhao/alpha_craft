#!/bin/bash
#
# 实盘一键流水线（csi300）
#
#   ./live_pipeline.sh          盘后：数据更新 → 因子 → 滚动训练 → 选股清单（不下单）
#   ./live_pipeline.sh buy      开盘：按买入清单下单（VOTE2 门控 / 涨停跳过 / 资金等分）
#   ./live_pipeline.sh sell     盘中或盘后：止盈 / 到期卖出（含 T+1 守卫）
#   ./live_pipeline.sh status   查看 QMT 持仓 / 挂单 / 资金
#   ./live_pipeline.sh ping     测试 QMT 连接
#
# 前置条件:
#   盘后模式需要 JQ_USER / JQ_PASSWORD（聚宽账号）
#   QMT_BASE_URL 默认 http://10.211.55.5:10086（Parallels 虚拟机里的 QMT）
#
# crontab 全自动（交易日 17:05 跑盘后，次日 9:35 买入）:
#   5 17 * * 1-5  cd /Volumes/Elements/alpha_craft && ./live_pipeline.sh      >> logs/live.log 2>&1
#   35 9 * * 1-5  cd /Volumes/Elements/alpha_craft && ./live_pipeline.sh buy  >> logs/live.log 2>&1
#
set -e
cd "$(dirname "$0")"
export ALPHA_UNIVERSE=csi300
export QMT_BASE_URL="${QMT_BASE_URL:-http://10.211.55.5:10086}"
# 让 daily_pipeline.sh 里的 python3 指向本机 anaconda 环境
export PATH="/Users/zhaoweizhen/opt/anaconda3/envs/py312/bin:$PATH"

MODE="${1:-daily}"
case "$MODE" in
    daily)
        if [[ -z "$JQ_USER" || -z "$JQ_PASSWORD" ]]; then
            echo "错误: 盘后模式需要 JQ_USER / JQ_PASSWORD 环境变量（聚宽账号）" >&2
            exit 1
        fi
        echo "== [1/2] 盘后数据流水线（数据→因子→权重→预测）=="
        ./daily_pipeline.sh
        echo "== [2/2] 内存直算选股 + VOTE2 门控 → 买入清单 =="
        python3 factor_gen/qmt_trader.py --action predict
        echo "== [3/3] predict 一致性检查 =="
        python3 scripts/predict_sync_check.py --fix
        echo "== 完成。明日开盘执行: ./live_pipeline.sh buy =="
        ;;
    buy|sell|status|ping)
        python3 factor_gen/qmt_trader.py --action "$MODE"
        ;;
    test_order)
        python3 factor_gen/qmt_trader.py --action test_order
        ;;
    *)
        echo "用法: $0 [daily|buy|sell|status|ping]" >&2
        exit 2
        ;;
esac
