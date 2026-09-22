#!/bin/bash
# 全量重训（方向闸门口径）+ 重算 predict 一条龙
cd /Volumes/Elements/alpha_craft
PY=/Users/zhaoweizhen/opt/anaconda3/envs/py312/bin/python3
LOG=/tmp/retrain_all.log

echo "== start $(date '+%F %T') ==" >> "$LOG"
$PY factor_gen/rolling_train.py --universe csi300 --all --start 2025-01-02 --workers 4 >> "$LOG" 2>&1
echo "rolling_train exit=$?" >> "$LOG"
$PY factor_gen/factor_predict.py --universe csi300 --top 5 --start-date 2025-01-01 --end-date 2026-12-31 \
    --vol-lambda 0 --future-days 1 --out data/predict/predict_csi300_linear.csv >> "$LOG" 2>&1
echo "predict exit=$?" >> "$LOG"
echo "ALL_DONE $(date '+%F %T')" >> "$LOG"
