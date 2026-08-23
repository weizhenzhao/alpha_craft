"""市场状态识别（Regime Detection）—— 规则法基线。

基于中证 800 指数日行情，用硬阈值规则把每个交易日判为
  bull      上涨趋势
  sideways  震荡
  bear      危机 / 下跌

规则（v10，参考 waylandz 第 12 课规则法模板）：
  if vol_pctile_20d > 0.80:                      bear   (危机优先)
  elif ADX(14) > 25 and ret_20d > 5%:             bull
  elif ADX(14) < 20 and vol_pctile_20d < 0.40:    sideways
  else:                                           sideways (过渡归震荡)

仓位控制（只判断大跌空仓）：
  bear   -> top_n = 0
  others -> top_n = 5

输出 factor_cache/market_regime_daily.csv，列：
  dt, close, ret_1d, ret_20d, vol_20d, vol_pctile_20d, adx_14, regime, top_n

用法：
  python factor_gen/regime_detector.py
  python factor_gen/regime_detector.py --index data/csi800_jq_index_daily.csv \
         --out factor_cache/market_regime_daily.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INDEX = ROOT / "data" / "csi800_jq_index_daily.csv"
DEFAULT_OUT = ROOT / "factor_cache" / "market_regime_daily.csv"
DEFAULT_CONFIG = ROOT / "factor_cache" / "regime_config.json"

# v10 规则阈值（可被 config 覆盖）
DEFAULT_CONFIG_DICT = {
    "method": "rule_based",
    "rules": {
        "vol_window": 20,
        "adx_window": 14,
        "ret_window": 20,
        "crisis_vol_pctile": 0.80,
        "bull_adx_threshold": 25,
        "bull_ret_threshold_pct": 5.0,
        "sideways_adx_threshold": 20,
        "sideways_vol_pctile_max": 0.40
    },
    "position_gate": {
        "top_n_normal": 5,
        "top_n_flat": 0
    }
}


# ---------------- ADX 计算 ----------------

def compute_adx(high: np.ndarray, low: np.ndarray, close: np.ndarray,
                window: int = 14) -> np.ndarray:
    """标准 ADX(14) 计算。

    返回与输入等长的数组，前 2*window 个值为 NaN。
    """
    n = len(close)
    adx = np.full(n, np.nan)

    # True Range
    prev_close = np.concatenate([[np.nan], close[:-1]])
    tr = np.maximum.reduce([
        high - low,
        np.abs(high - prev_close),
        np.abs(low - prev_close)
    ])

    # Directional Movement
    up_move = high[1:] - high[:-1]
    down_move = low[:-1] - low[1:]
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    plus_dm = np.concatenate([[0.0], plus_dm])
    minus_dm = np.concatenate([[0.0], minus_dm])

    # Wilder 平滑（指数平滑，alpha=1/window）
    alpha = 1.0 / window
    tr_smooth = np.full(n, np.nan)
    plus_dm_smooth = np.full(n, np.nan)
    minus_dm_smooth = np.full(n, np.nan)
    if n < window + 1:
        return adx
    # 初始化：前 window 日的求和
    tr_smooth[window] = tr[1:window + 1].sum()
    plus_dm_smooth[window] = plus_dm[1:window + 1].sum()
    minus_dm_smooth[window] = minus_dm[1:window + 1].sum()
    for i in range(window + 1, n):
        tr_smooth[i] = tr_smooth[i - 1] - tr_smooth[i - 1] / window + tr[i]
        plus_dm_smooth[i] = plus_dm_smooth[i - 1] - plus_dm_smooth[i - 1] / window + plus_dm[i]
        minus_dm_smooth[i] = minus_dm_smooth[i - 1] - minus_dm_smooth[i - 1] / window + minus_dm[i]

    # +DI / -DI
    with np.errstate(divide="ignore", invalid="ignore"):
        plus_di = 100.0 * plus_dm_smooth / tr_smooth
        minus_di = 100.0 * minus_dm_smooth / tr_smooth
        di_sum = plus_di + minus_di
        di_diff = np.abs(plus_di - minus_di)
        dx = np.where(di_sum > 0, 100.0 * di_diff / di_sum, np.nan)

    # ADX = DX 的 Wilder 均值平滑（注意：ADX 是 DX 的平均，不是求和）
    start = 2 * window
    if n <= start:
        return adx
    adx[start] = np.nanmean(dx[window + 1:start + 1])
    for i in range(start + 1, n):
        adx[i] = adx[i - 1] - adx[i - 1] / window + dx[i] / window
    return adx


# ---------------- 主流程 ----------------

def build_regime(index_csv: Path, config: dict) -> pd.DataFrame:
    rules = config["rules"]
    gate = config["position_gate"]

    idx = pd.read_csv(index_csv)
    idx = idx.rename(columns={"trade_date": "dt", "pct_change": "ret_1d"})
    idx["dt"] = pd.to_datetime(idx["dt"]).dt.strftime("%Y-%m-%d")
    idx = idx.sort_values("dt").reset_index(drop=True)

    close = idx["close"].to_numpy()
    high = idx["high"].to_numpy()
    low = idx["low"].to_numpy()

    # 20d 收益率（百分比）
    ret_window = rules["ret_window"]
    idx["ret_20d"] = (close / np.roll(close, ret_window) - 1.0) * 100.0
    idx.loc[:ret_window - 1, "ret_20d"] = np.nan

    # 20d 已实现波动率（年化）
    vol_window = rules["vol_window"]
    rets = np.diff(np.log(close), prepend=close[0])
    rets = pd.Series(rets)
    vol_20d = rets.rolling(vol_window).std().to_numpy() * np.sqrt(252) * 100
    idx["vol_20d"] = vol_20d

    # 波动率历史分位（用全部历史做分位，避免未来函数用滚动分位更稳）
    # 这里用 expanding 分位：当日 vol 在此前所有日 vol 中的分位
    vol_series = pd.Series(idx["vol_20d"])
    vol_pctile = vol_series.expanding().rank(pct=True)
    idx["vol_pctile_20d"] = vol_pctile.to_numpy()

    # ADX(14)
    adx_window = rules["adx_window"]
    idx["adx_14"] = compute_adx(high, low, close, window=adx_window)

    # ---- 规则判定 ----
    adx = idx["adx_14"].to_numpy()
    ret = idx["ret_20d"].to_numpy()
    vol_p = idx["vol_pctile_20d"].to_numpy()

    regime = np.full(len(idx), "sideways", dtype=object)
    # 危机优先：高波动 + 20d 收益为负（暴涨引起的高波动不算危机）
    crisis_mask = (vol_p > rules["crisis_vol_pctile"]) & (ret < 0)
    regime[crisis_mask] = "bear"
    # 上涨趋势
    bull_mask = (adx > rules["bull_adx_threshold"]) & \
                (ret > rules["bull_ret_threshold_pct"]) & \
                (~crisis_mask)
    regime[bull_mask] = "bull"
    # 震荡（默认已是 sideways，但显式标记满足条件的）
    side_mask = (adx < rules["sideways_adx_threshold"]) & \
                (vol_p < rules["sideways_vol_pctile_max"]) & \
                (~crisis_mask) & (~bull_mask)
    regime[side_mask] = "sideways"
    # 过渡期（不满足以上任何条件）也归 sideways，已在默认值中体现

    idx["regime"] = regime

    # 仓位 gate：只判断大跌空仓
    top_n = np.where(idx["regime"].to_numpy() == "bear",
                     gate["top_n_flat"],
                     gate["top_n_normal"])
    idx["top_n"] = top_n

    # NaN 行（前期数据不足）的 regime 设为 NaN，避免误判
    invalid = idx[["adx_14", "ret_20d", "vol_20d"]].isna().any(axis=1)
    idx.loc[invalid, "regime"] = np.nan
    idx.loc[invalid, "top_n"] = np.nan

    out_cols = ["dt", "close", "ret_1d", "ret_20d", "vol_20d",
               "vol_pctile_20d", "adx_14", "regime", "top_n"]
    return idx[out_cols]


def save_config(config: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--index", default=str(DEFAULT_INDEX))
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = p.parse_args()

    # 优先读取已有 config（允许用户手动调参）；不存在时用默认值并写入
    config_path = Path(args.config)
    if config_path.exists():
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                config = json.load(f)
            print(f"已读取配置 {config_path}")
        except Exception:
            config = DEFAULT_CONFIG_DICT
            save_config(config, config_path)
    else:
        config = DEFAULT_CONFIG_DICT
        save_config(config, config_path)

    df = build_regime(Path(args.index), config)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"已写入 {out_path}（{len(df)} 个交易日）")

    # 统计各状态分布
    valid = df.dropna(subset=["regime"])
    print("\n=== 状态分布 ===")
    print(valid["regime"].value_counts().to_string())
    print(f"\n=== 末日状态 ===")
    print(valid.tail(5).to_string(index=False))


if __name__ == "__main__":
    main()
