#!/usr/bin/env python3
"""情感特征线性回归：预测个股日涨跌幅。

特征（默认）：情感得分、行业情感得分、宏观情感得分
目标：涨跌幅(%)
训练集：2025 年；测试集：2026 年

示例：
  python3 cls_news/sentiment_linear_regression.py
  python3 cls_news/sentiment_linear_regression.py --output cls_news/data/sentiment_regression_report.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

_PKG = Path(__file__).resolve().parent
_PROJECT = _PKG.parent
if str(_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PROJECT))

from cls_news.paths import SENTIMENT_ALL_CSV, UNIVERSE_CSV  # noqa: E402

FEATURE_COLS_CN = ("情感得分", "行业情感得分", "宏观情感得分")
TARGET_COL_CN = "涨跌幅(%)"
DATE_COL_CN = "交易日"
CODE_COL_CN = "代码"

_READ_UNIVERSE_COLS = frozenset({CODE_COL_CN, "dt", TARGET_COL_CN, "时间"})


def _load_returns(
    universe_csv: Path,
    *,
    codes: set[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    """从 getMktEqud 读取 (代码, 交易日, 涨跌幅)。"""
    chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        universe_csv,
        usecols=lambda c: c in _READ_UNIVERSE_COLS,
        chunksize=500_000,
        low_memory=False,
    ):
        if "dt" in chunk.columns:
            chunk[DATE_COL_CN] = pd.to_datetime(chunk["dt"], errors="coerce")
        elif "时间" in chunk.columns:
            chunk[DATE_COL_CN] = pd.to_datetime(chunk["时间"], errors="coerce")
        else:
            continue
        chunk[DATE_COL_CN] = chunk[DATE_COL_CN].dt.normalize()
        chunk[CODE_COL_CN] = chunk[CODE_COL_CN].astype(str)
        chunk = chunk.dropna(subset=[DATE_COL_CN, TARGET_COL_CN])
        chunk = chunk[(chunk[DATE_COL_CN] >= start) & (chunk[DATE_COL_CN] <= end)]
        chunk = chunk[chunk[CODE_COL_CN].isin(codes)]
        if chunk.empty:
            continue
        chunk[TARGET_COL_CN] = pd.to_numeric(chunk[TARGET_COL_CN], errors="coerce")
        chunks.append(chunk[[CODE_COL_CN, DATE_COL_CN, TARGET_COL_CN]])

    if not chunks:
        return pd.DataFrame(columns=[CODE_COL_CN, DATE_COL_CN, TARGET_COL_CN])
    out = pd.concat(chunks, ignore_index=True)
    return out.drop_duplicates([CODE_COL_CN, DATE_COL_CN], keep="last")


def load_dataset(
    sentiment_csv: Path,
    universe_csv: Path,
) -> pd.DataFrame:
    panel = pd.read_csv(sentiment_csv, low_memory=False)
    panel[DATE_COL_CN] = pd.to_datetime(panel[DATE_COL_CN], errors="coerce").dt.normalize()
    panel[CODE_COL_CN] = panel[CODE_COL_CN].astype(str)

    for col in FEATURE_COLS_CN:
        panel[col] = pd.to_numeric(panel[col], errors="coerce")

    start = panel[DATE_COL_CN].min()
    end = panel[DATE_COL_CN].max()
    codes = set(panel[CODE_COL_CN].unique())
    rets = _load_returns(universe_csv, codes=codes, start=start, end=end)

    df = panel.merge(rets, on=[CODE_COL_CN, DATE_COL_CN], how="inner")
    df = df.dropna(subset=[TARGET_COL_CN])
    for col in FEATURE_COLS_CN:
        df[col] = df[col].fillna(0.0)
    return df


def _year_mask(dates: pd.Series, year: int) -> np.ndarray:
    return dates.dt.year.to_numpy() == year


def _eval_split(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "split": name,
        "n": int(len(y_true)),
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": rmse,
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "y_mean": float(np.mean(y_true)),
    }


def run_regression(
    df: pd.DataFrame,
    *,
    train_year: int,
    test_year: int,
) -> tuple[LinearRegression, pd.DataFrame, pd.DataFrame]:
    train_mask = _year_mask(df[DATE_COL_CN], train_year)
    test_mask = _year_mask(df[DATE_COL_CN], test_year)

    if train_mask.sum() == 0:
        raise SystemExit(f"训练集为空：{train_year} 年无样本")
    if test_mask.sum() == 0:
        raise SystemExit(f"测试集为空：{test_year} 年无样本")

    x_train = df.loc[train_mask, FEATURE_COLS_CN].to_numpy(dtype=float)
    y_train = df.loc[train_mask, TARGET_COL_CN].to_numpy(dtype=float)
    x_test = df.loc[test_mask, FEATURE_COLS_CN].to_numpy(dtype=float)
    y_test = df.loc[test_mask, TARGET_COL_CN].to_numpy(dtype=float)

    model = LinearRegression()
    model.fit(x_train, y_train)

    metrics = pd.DataFrame(
        [
            _eval_split(f"train_{train_year}", y_train, model.predict(x_train)),
            _eval_split(f"test_{test_year}", y_test, model.predict(x_test)),
        ]
    )

    coef = pd.DataFrame(
        {
            "feature": ["截距", *FEATURE_COLS_CN],
            "coefficient": [model.intercept_, *model.coef_],
        }
    )
    return model, metrics, coef


def main() -> None:
    ap = argparse.ArgumentParser(description="情感得分线性回归（2025 训练 / 2026 测试）")
    ap.add_argument("--sentiment-csv", type=Path, default=SENTIMENT_ALL_CSV)
    ap.add_argument("--universe-csv", type=Path, default=UNIVERSE_CSV)
    ap.add_argument("--train-year", type=int, default=2025)
    ap.add_argument("--test-year", type=int, default=2026)
    ap.add_argument(
        "--output",
        type=Path,
        default=None,
        help="可选：保存测试集预测 (代码, 交易日, 涨跌幅, y_pred, 三情感特征)",
    )
    args = ap.parse_args()

    print(f"加载面板: {args.sentiment_csv}")
    print(f"行情源: {args.universe_csv}")
    df = load_dataset(args.sentiment_csv, args.universe_csv)
    print(f"样本数: {len(df)}, 日期 {df[DATE_COL_CN].min().date()} ~ {df[DATE_COL_CN].max().date()}")

    model, metrics, coef = run_regression(
        df, train_year=args.train_year, test_year=args.test_year
    )

    print("\n=== 回归系数 ===")
    print(coef.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    print("\n=== 拟合效果 ===")
    print(metrics.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    if args.output:
        test_mask = _year_mask(df[DATE_COL_CN], args.test_year)
        pred = model.predict(df.loc[test_mask, FEATURE_COLS_CN].to_numpy(dtype=float))
        out = df.loc[test_mask, [CODE_COL_CN, DATE_COL_CN, TARGET_COL_CN, *FEATURE_COLS_CN]].copy()
        out["预测涨跌幅(%)"] = pred
        args.output.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(args.output, index=False, encoding="utf-8-sig")
        print(f"\n测试集预测已写入: {args.output}")


if __name__ == "__main__":
    main()
