"""向量化 compute_lifecycle_status 与旧逐元素实现的一致性测试。

随机生成多组 IC 序列（含 NaN、跳变、长 streak），断言两实现逐元素相等。
"""
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, "/Volumes/Elements/alpha_craft")
from factor_gen.rolling_train import compute_lifecycle_status, compute_lifecycle_status_loop


def make_series(rng, n):
    x = rng.standard_normal(n).cumsum() * 0.01
    # 注入结构性事件：深跌段、低位徘徊段、NaN 段
    if n > 300:
        x[100:160] -= 0.5          # 深跌 → degraded/failed
        x[400:500] = 0.001          # |IC| 极低段
        x[600:620] = np.nan         # NaN 段
        x[700:780] -= 1.0           # 更长深跌
    return pd.Series(x, index=pd.date_range("2018-01-01", periods=n, freq="B"))


def test_equivalence():
    rng = np.random.default_rng(7)
    total = 0
    for trial in range(30):
        n = int(rng.integers(50, 2200))
        s = make_series(rng, n)
        for win, k, dur in [(60, 1.5, 20), (20, 1.0, 5), (60, 2.0, 10), (20, 1.5, 3)]:
            a = compute_lifecycle_status(s, win=win, k_thr=k, dur_days=dur)
            b = compute_lifecycle_status_loop(s, win=win, k_thr=k, dur_days=dur)
            assert list(a.index) == list(b.index), f"index mismatch trial={trial}"
            sa, sb = a.tolist(), b.tolist()
            for i, (x, y) in enumerate(zip(sa, sb)):
                assert x == y, (
                    f"trial={trial} n={n} win={win} k={k} dur={dur} i={i}: "
                    f"vec={x!r} loop={y!r}\nctx: {sa[max(0,i-3):i+4]} vs {sb[max(0,i-3):i+4]}"
                )
            total += 1
    print(f"PASS: {total} 组参数 × 序列全部逐元素一致")


def test_empty():
    s = pd.Series(dtype=float)
    a = compute_lifecycle_status(s)
    b = compute_lifecycle_status_loop(s)
    assert a.empty and b.empty
    print("PASS: 空序列")


def test_all_nan():
    s = pd.Series(np.nan, index=pd.date_range("2020-01-01", periods=100, freq="B"))
    a = compute_lifecycle_status(s)
    b = compute_lifecycle_status_loop(s)
    assert (a == "unknown").all() and (b == "unknown").all()
    print("PASS: 全 NaN")


if __name__ == "__main__":
    test_equivalence()
    test_empty()
    test_all_nan()
