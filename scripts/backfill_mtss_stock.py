#!/usr/bin/env python
"""全量回填股票级融资融券数据（只拉 mtss，不重拉行情）。"""
import sys, os, time
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data_daily"))
from jq_common import jq_auth, universe_index_code, universe_data_dir
from jq_sentiment_daily import fetch_stocks_by_day, fetch_mtss_history

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="csi300")
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--end", default=None)
    args = ap.parse_args()

    jq_auth()
    from jqdatasdk import get_trade_days

    index_code = universe_index_code(args.universe)
    out_dir = universe_data_dir(args.universe)
    end = args.end or pd.Timestamp.today().strftime("%Y-%m-%d")
    days = [pd.Timestamp(d).strftime("%Y-%m-%d")
            for d in get_trade_days(start_date=args.start, end_date=end)]
    start = days[0]

    csv_path = out_dir / f"{args.universe}_mtss_stock_daily.csv"
    print(f"全量回填股票级融资融券: {args.universe} {start} ~ {days[-1]} ({len(days)} 天)")
    print(f"输出: {csv_path}")

    # 成分股
    print("拉取逐日成分股...", flush=True)
    stocks_by_day = fetch_stocks_by_day(index_code, days)
    stocks_all = sorted({s for lst in stocks_by_day.values() for s in lst})
    print(f"涉及股票 {len(stocks_all)} 只")

    # mtss
    print("拉取融资融券...", flush=True)
    t0 = time.time()
    mtss_long = fetch_mtss_history(stocks_all, start, days[-1], stocks_by_day=stocks_by_day)
    print(f"拉取完成: {len(mtss_long)} 行 ({time.time()-t0:.0f}s)")

    # 合并已有数据
    if csv_path.exists():
        old = pd.read_csv(csv_path, encoding="utf-8-sig")
        combined = pd.concat([old, mtss_long], ignore_index=True)
        combined["date"] = combined["date"].astype(str).str[:10]  # 先统一类型
        combined = combined.drop_duplicates(subset=["date", "sec_code"], keep="last")  # 再去重
        combined = combined.sort_values(["date", "sec_code"]).reset_index(drop=True)
    else:
        combined = mtss_long.copy()
        combined["date"] = combined["date"].astype(str).str[:10]
        combined = combined.sort_values(["date", "sec_code"]).reset_index(drop=True)

    combined.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"写入 {csv_path}: 合计 {len(combined)} 行, 股票 {combined['sec_code'].nunique()} 只, "
          f"日期 {combined['date'].min()} ~ {combined['date'].max()}")

if __name__ == "__main__":
    main()
