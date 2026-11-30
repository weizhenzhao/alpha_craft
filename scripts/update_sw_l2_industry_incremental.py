#!/usr/bin/env python3
"""增量更新: 沪深300 申万二级(sw_l2)行业 panel。

backfill_sw_l2_industry.py 是全量重拉(季度采样×12年, 聚宽额度消耗大);
本脚本只补既有 panel max_dt 之后的缺口:
  1. 读既有 panel 的 max dt;
  2. 采样 (max_dt, 今日] 内的季度首交易日 + 最后一日(与全量脚本同语义);
  3. 对每个采样日 get_industry(sw_l2) 拉快照;
  4. 对行情 panel 中 dt > max_dt 的行 merge_asof 补行业, 拼回既有文件整体重写。

行业归属变化极慢, 缺口内用季度首日快照 as-of 关联即可(与全量脚本一致)。
命名约定: 保留 jq sw_l2 原生名称(含 II/III 级别后缀), 与既有 csi300 文件一致。

用法:
  python scripts/update_sw_l2_industry_incremental.py [--universe csi300|csi500|csi1000]
  python scripts/update_sw_l2_industry_incremental.py --end 2026-10-13
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, str(ROOT / "data_daily"))

from jq_common import jq_auth, jq_to_ifind, load_trade_days  # noqa: E402

OUT = ROOT / "data/{u}_jq/{u}_sw_industry_l2.csv"
PANEL = ROOT / "data/{u}_jq/{u}_jq_stock_daily.csv"
BATCH = 1800


def fetch_snap(codes_jq: list[str], d: str) -> pd.DataFrame:
    """按 1800 一批拉 sw_l2 快照, 返回 (代码, SW_L2, SW_L2_CODE, dt)。"""
    from jqdatasdk import get_industry

    rows: list[dict] = []
    for i in range(0, len(codes_jq), BATCH):
        chunk = codes_jq[i : i + BATCH]
        resp = get_industry(chunk, date=d) or {}
        for jqc in chunk:
            info = resp.get(jqc) or {}
            li = info.get("sw_l2") or {}
            name = str(li.get("industry_name", "")).strip()
            sw_code = str(li.get("industry_code", "")).strip()
            if name and name.lower() != "nan":
                rows.append({"代码": jq_to_ifind(jqc), "SW_L2": name,
                             "SW_L2_CODE": sw_code, "dt": pd.Timestamp(d)})
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="csi300",
                    help="universe: csi300|csi500|csi1000（决定 data/{u}_jq/ 下的 L2 panel 与行情 panel 路径）")
    ap.add_argument("--end", default=pd.Timestamp.today().strftime("%Y-%m-%d"))
    ap.add_argument("--jq-user", default=os.environ.get("JQ_USER"))
    ap.add_argument("--jq-password", default=os.environ.get("JQ_PASSWORD"))
    args = ap.parse_args()

    out = Path(str(OUT).format(u=args.universe))
    panel = Path(str(PANEL).format(u=args.universe))

    if not out.is_file():
        print(f"缺少既有 panel {out}, 请先运行 backfill_sw_l2_all_universes.py 全量回填")
        return 1
    existing = pd.read_csv(out, encoding="utf-8-sig", low_memory=False)
    existing["dt"] = existing["dt"].astype(str).str[:10]
    max_dt = existing["dt"].max()
    print(f"[{args.universe}] 既有 panel: {len(existing)} 行, max_dt={max_dt}")

    panel_df = pd.read_csv(panel, usecols=["dt", "代码"], low_memory=False)
    panel_df["dt"] = pd.to_datetime(panel_df["dt"]).dt.strftime("%Y-%m-%d")
    tail = panel_df[panel_df["dt"] > max_dt]
    if tail.empty:
        print("行情 panel 无新日期, 无需更新")
        return 0
    tail_days = sorted(tail["dt"].unique())
    print(f"待补交易日 ({len(tail_days)}): {tail_days[0]} … {tail_days[-1]}")

    # 采样: 季度首交易日 + 最后一日(与全量脚本同语义)
    ds = pd.Series(pd.to_datetime(tail_days))
    picks = sorted(set(ds.groupby([ds.dt.year, ds.dt.quarter]).first().dt.strftime("%Y-%m-%d"))
                   | {tail_days[-1]})
    print(f"采样日: {picks}")

    jq_auth(args.jq_user, args.jq_password)
    from jqdatasdk import get_query_count
    print("聚宽额度:", get_query_count(), flush=True)

    snaps: list[pd.DataFrame] = []
    for i, d in enumerate(picks, 1):
        codes = tail[tail["dt"] <= d]["代码"].astype(str).str.strip().unique().tolist()
        codes_jq = [c.replace(".SZ", ".XSHE").replace(".SH", ".XSHG") for c in codes]
        try:
            snap = fetch_snap(codes_jq, d)
        except Exception as e:  # noqa: BLE001 单日失败继续, 全失败则不写盘
            print(f"[{i}/{len(picks)}] {d}: 拉取失败 {e}")
            continue
        snaps.append(snap)
        print(f"[{i}/{len(picks)}] {d}: {len(snap)} 只", flush=True)

    if not snaps:
        print("所有采样日拉取失败, 不写盘")
        return 1

    ind = pd.concat(snaps, ignore_index=True).sort_values(["dt", "代码"]).reset_index(drop=True)
    tail_sorted = tail.copy()
    tail_sorted["dt"] = pd.to_datetime(tail_sorted["dt"])  # 与快照 dt 同型, merge_asof 要求
    tail_sorted = tail_sorted.sort_values("dt").reset_index(drop=True)
    merged = pd.merge_asof(tail_sorted, ind, on="dt", by="代码", direction="backward")
    n_missing = int(merged["SW_L2"].isna().sum())
    merged = merged.dropna(subset=["SW_L2"])
    new_rows = merged[["dt", "代码", "SW_L2"]].rename(columns={"SW_L2": "行业类型"})
    new_rows["dt"] = new_rows["dt"].dt.strftime("%Y-%m-%d")  # 与既有文件 dt 格式统一

    out_df = pd.concat([existing, new_rows], ignore_index=True)
    out_df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n已写 {out}: 追加 {len(new_rows)} 行 (缺口中未匹配行业 {n_missing} 行已跳过), "
          f"合计 {len(out_df)} 行, max_dt={out_df['dt'].max()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())