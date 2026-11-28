#!/usr/bin/env python3
"""同花顺概念导出 CSV → data/ths_concept/ 适配产物（兼容 jq 概念 schema）。

数据源（iFinD 手动导出到 ~/Downloads/同花顺概念/，路径可 --src 覆盖）:
  ths_concept_list.csv        概念列表 concept_code(885xxx.TI)/concept_name/available_date
  ths_concept_member_YYYY.csv 每周一成分快照 time/concept_code/concept_name/code(.SZ/.SH/.BJ)
  ths_concept_daily.csv       概念指数日行情 time/concept_code/close/prev_close/ret_concept

产物（与 data/jq_extra/ 概念文件同 schema，供仪表盘/服务端无缝切换）:
  concept_list.csv            概念列表 concept_code,name,start_date
  concept_members_latest.csv  最新周快照成分 concept_code,jq_code（.SZ→.XSHE/.SH→.XSHG/.BJ 保留）
  ths_concept_daily.csv       概念指数日行情（按 (time,concept_code) 合并去重，追加式）
  ths_members_all.parquet     全部周快照归档（供未来按日期 as-of 下钻）
  ingest_meta.json            源文件 mtime 记录（无新导出则秒级跳过）

聚宽旧文件（data/jq_extra/concept_*.csv）不动：vote2/top3 等 SC 码量化链路继续使用。

用法:
  python3 scripts/ingest_ths_concept.py               # 增量消化（默认 ~/Downloads/同花顺概念）
  python3 scripts/ingest_ths_concept.py --src <dir>   # 指定导出目录
  python3 scripts/ingest_ths_concept.py --force       # 忽略 mtime 强制重跑
"""
import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent.parent
DEFAULT_SRC = Path.home() / "Downloads" / "同花顺概念"
DST = BASE / "data" / "ths_concept"

_TO_JQ = {".SZ": ".XSHE", ".SH": ".XSHG"}   # .BJ 保留原后缀（聚宽行情无北交所，前端显示"无行情"沉底）


def log(msg: str) -> None:
    print(msg, flush=True)


def to_jq_code(code: str) -> str:
    code = str(code)
    suf = code[-3:]
    return code[:-3] + _TO_JQ.get(suf, suf)


def load_meta() -> dict:
    p = DST / "ingest_meta.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def save_meta(meta: dict) -> None:
    (DST / "ingest_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")


def src_mtime(src: Path) -> dict:
    """导出目录各源文件的 mtime 表（含按年成分文件）。"""
    out = {}
    for p in sorted(src.glob("*.csv")):
        out[p.name] = int(p.stat().st_mtime)
    return out


def ingest_list(src: Path) -> pd.DataFrame:
    """概念列表 → concept_list.csv（concept_code,name,start_date）。"""
    df = pd.read_csv(src / "ths_concept_list.csv", engine="pyarrow",
                     usecols=["concept_code", "concept_name", "available_date", "disabled_date"],
                     dtype=str)
    n_all = len(df)
    df = df[df["disabled_date"].isna()]          # 下架概念剔除（当前 0 个，防御性）
    df = df.rename(columns={"concept_name": "name", "available_date": "start_date"})
    df = df[["concept_code", "name", "start_date"]].sort_values(
        ["start_date", "concept_code"], kind="stable").reset_index(drop=True)
    df.to_csv(DST / "concept_list.csv", index=False, encoding="utf-8-sig")
    log(f"概念列表: {len(df)} 个（源 {n_all}，剔除下架 {n_all - len(df)}）→ concept_list.csv")
    return df


def ingest_members(src: Path, changed: bool) -> pd.DataFrame:
    """全部按年周快照 → 最新快照 concept_members_latest.csv + 全量归档 parquet。"""
    latest_p = DST / "concept_members_latest.csv"
    all_p = DST / "ths_members_all.parquet"
    files = sorted(src.glob("ths_concept_member_*.csv"))
    if not files:
        raise FileNotFoundError(f"{src} 下无 ths_concept_member_*.csv")
    if not changed and latest_p.exists() and all_p.exists():
        log("成分快照: 源未变化，跳过（沿用现有产物）")
        return pd.read_csv(latest_p, encoding="utf-8-sig", dtype=str)

    frames, latest_snaps = [], []
    for p in files:
        df = pd.read_csv(p, engine="pyarrow",
                         usecols=["time", "concept_code", "code"], dtype=str)
        # 每个文件只留其最新一个快照日，压缩 concat 体量；全局最新再二选一
        t_max = df["time"].max()
        latest_snaps.append(df[df["time"] == t_max])
        frames.append(df)
    all_df = pd.concat(frames, ignore_index=True)
    snap = pd.concat(latest_snaps, ignore_index=True)
    t_global = snap["time"].max()
    snap = snap[snap["time"] == t_global].drop_duplicates(["concept_code", "code"])

    all_df["jq_code"] = all_df["code"].map(to_jq_code)
    all_df = all_df.drop_duplicates(["time", "concept_code", "jq_code"]).sort_values(
        ["time", "concept_code"], kind="stable").reset_index(drop=True)
    all_df.to_parquet(all_p, index=False)

    snap = snap.copy()
    snap["jq_code"] = snap["code"].map(to_jq_code)
    snap = snap[["concept_code", "jq_code"]].drop_duplicates()
    snap.to_csv(latest_p, index=False, encoding="utf-8-sig")
    n_bj = snap["jq_code"].str.endswith(".BJ").sum()
    log(f"成分快照: 最新 {t_global} · {snap['concept_code'].nunique()} 概念 · "
        f"{len(snap)} 条成分（北交所 {n_bj} 条无聚宽行情，前端沉底）→ concept_members_latest.csv")
    log(f"周快照归档: {len(all_df)} 行 / {all_df['time'].nunique()} 个快照日 → ths_members_all.parquet")
    return snap


def ingest_daily(src: Path, changed: bool) -> pd.DataFrame:
    """概念指数日行情 → ths_concept_daily.csv（按 (time,concept_code) 合并去重）。"""
    dst_p = DST / "ths_concept_daily.csv"
    s = pd.read_csv(src / "ths_concept_daily.csv", engine="pyarrow")
    if dst_p.exists():
        old = pd.read_csv(dst_p, engine="pyarrow")
        n_old = len(old)
        df = pd.concat([old, s], ignore_index=True)
    else:
        old = pd.DataFrame()
        n_old = 0
        df = s
    df = df.drop_duplicates(["time", "concept_code"], keep="last")
    df = df.sort_values(["time", "concept_code"], kind="stable").reset_index(drop=True)
    df.to_csv(dst_p, index=False, encoding="utf-8-sig")
    log(f"概念指数日行情: {df['time'].min()} ~ {df['time'].max()} · "
        f"{df['concept_code'].nunique()} 概念 · {len(df)} 行（新增 {len(df) - n_old}）→ ths_concept_daily.csv")
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(DEFAULT_SRC), help="iFinD 导出目录（默认 ~/Downloads/同花顺概念）")
    ap.add_argument("--force", action="store_true", help="忽略 mtime 强制重跑")
    args = ap.parse_args()

    src = Path(args.src).expanduser()
    if not src.exists():
        log(f"导出目录不存在: {src}，跳过（不影响主流程）")
        return
    need_files = {"ths_concept_list.csv", "ths_concept_daily.csv"}
    if not any((src / f).exists() for f in need_files):
        log(f"{src} 下无同花顺概念导出文件，跳过")
        return

    DST.mkdir(parents=True, exist_ok=True)
    meta = load_meta()
    cur = src_mtime(src)
    if not args.force and cur == meta and (DST / "concept_list.csv").exists():
        log("同花顺概念导出无更新，秒级跳过")
        return
    members_changed = any(k.startswith("ths_concept_member_") and cur.get(k) != meta.get(k)
                          for k in cur) or not (DST / "concept_members_latest.csv").exists()

    log(f"===== 同花顺概念导入（src={src}）=====")
    ingest_list(src)
    ingest_members(src, members_changed)
    ingest_daily(src, members_changed)
    save_meta(cur)
    log("同花顺概念导入完成")


if __name__ == "__main__":
    sys.exit(main())
