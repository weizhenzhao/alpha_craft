#!/usr/bin/env python3
"""从 cls_keyword_sentiment_judged.csv 生成双栏前端 data.json。

左栏与右栏使用**同一批新闻**（仅 keyword_sentiment 为 positive / negative），条数一致。
- model_items：同上批新闻与股票行，每只股票展示大模型 impact（含 neutral）。
- keyword_items：同上，每只股票展示关键词 keyword_sentiment。

可选 --kimi-jsonl：把 cls_telegraph_kimi_live 产生的 JSONL（parse_ok、无 API 错误）合并进列表顶部；
运行 live_server.py 时 Kimi 每条成功也会默认合并写入同一路径的 data.json（见 --data-json / --no-sync-data-json）。
前端页面本身只读 data.json，不会直接读 .jsonl。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parent


def _lookup_news_keys(nid: object) -> list:
    keys: list = []
    if isinstance(nid, int):
        keys.extend([nid, str(nid)])
    elif isinstance(nid, str) and nid.strip().isdigit():
        i = int(nid.strip())
        keys.extend([i, nid.strip()])
    else:
        keys.append(nid)
    out: list = []
    for k in keys:
        if k not in out:
            out.append(k)
    return out


def load_cls_publish_time_map(cls_dir: Path) -> dict[int, str]:
    """财联社 cls_csv：id -> publish_time（含秒）。"""
    out: dict[int, str] = {}
    if not cls_dir.is_dir():
        return out
    for path in sorted(cls_dir.glob("cls_telegraph_*.csv")):
        try:
            sub = pd.read_csv(path, usecols=["id", "publish_time"], low_memory=False)
        except (ValueError, KeyError, pd.errors.EmptyDataError):
            continue
        for _, r in sub.iterrows():
            try:
                iid = int(r["id"])
            except (TypeError, ValueError):
                continue
            pt = str(r.get("publish_time") or "").strip()
            if pt:
                out[iid] = pt
    return out


def enrich_published_at(
    items: list[dict],
    df: pd.DataFrame,
    pt_map: dict[int, str],
) -> None:
    """写入 published_at：优先 CSV / cls_csv 解析结果；若无则保留条目已有 published_at（如 Kimi jsonl 的 publish_time），最后才用 publish_date。"""
    has_pt_col = "publish_time" in df.columns
    first_by_news = (
        df.sort_values("publish_date", ascending=False)
        .drop_duplicates("news_id", keep="first")
        .set_index("news_id")
    )

    def resolve(nid: object) -> str:
        row = None
        for k in _lookup_news_keys(nid):
            if k in first_by_news.index:
                row = first_by_news.loc[k]
                break
        pt = ""
        if row is not None and has_pt_col:
            v = row["publish_time"] if "publish_time" in row.index else None
            if v is not None and pd.notna(v):
                pt = str(v).strip()
        if not pt:
            for k in _lookup_news_keys(nid):
                if isinstance(k, int) and k in pt_map:
                    pt = pt_map[k]
                    break
                if isinstance(k, str) and k.isdigit() and int(k) in pt_map:
                    pt = pt_map[int(k)]
                    break
        if pt:
            ts = pd.to_datetime(pt, errors="coerce")
            if pd.notna(ts):
                return ts.strftime("%Y-%m-%d %H:%M:%S")
            return pt
        if row is not None:
            d = row["publish_date"] if "publish_date" in row.index else None
            if d is not None and pd.notna(d):
                ts = pd.to_datetime(d, errors="coerce")
                if pd.notna(ts):
                    return ts.strftime("%Y-%m-%d %H:%M:%S")
                return str(d).strip()
        return ""

    for it in items:
        pt = resolve(it["news_id"])
        it["published_at"] = (
            pt
            if pt
            else str(
                it.get("published_at") or it.get("publish_date") or ""
            ).strip()
        )


def _norm_impact(v: object) -> str:
    s = str(v).strip().lower()
    return s if s in ("positive", "negative", "neutral") else "neutral"


def _project_root() -> Path:
    """含 srcdt 等的仓库根目录（viewer 的上两级）；用于 attach_next_day_returns 拉行情模块。"""
    return _ROOT.parent.parent


def load_kimi_jsonl_as_model_items(path: Path, reason_max: int) -> list[dict]:
    """将 cls_telegraph_kimi_live 写入的 jsonl 转为 model_items 形态（同一 id 多次出现保留最后一次）。"""
    if not path.is_file():
        print(f"kimi jsonl not found, skip merge: {path}")
        return []
    last_by_id: dict[int, dict] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("stats", {}).get("error"):
                continue
            if not rec.get("parse_ok"):
                continue
            try:
                nid = int(rec["id"])
            except (KeyError, TypeError, ValueError):
                continue
            last_by_id[nid] = rec

    items: list[dict] = []
    for nid, rec in last_by_id.items():
        stocks_out: list[dict] = []
        for s in rec.get("stocks") or []:
            stocks_out.append(
                {
                    "code": str(s.get("code") or "").strip(),
                    "name": str(s.get("name") or "").strip(),
                    "reason": str(s.get("reason") or "").strip(),
                    "impact": _norm_impact(s.get("impact")),
                    "next_day_pct": None,
                    "next_trade_date": None,
                }
            )
        pub = str(rec.get("publish_time") or rec.get("publish_date") or "").strip()
        items.append(
            {
                "news_id": nid,
                "title": str(rec.get("title") or "").strip(),
                "publish_date": str(rec.get("publish_date") or "").strip(),
                "published_at": pub,
                "summary": str(rec.get("summary") or "").strip()[:800],
                "keyword_positive_hits": "",
                "keyword_negative_hits": "",
                "stocks": stocks_out,
                "source": "kimi_jsonl",
            }
        )

    def _ts(it: dict) -> float:
        t = pd.to_datetime(it.get("published_at") or it.get("publish_date"), errors="coerce")
        return float(t.timestamp()) if pd.notna(t) else 0.0

    items.sort(key=_ts, reverse=True)
    if reason_max > 0:
        for it in items:
            for s in it["stocks"]:
                r = (s.get("reason") or "").strip()
                if len(r) > reason_max:
                    s["reason"] = r[:reason_max] + "…"
    return items


def _kimi_model_to_keyword_item(m: dict) -> dict:
    kw_stocks = []
    for s in m["stocks"]:
        kw_stocks.append(
            {
                "code": s["code"],
                "name": s["name"],
                "reason": s["reason"],
                "keyword_sentiment": "neutral",
                "next_day_pct": s.get("next_day_pct"),
                "next_trade_date": s.get("next_trade_date"),
            }
        )
    head = {k: v for k, v in m.items() if k != "stocks"}
    return {**head, "stocks": kw_stocks}


def merge_kimi_jsonl_into_lists(
    model_items: list[dict],
    keyword_items: list[dict],
    news_contents: dict[str, str],
    kimi_model: list[dict],
) -> None:
    """Kimi 条目置顶，并从 CSV 侧列表中去掉重复 news_id。"""
    if not kimi_model:
        return

    def _nid_key(x: dict) -> int | str:
        n = x["news_id"]
        return int(n) if str(n).isdigit() else n

    kimi_ids = {_nid_key(x) for x in kimi_model}
    model_items[:] = kimi_model + [x for x in model_items if _nid_key(x) not in kimi_ids]
    keyword_items[:] = [_kimi_model_to_keyword_item(x) for x in kimi_model] + [
        x for x in keyword_items if _nid_key(x) not in kimi_ids
    ]
    for x in kimi_model:
        news_contents[str(x["news_id"])] = ""


def attach_next_day_returns(df: pd.DataFrame, market_path: Path) -> pd.DataFrame:
    """按 cls_news/sentiment/impact_next_day_return 逻辑，为每行 news×股票 匹配下一交易日的涨跌幅(%)。"""
    out = df.copy()
    if not market_path.is_file():
        print(f"skip next_day returns: market file not found -> {market_path}")
        out["next_day_pct"] = pd.NA
        out["next_trade_date"] = pd.NaT
        return out
    proj = _project_root()
    if str(proj) not in sys.path:
        sys.path.insert(0, str(proj))
    try:
        from cls_news.sentiment.impact_next_day_return import (  # noqa: PLC0415
            load_market_subset,
            map_next_trading_metrics,
        )
    except ImportError as e:
        print(f"skip next_day returns: import failed ({e})")
        out["next_day_pct"] = pd.NA
        out["next_trade_date"] = pd.NaT
        return out

    pred = (
        out[["news_id", "code", "publish_date"]]
        .drop_duplicates(subset=["news_id", "code"], keep="first")
        .copy()
    )
    pred["publish_date"] = pd.to_datetime(pred["publish_date"], errors="coerce").dt.normalize()
    pred = pred.dropna(subset=["publish_date", "code"])
    pred = pred.reset_index(drop=True)
    if pred.empty:
        out["next_day_pct"] = pd.NA
        out["next_trade_date"] = pd.NaT
        return out

    codes = set(pred["code"].astype(str).str.strip().unique())
    min_mkt = pred["publish_date"].min() - pd.Timedelta(days=1)
    mkt = load_market_subset(str(market_path), min_mkt, codes)
    pct, nd = map_next_trading_metrics(pred, mkt)
    pred["next_day_pct"] = pct
    pred["next_trade_date"] = nd
    mrg = pred[["news_id", "code", "next_day_pct", "next_trade_date"]]
    return out.merge(mrg, on=["news_id", "code"], how="left")


def _build_grouped(
    df: pd.DataFrame,
    filter_col: str,
    allowed: tuple[str, ...],
    stock_extra_from_row,
) -> list[dict]:
    """按 news_id 聚合；仅保留 filter_col 在 allowed 内的行。"""
    d = df[df[filter_col].isin(allowed)].copy()
    if d.empty:
        return []
    d = d.sort_values("publish_date", ascending=False)
    order: list[object] = []
    seen: set[object] = set()
    for nid in d["news_id"]:
        if nid not in seen:
            seen.add(nid)
            order.append(nid)
    grouped = d.groupby("news_id", sort=False)
    items: list[dict] = []

    def _hit_cell(v: object) -> str:
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return ""
        s = str(v).strip()
        return "" if s.lower() == "nan" else s

    for nid in order:
        g = grouped.get_group(nid)
        row0 = g.iloc[0]
        stocks = []
        for _, r in g.iterrows():
            reason = str(r.get("reason") or "").strip()
            stocks.append(
                {
                    "code": str(r.get("code") or "").strip(),
                    "name": str(r.get("name") or "").strip(),
                    "reason": reason,
                    **stock_extra_from_row(r),
                }
            )
        items.append(
            {
                "news_id": int(nid) if pd.notna(nid) and str(nid).isdigit() else str(nid),
                "title": str(row0.get("title") or "").strip(),
                "publish_date": str(row0.get("publish_date") or "").strip(),
                "summary": str(row0.get("summary") or "").strip()[:800],
                "content": str(row0.get("content") or "").strip(),
                "keyword_positive_hits": _hit_cell(
                    row0["keyword_positive_hits"] if "keyword_positive_hits" in g.columns else None
                ),
                "keyword_negative_hits": _hit_cell(
                    row0["keyword_negative_hits"] if "keyword_negative_hits" in g.columns else None
                ),
                "stocks": stocks,
            }
        )
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--csv",
        type=Path,
        default=_ROOT / "cls_news" / "data" / "cls_keyword_sentiment_judged.csv",
    )
    ap.add_argument("--out", type=Path, default=_ROOT / "data.json")
    ap.add_argument("--reason-max", type=int, default=600, help="单条理由最大字符")
    ap.add_argument("--content-preview", type=int, default=0, help="正文预览长度，0 表示不写")
    ap.add_argument(
        "--cls-csv-dir",
        type=Path,
        default=_ROOT / "cls_news" / "data" / "raw",
        help="财联社原始 CSV 目录，用于按 id 回填 publish_time（ judged 无该列时）",
    )
    ap.add_argument(
        "--market",
        type=Path,
        default=_ROOT / "data" / "iFinD_stock_tol.csv",
        help="iFinD 日行情 CSV（默认本目录下 data/iFinD_stock_tol.csv；需含 代码、时间、涨跌幅(%)）；不存在时可改用仓库根路径或加 --no-next-day",
    )
    ap.add_argument(
        "--no-next-day",
        action="store_true",
        help="不计算次日涨跌幅（加快生成、减小 JSON）",
    )
    ap.add_argument(
        "--kimi-jsonl",
        nargs="?",
        const=_ROOT / "cls_telegraph_kimi_results.jsonl",
        default=None,
        type=Path,
        help="合并 Kimi 结果 jsonl 到列表顶（仅 parse_ok 且无 API error）；只写 --kimi-jsonl 时用本目录默认 cls_telegraph_kimi_results.jsonl",
    )
    args = ap.parse_args()

    header = pd.read_csv(args.csv, nrows=0).columns.tolist()
    usecols = [
        "news_id",
        "title",
        "publish_date",
        "content",
        "name",
        "code",
        "reason",
        "summary",
        "keyword_sentiment",
        "impact",
    ]
    if "publish_time" in header:
        usecols.append("publish_time")
    if "keyword_positive_hits" in header:
        usecols.append("keyword_positive_hits")
    if "keyword_negative_hits" in header:
        usecols.append("keyword_negative_hits")
    df = pd.read_csv(args.csv, usecols=usecols, low_memory=False)
    df["impact"] = df["impact"].map(_norm_impact)
    df["keyword_sentiment"] = df["keyword_sentiment"].astype(str).str.strip().str.lower()

    if args.no_next_day:
        df["next_day_pct"] = pd.NA
        df["next_trade_date"] = pd.NaT
    else:
        df = attach_next_day_returns(df, Path(args.market))

    rmax = max(0, int(args.reason_max))
    cprev = max(0, int(args.content_preview))

    def trim_reason(stocks: list[dict]) -> None:
        if not rmax:
            return
        for s in stocks:
            reason = (s.get("reason") or "").strip()
            if len(reason) > rmax:
                s["reason"] = reason[:rmax] + "…"

    def both_extra(r: pd.Series) -> dict:
        d: dict = {
            "impact": _norm_impact(r.get("impact")),
            "keyword_sentiment": str(r.get("keyword_sentiment") or "").strip().lower(),
        }
        v = r.get("next_day_pct")
        if v is not None and pd.notna(v):
            d["next_day_pct"] = round(float(v), 4)
        else:
            d["next_day_pct"] = None
        nt = r.get("next_trade_date")
        if nt is not None and pd.notna(nt):
            d["next_trade_date"] = str(pd.to_datetime(nt).date())
        else:
            d["next_trade_date"] = None
        return d

    # 与右栏同一集合：只保留关键词正向/负向的行，再按 news_id 聚合
    unified = _build_grouped(
        df, "keyword_sentiment", ("positive", "negative"), both_extra
    )

    news_contents: dict[str, str] = {}
    for u in unified:
        news_contents[str(u["news_id"])] = str(u.get("content") or "")
        u.pop("content", None)

    model_items: list[dict] = []
    keyword_items: list[dict] = []
    for u in unified:
        head = {k: v for k, v in u.items() if k != "stocks"}
        model_items.append(
            {
                **head,
                "stocks": [
                    {
                        "code": s["code"],
                        "name": s["name"],
                        "reason": s["reason"],
                        "impact": s["impact"],
                        "next_day_pct": s.get("next_day_pct"),
                        "next_trade_date": s.get("next_trade_date"),
                    }
                    for s in u["stocks"]
                ],
            }
        )
        keyword_items.append(
            {
                **head,
                "stocks": [
                    {
                        "code": s["code"],
                        "name": s["name"],
                        "reason": s["reason"],
                        "keyword_sentiment": s["keyword_sentiment"],
                        "next_day_pct": s.get("next_day_pct"),
                        "next_trade_date": s.get("next_trade_date"),
                    }
                    for s in u["stocks"]
                ],
            }
        )

    if args.kimi_jsonl is not None:
        kpath = args.kimi_jsonl.resolve()
        km = load_kimi_jsonl_as_model_items(kpath, rmax)
        if km:
            merge_kimi_jsonl_into_lists(model_items, keyword_items, news_contents, km)
            print(f"--- kimi jsonl merged: {len(km)} news <- {kpath} ---")

    for it in model_items + keyword_items:
        trim_reason(it["stocks"])

    if cprev:
        first_content = df.drop_duplicates("news_id", keep="first").set_index("news_id")["content"]

        def attach_preview(items: list[dict]) -> None:
            for it in items:
                nid = it["news_id"]
                raw = first_content.get(nid, "")
                c = str(raw or "").strip().replace("\n", " ")
                it["content_preview"] = c[:cprev] + ("…" if len(c) > cprev else "")

        attach_preview(model_items)
        attach_preview(keyword_items)

    pt_map = load_cls_publish_time_map(Path(args.cls_csv_dir))
    enrich_published_at(model_items, df, pt_map)
    enrich_published_at(keyword_items, df, pt_map)

    if not model_items and not keyword_items:
        raise SystemExit(
            "无可用数据：请检查 CSV（须含关键词正向/负向）或加上 --kimi-jsonl 合并 Kimi 结果"
        )

    nxt = df["next_day_pct"]
    nxt_ok = int(nxt.notna().sum()) if "next_day_pct" in df.columns else 0
    out = {
        "meta": {
            "source": str(args.csv.resolve()),
            "model_news_count": len(model_items),
            "keyword_news_count": len(keyword_items),
            "same_news_set": True,
            "next_day_rows_matched": nxt_ok,
            "next_day_rows_total": int(len(df)),
        },
        "model_items": model_items,
        "keyword_items": keyword_items,
        "news_contents": news_contents,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, separators=(",", ":"))
    print(
        f"Wrote {len(model_items)} news × 2 columns (same ids) -> {args.out.resolve()}"
    )


if __name__ == "__main__":
    main()
