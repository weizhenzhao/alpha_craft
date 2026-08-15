#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
本目录静态页面 + SSE；后台线程跑财联社实时电报 + Kimi，单条分析完成后推送到浏览器。

在本目录（keyword_sentiment_viewer）执行：

  python3 live_server.py --port 8765 --interval 5 --level C --max-items 3 \\
    --model moonshot-v1-8k

在仓库根目录（alpha_craft）执行：

  export MOONSHOT_API_KEY='sk-...'
  python3 web/keyword_sentiment_viewer/live_server.py --port 8765 --interval 5 \\
    --level C --max-items 3 --model moonshot-v1-8k

浏览器打开（前端默认连接推送；若需关闭可加 ?live=0）：

  http://127.0.0.1:8765/

API Key（优先级从高到低）：命令行 --api-key → 已有环境变量 → 本目录 .env 内的
MOONSHOT_API_KEY / KIMI_API_KEY。勿将 .env 提交到仓库（见 .env.example）。
Docker 镜像可在构建时通过 --build-arg MOONSHOT_API_KEY / KIMI_API_KEY 写入 ENV。

每条 Kimi 分析成功并 SSE 推送后，默认会将该条合并写入本目录的 data.json（与 build_data.py
--out 同源），刷新页面即可看到历史 live 条目；禁用请加 --no-sync-data-json。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import queue
import sys
import threading
import time
import urllib.parse
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

VIEWER_DIR = Path(__file__).resolve().parent
REPO_ROOT = VIEWER_DIR


def _load_env_file(path: Path) -> None:
    """简易 .env 解析；不覆盖已有环境变量（与 python-dotenv override=False 一致）。"""
    if not path.is_file():
        return
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        return
    if raw.startswith("\ufeff"):
        raw = raw[1:]
    for line in raw.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("export "):
            s = s[7:].lstrip()
        if "=" not in s:
            continue
        key, _, val = s.partition("=")
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "'\"":
            val = val[1:-1]
        if key and key not in os.environ:
            os.environ[key] = val


def _pick_api_key(cli_key: Optional[str]) -> Optional[str]:
    if cli_key is not None:
        v = str(cli_key).strip()
        if v:
            return v
    for envk in ("MOONSHOT_API_KEY", "KIMI_API_KEY"):
        raw = os.environ.get(envk)
        if not raw:
            continue
        v = str(raw).strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
            v = v[1:-1].strip()
        if v:
            return v
    return None


try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None  # type: ignore[assignment, misc]

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cls_telegraph_crawler import CaiLianSheTelegraphCrawler
from cls_telegraph_kimi_live import load_state, process_items

try:
    from openai import AsyncOpenAI
except ImportError:
    AsyncOpenAI = None  # type: ignore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("live_server")

if load_dotenv is not None:
    load_dotenv(VIEWER_DIR / ".env", override=False)
else:
    _load_env_file(VIEWER_DIR / ".env")

sse_lock = threading.Lock()
sse_queues: List[queue.Queue] = []
data_json_lock = threading.Lock()


def broadcast_event(obj: Dict[str, Any]) -> None:
    line = json.dumps(obj, ensure_ascii=False)
    with sse_lock:
        for q in list(sse_queues):
            try:
                q.put_nowait(line)
            except queue.Full:
                pass


def build_viewer_model_item(
    news: Dict[str, Any],
    parsed: Optional[Dict[str, Any]],
    rec: Dict[str, Any],
) -> Dict[str, Any]:
    stocks_out: List[Dict[str, Any]] = []
    for s in (parsed or {}).get("stocks") or []:
        im = str(s.get("impact") or "neutral").lower()
        if im not in ("positive", "negative", "neutral"):
            im = "neutral"
        stocks_out.append(
            {
                "code": s.get("code") or "",
                "name": s.get("name") or "",
                "impact": im,
                "reason": s.get("reason") or "",
                "next_day_pct": None,
                "next_trade_date": "",
            }
        )
    nid = int(news["id"])
    body = (news.get("content") or news.get("brief") or "") or ""
    summary = (parsed or {}).get("summary") or rec.get("summary") or ""
    pub = (news.get("publish_time") or news.get("publish_date") or "") or ""
    return {
        "news_id": nid,
        "title": news.get("title") or "",
        "publish_date": news.get("publish_date") or "",
        "published_at": pub,
        "summary": summary,
        "content_preview": body[:600],
        "content": body,
        "stocks": stocks_out,
        "source": "kimi_live",
    }


def _snapshot_nid_key(entry: Dict[str, Any]) -> Any:
    n = entry["news_id"]
    return int(n) if str(n).isdigit() else n


def _viewer_item_to_persist_row(item: Dict[str, Any]) -> Tuple[Dict[str, Any], str]:
    """拆成存入 model_items 的行（不带 content）与正文（写入 news_contents）。"""
    body = str(item.get("content") or "")
    stocks_in = item.get("stocks") or []
    stocks_out: List[Dict[str, Any]] = []
    for s in stocks_in:
        stocks_out.append(
            {
                "code": s.get("code") or "",
                "name": s.get("name") or "",
                "reason": s.get("reason") or "",
                "impact": s.get("impact") or "neutral",
                "next_day_pct": s.get("next_day_pct"),
                "next_trade_date": s.get("next_trade_date"),
            }
        )
    row: Dict[str, Any] = {
        "news_id": int(item["news_id"]),
        "title": item.get("title") or "",
        "publish_date": item.get("publish_date") or "",
        "published_at": item.get("published_at") or "",
        "summary": item.get("summary") or "",
        "content_preview": item.get("content_preview") or body[:600],
        "keyword_positive_hits": "",
        "keyword_negative_hits": "",
        "stocks": stocks_out,
        "source": item.get("source") or "kimi_live",
    }
    return row, body


def _keyword_item_from_model_row(m: Dict[str, Any]) -> Dict[str, Any]:
    """与 build_data._kimi_model_to_keyword_item 一致（避免在此处 import pandas 链路）。"""
    kw_stocks: List[Dict[str, Any]] = []
    for s in m.get("stocks") or []:
        kw_stocks.append(
            {
                "code": s["code"],
                "name": s["name"],
                "reason": s.get("reason") or "",
                "keyword_sentiment": "neutral",
                "next_day_pct": s.get("next_day_pct"),
                "next_trade_date": s.get("next_trade_date"),
            }
        )
    head = {k: v for k, v in m.items() if k != "stocks"}
    return {**head, "stocks": kw_stocks}


def _merge_live_row_into_snapshot(
    data: Dict[str, Any], row: Dict[str, Any], body: str
) -> None:
    """本条置顶插入；同 news_id 覆盖旧条目。正文写入 news_contents。"""
    model_items: List[Dict[str, Any]] = data.setdefault("model_items", [])
    keyword_items: List[Dict[str, Any]] = data.setdefault("keyword_items", [])
    news_contents: Dict[str, str] = data.setdefault("news_contents", {})
    meta = data.setdefault("meta", {})

    if not isinstance(model_items, list):
        model_items = []
        data["model_items"] = model_items
    if not isinstance(keyword_items, list):
        keyword_items = []
        data["keyword_items"] = keyword_items
    if not isinstance(news_contents, dict):
        news_contents = {}
        data["news_contents"] = news_contents

    nk = _snapshot_nid_key(row)
    dedup_ns = {nk}
    model_items[:] = [row] + [x for x in model_items if _snapshot_nid_key(x) not in dedup_ns]
    kw_row = _keyword_item_from_model_row(row)
    keyword_items[:] = [kw_row] + [
        x for x in keyword_items if _snapshot_nid_key(x) not in dedup_ns
    ]
    news_contents[str(row["news_id"])] = body

    meta["model_news_count"] = len(model_items)
    meta["keyword_news_count"] = len(keyword_items)
    meta.setdefault("same_news_set", True)


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fp:
        json.dump(obj, fp, ensure_ascii=False, separators=(",", ":"))
    tmp.replace(path)


def sync_viewer_item_to_data_json(path: Path, item: Dict[str, Any]) -> None:
    """读入 data.json、合并本条、紧凑 JSON 写回（与 build_data 写出格式一致）。"""
    with data_json_lock:
        data: Dict[str, Any]
        if path.is_file():
            try:
                raw_txt = path.read_text(encoding="utf-8").strip()
                data = json.loads(raw_txt) if raw_txt else {}
            except (json.JSONDecodeError, OSError) as exc:
                logger.warning("读取 data.json 失败，将从空快照重建: %s", exc)
                data = {}
        else:
            data = {}
        if not isinstance(data, dict):
            data = {}
        row, body = _viewer_item_to_persist_row(item)
        _merge_live_row_into_snapshot(data, row, body)
        meta = data.setdefault("meta", {})
        meta.setdefault(
            "source",
            meta.get("source") or "(live kimi + data.json)",
        )
        _atomic_write_json(path, data)
    logger.debug("已同步 news_id=%s -> %s", item.get("news_id"), path)


class ViewerHandler(SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(VIEWER_DIR), **kwargs)

    def log_message(self, fmt: str, *args: Any) -> None:
        msg = fmt % args if args else fmt
        logger.info("%s - %s", self.address_string(), msg)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/live/events":
            self._handle_sse()
            return
        # 浏览器默认请求 /favicon.ico；目录里只有 favicon.svg，在此转回避免 404。
        if parsed.path in ("/favicon.ico", "/favicon.ico/"):
            self._send_favicon_svg()
            return
        super().do_GET()

    def _send_favicon_svg(self) -> None:
        svg_path = VIEWER_DIR / "favicon.svg"
        if not svg_path.is_file():
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        data = svg_path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "image/svg+xml; charset=utf-8")
        self.send_header("Cache-Control", "public, max-age=86400")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _handle_sse(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        q: queue.Queue[str] = queue.Queue(maxsize=64)
        with sse_lock:
            sse_queues.append(q)
        try:
            try:
                q.put_nowait(json.dumps({"type": "live_ready"}, ensure_ascii=False))
            except queue.Full:
                pass
            while True:
                try:
                    line = q.get(timeout=20.0)
                except queue.Empty:
                    try:
                        self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        break
                    continue
                try:
                    self.wfile.write(f"data: {line}\n\n".encode("utf-8"))
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    break
        finally:
            with sse_lock:
                if q in sse_queues:
                    sse_queues.remove(q)


def monitor_loop(args: argparse.Namespace) -> None:
    os.chdir(REPO_ROOT)

    api_key = _pick_api_key(args.api_key)
    if not args.dry_run and not api_key:
        logger.error(
            "未配置 API Key，后台监控未启动。可在本目录 .env 中设置 MOONSHOT_API_KEY，"
            "或导出环境变量 / 使用 --api-key（参见 .env.example）。"
        )
        broadcast_event({"type": "error", "message": "未配置 API Key，监控未启动"})
        return
    if AsyncOpenAI is None and not args.dry_run:
        logger.error("请安装 openai: pip install openai")
        broadcast_event({"type": "error", "message": "缺少 openai 包"})
        return

    aclient = None if args.dry_run else AsyncOpenAI(api_key=api_key, base_url=args.base_url)
    state_path = None if args.no_state else (REPO_ROOT / args.state_file)
    jsonl_path = (REPO_ROOT / args.output_jsonl) if args.output_jsonl else None
    seen = load_state(state_path) if state_path else set()
    dj_raw = getattr(args, "data_json", "data.json") or ""
    dj = str(dj_raw).strip()
    data_snapshot_path: Optional[Path] = (
        (VIEWER_DIR / dj).resolve()
        if dj and not getattr(args, "no_sync_data_json", False)
        else None
    )
    crawler = CaiLianSheTelegraphCrawler(
        output_dir=str(REPO_ROOT / args.cls_dir),
        delay=args.delay,
    )
    if data_snapshot_path is not None:
        logger.info("Kimi 成功后将写入 data.json: %s", data_snapshot_path)

    def on_done(
        news: Dict[str, Any],
        parsed: Optional[Dict[str, Any]],
        rec: Dict[str, Any],
    ) -> None:
        if rec.get("stats", {}).get("error"):
            return
        item = build_viewer_model_item(news, parsed, rec)
        broadcast_event({"type": "kimi_item", "item": item})
        if data_snapshot_path is not None and not args.dry_run:
            try:
                sync_viewer_item_to_data_json(data_snapshot_path, item)
            except Exception as e:
                logger.warning(
                    "写回 data.json 失败 news_id=%s: %s",
                    item.get("news_id"),
                    e,
                )

    rnd = 0
    while True:
        rnd += 1
        if args.max_rounds is not None and rnd > args.max_rounds:
            logger.info("已达 max-rounds=%s，监控结束", args.max_rounds)
            break
        logger.info("—— live monitor 第 %s 轮 ——", rnd)
        try:
            page = crawler.fetch_realtime_batch(
                keyword=args.keyword,
                category=args.category,
                max_pages=args.realtime_pages,
                min_level=args.level,
            )
            take = page[: args.max_items]
            fresh = sum(1 for n in take if int(n["id"]) not in seen)
            n_analyzed = asyncio.run(
                process_items(
                    take,
                    aclient,
                    args.model,
                    args.temperature,
                    seen,
                    state_path,
                    jsonl_path,
                    args.dry_run,
                    max_tokens=args.max_tokens,
                    stream=args.stream,
                    max_concurrent=args.max_concurrent,
                    on_item_done=on_done,
                )
            )
            broadcast_event(
                {
                    "type": "monitor_tick",
                    "round": rnd,
                    "analyzed": n_analyzed,
                    "batch_candidates": len(take),
                    "fresh_candidates": fresh,
                }
            )
        except Exception as e:
            logger.exception("monitor 轮次异常: %s", e)
            broadcast_event({"type": "error", "message": str(e)})
        time.sleep(max(1, int(args.interval)))


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="keyword_sentiment_viewer 静态站 + Kimi 实时推送")
    p.add_argument("--host", default="127.0.0.1", help="监听地址")
    p.add_argument("--port", type=int, default=8765, help="监听端口")
    p.add_argument("--interval", type=int, default=60, help="monitor 每轮间隔秒")
    p.add_argument("--max-rounds", type=int, default=None, help="最大轮数，默认无限")
    p.add_argument("--max-items", type=int, default=10, help="每轮最多分析条数")
    p.add_argument("--keyword", default="", help="搜索关键词")
    p.add_argument("--category", default="", help="分类")
    p.add_argument("--level", default="C", choices=["A", "B", "C"], help="最低等级")
    p.add_argument(
        "--cls-dir",
        default="cls_csv",
        help="爬虫目录名（相对项目根目录）",
    )
    p.add_argument("--delay", type=float, default=1.0, help="爬虫请求间隔")
    p.add_argument("--realtime-pages", type=int, default=25, help="实时翻页数")
    p.add_argument("--api-key", default=None, help="Moonshot API Key")
    p.add_argument("--base-url", default="https://api.moonshot.cn/v1", help="OpenAI 兼容 Base URL")
    p.add_argument("--model", default="kimi-k2.6", help="模型名")
    p.add_argument("--temperature", type=float, default=1.0, help="温度")
    p.add_argument("--max-tokens", type=int, default=2048, help="max_tokens")
    p.add_argument("--stream", action="store_true", help="流式 Kimi 响应")
    p.add_argument("--max-concurrent", type=int, default=3, help="并发 Kimi 路数")
    p.add_argument(
        "--state-file",
        default="cls_telegraph_kimi_state.json",
        help="去重状态（相对项目根目录）",
    )
    p.add_argument("--no-state", action="store_true", help="不读写状态")
    p.add_argument(
        "--output-jsonl",
        default="cls_telegraph_kimi_results.jsonl",
        help="结果 jsonl；空字符串关闭",
    )
    p.add_argument(
        "--data-json",
        default="data.json",
        help="每条 Kimi 成功后合并写入的前端快照（相对本目录，与 build_data --out 可一致）",
    )
    p.add_argument(
        "--no-sync-data-json",
        action="store_true",
        dest="no_sync_data_json",
        help="不在每条完成后写 data.json（仅 SSE + jsonl）",
    )
    p.add_argument("--dry-run", action="store_true", help="只爬虫不调用 Kimi")
    p.add_argument("--no-monitor", action="store_true", help="仅 HTTP + SSE，不启动后台监控")
    p.add_argument("-v", "--verbose", action="store_true", help="DEBUG 日志")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    logging.getLogger().setLevel(logging.DEBUG if args.verbose else logging.INFO)

    if args.output_jsonl in ("", None):
        args.output_jsonl = None  # type: ignore[assignment]

    if not args.no_monitor:
        t = threading.Thread(target=monitor_loop, args=(args,), daemon=True)
        t.start()

    server = ThreadingHTTPServer((args.host, args.port), ViewerHandler)
    logger.info(
        "打开 http://%s:%s/ （静态目录 %s；实时推送默认开启；Kimi %s写入 data.json）",
        args.host,
        args.port,
        VIEWER_DIR,
        "不" if (args.no_sync_data_json or not str(args.data_json or "").strip()) else "会",
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("退出")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
