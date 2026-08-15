#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
实时拉取财联社电报最新内容，并用 Kimi（Moonshot OpenAI 兼容接口）按 analyze.py 的 prompt 做 A 股关联分析。

依赖：
  - cls_telegraph_crawler.CaiLianSheTelegraphCrawler：拉列表（与 https://www.cls.cn/telegraph 页相同：POST www.cls.cn/api/csw）
  - openai：调用 Kimi
  - prompt / JSON 形态：与 analyze.py 一致（summary + stocks）

环境变量（推荐）：
  MOONSHOT_API_KEY 或 KIMI_API_KEY

示例：
  export MOONSHOT_API_KEY=sk-...
  python3 cls_telegraph_kimi_live.py --mode once --max-items 5 --realtime-pages 20
  python3 cls_telegraph_kimi_live.py --mode monitor --interval 90 --level B
  python3 cls_telegraph_kimi_live.py --mode once --stream

  python3 cls_telegraph_kimi_live.py --mode once --max-items 3 --max-concurrent 3

与前端 viewer 实时推送（同一终端跑 HTTP + 后台监控；浏览器默认即连 SSE，关闭可加 ?live=0）：
  cd web/keyword_sentiment_viewer && python3 live_server.py --port 8765 --interval 5 --level C --max-items 3
  （浏览器：http://127.0.0.1:8765/ ，API Key 用环境变量或 --api-key）

耗时说明：
  kimi-k2.6 等云端大模型单条数十秒很常见：API 排队 / 首包（TTFT）+ 按 token 生成
  （例：~800 completion tokens 时，总时间多在十几秒～几十秒，视地域与峰谷而定）。
  脚本里没有为 Kimi 多出来的 sleep；可加 --stream 打印 ttft；要更快可换 Moonshot 上标称更快的模型。
  同一轮多条新闻可用 --max-concurrent（默认 3）并行请求，总耗时接近「最慢那条」（勿超过账号并发/QPS 限制）。
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from cls_telegraph_crawler import CaiLianSheTelegraphCrawler

try:
    from openai import AsyncOpenAI
except ImportError:
    AsyncOpenAI = None  # type: ignore

import asyncio

MAX_CONTENT_LENGTH = 1500

# 与 analyze.py 中 SYSTEM_PROMPT 一致（summary + stocks）
SYSTEM_PROMPT = """你是专业A股金融分析师。根据新闻判断与 A 股的关联，只输出一个 JSON 对象。

格式（严格遵守）
- 只输出 JSON：第一个字符是「{」，最后一个字符是「}」；不要 markdown、不要思考过程、不要任何英文说明或英文段落（含 Here's a thinking process 等常见英文开头）。
- 顶层只有两个键：summary、stocks（顺序随意）。

字段
- summary：一句话；与 A 股无关时写「与A股无明显关联」。
- stocks：数组。每条股票一个对象，必填：
  - code：股票代码，如 600519.SH、300750.SZ、873692.BJ
  - name：股票中文简称
  选填（尽量写）：sector（所属板块中文名）、impact（positive/negative/neutral）、confidence（0～1 小数）、reason（一句理由）
- 若新闻只谈板块、未点名公司：仍要在 stocks 里写 1～3 只该板块常见代表股（龙头或中军），并在 reason 里简要说明与新闻的关系。

代码后缀
- 沪市 .SH（600/601/603/605/688 等），深市 .SZ（000/001/002/300 等），北交所 .BJ（8 开头）

示例（有关联）
{"summary":"新能源车景气带动产业链","stocks":[{"code":"002594.SZ","name":"比亚迪","sector":"新能源汽车","impact":"positive","confidence":0.88,"reason":"整车龙头"},{"code":"300750.SZ","name":"宁德时代","sector":"新能源汽车","impact":"positive","confidence":0.85,"reason":"动力电池"}]}

示例（无关A股）
{"summary":"与A股无明显关联","stocks":[]}
"""


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def strip_qwen_thinking(text: str) -> str:
    if not text:
        return text
    _open = "<" + "think" + ">"
    _close = "<" + "/" + "think" + ">"
    t = re.sub(
        re.escape(_open) + r"[\s\S]*?" + re.escape(_close),
        "",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    t = re.sub(
        r"<think>[\s\S]*?</think>",
        "",
        t,
        flags=re.DOTALL | re.IGNORECASE,
    )
    t = re.sub(r"(?is)^Thinking Process:\s*[\s\S]*?(?=\{|\[|```)", "", t)
    t = re.sub(r"(?im)^\s*Here'?s a thinking process:\s*", "", t)
    t = re.sub(r"(?im)^\s*#*\s*Thinking\s+process:\s*", "", t)
    return t.strip()


def _iter_balanced_json_objects(s: str):
    n = len(s)
    for start in range(n):
        if s[start] != "{":
            continue
        depth = 0
        in_str = False
        escape = False
        quote = ""
        for i in range(start, n):
            ch = s[i]
            if escape:
                escape = False
                continue
            if ch == "\\" and in_str:
                escape = True
                continue
            if not in_str:
                if ch in ('"', "'"):
                    in_str = True
                    quote = ch
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        yield s[start : i + 1]
                        break
            else:
                if ch == quote:
                    in_str = False
                    quote = ""


def extract_json_from_response(response: str) -> Optional[Dict[str, Any]]:
    if not response:
        return None
    response = strip_qwen_thinking(response)
    code_block_pattern = r"```(?:json)?\s*\n?([\s\S]*?)```"
    for match in re.findall(code_block_pattern, response):
        try:
            data = json.loads(match.strip())
            if isinstance(data, dict) and ("stocks" in data or "sectors" in data):
                return data
        except Exception:
            continue
    cleaned = re.sub(r"```json\s*", "", response)
    cleaned = re.sub(r"```\s*", "", cleaned)
    for cand in reversed(list(_iter_balanced_json_objects(cleaned))):
        try:
            data = json.loads(cand)
            if isinstance(data, dict) and ("stocks" in data or "sectors" in data):
                return data
        except Exception:
            continue
    depth = 0
    start_idx = -1
    for i, char in enumerate(cleaned):
        if char == "{":
            if depth == 0:
                start_idx = i
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0 and start_idx != -1:
                try:
                    candidate = cleaned[start_idx : i + 1]
                    data = json.loads(candidate)
                    if "stocks" in data or "sectors" in data:
                        return data
                except Exception:
                    continue
    return None


def news_to_model_text(news: Dict[str, Any]) -> str:
    title = (news.get("title") or "").strip()
    body = (news.get("content") or news.get("brief") or "").strip()
    if title and body:
        blob = f"{title}\n{body}"
    elif body:
        blob = body
    else:
        blob = title
    if len(blob) > MAX_CONTENT_LENGTH:
        blob = blob[:MAX_CONTENT_LENGTH]
    return blob


def build_user_message(news: Dict[str, Any]) -> str:
    truncated = news_to_model_text(news)
    return f"分析新闻：{truncated}\n（只输出 JSON：summary + stocks。）"


def load_state(path: Path) -> set:
    if not path.is_file():
        return set()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        ids = data.get("seen_ids", [])
        return {int(x) for x in ids}
    except Exception as e:
        logger.warning("状态文件读取失败 %s: %s", path, e)
        return set()


def save_state(path: Path, seen: set) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps({"seen_ids": sorted(seen)}, ensure_ascii=False, indent=0) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def _temp_only_one_error(exc: BaseException) -> bool:
    s = str(exc).lower()
    return "temperature" in s and ("only 1" in s or "invalid" in s)


async def analyze_with_kimi(
    client: Any,
    model: str,
    news: Dict[str, Any],
    temperature: float,
    *,
    max_tokens: int = 2048,
    stream: bool = False,
) -> Tuple[Optional[Dict[str, Any]], str, Dict[str, Any]]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_message(news)},
    ]
    t0 = time.time()

    async def _create(temp: float, use_stream: bool) -> Any:
        kw: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temp,
            "max_tokens": max_tokens,
        }
        if use_stream:
            kw["stream"] = True
        return await client.chat.completions.create(**kw)

    try:
        temp_used = float(temperature)
        use_stream = stream
        try:
            resp = await _create(temp_used, use_stream)
        except Exception as first_exc:
            if temp_used != 1.0 and _temp_only_one_error(first_exc):
                logger.warning(
                    "当前模型仅支持 temperature=1（曾传入 %s），已自动改为 1 重试",
                    temp_used,
                )
                resp = await _create(1.0, use_stream)
            else:
                raise

        if use_stream:
            parts: List[str] = []
            ttft: Optional[float] = None
            prompt_tokens = 0
            completion_tokens = 0
            finish_reason = None
            async for chunk in resp:
                if not chunk.choices:
                    continue
                ch0 = chunk.choices[0]
                d = ch0.delta
                if d and d.content:
                    if ttft is None:
                        ttft = time.time() - t0
                    parts.append(d.content)
                if ch0.finish_reason:
                    finish_reason = ch0.finish_reason
                u = getattr(chunk, "usage", None)
                if u is not None:
                    prompt_tokens = getattr(u, "prompt_tokens", 0) or 0
                    completion_tokens = getattr(u, "completion_tokens", 0) or 0
            elapsed = time.time() - t0
            raw = "".join(parts).strip()
            parsed = extract_json_from_response(raw)
            stats: Dict[str, Any] = {
                "elapsed": elapsed,
                "ttft": ttft,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "finish_reason": finish_reason,
                "stream": True,
            }
            return parsed, raw, stats

        elapsed = time.time() - t0
        raw = (resp.choices[0].message.content or "").strip()
        parsed = extract_json_from_response(raw)
        usage = resp.usage
        stats = {
            "elapsed": elapsed,
            "ttft": None,
            "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
            "finish_reason": resp.choices[0].finish_reason,
            "stream": False,
        }
        return parsed, raw, stats
    except Exception as e:
        logger.error("Kimi 调用失败 id=%s: %s", news.get("id"), e)
        return None, "", {"error": str(e), "elapsed": time.time() - t0}


def append_jsonl(path: Optional[Path], obj: Dict[str, Any]) -> None:
    if not path:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def print_analysis_result(
    news: Dict[str, Any],
    parsed: Optional[Dict[str, Any]],
    raw: str,
    stats: Dict[str, Any],
) -> None:
    """将单条分析结果完整打印到 stdout（便于终端查看与复制）。"""
    nid = news.get("id", "")
    sep = "=" * 72
    print(sep, flush=True)
    print(f"新闻 id={nid} | {news.get('publish_time', '')}", flush=True)
    print(f"标题: {news.get('title', '')}", flush=True)
    err = stats.get("error")
    if err:
        print(f"【请求失败】 {err}", flush=True)
        print(sep, flush=True)
        return
    if parsed:
        print(f"【summary】 {parsed.get('summary', '')}", flush=True)
        stocks = parsed.get("stocks") or []
        if stocks:
            print("【stocks】", flush=True)
            print(json.dumps(stocks, ensure_ascii=False, indent=2), flush=True)
        else:
            print("【stocks】 []", flush=True)
    else:
        print("【解析失败】未能从模型输出中提取 JSON，原文如下：", flush=True)
        lim = 6000
        body = raw if len(raw) <= lim else raw[:lim] + f"\n... （已截断，共 {len(raw)} 字符）"
        print(body, flush=True)
    print(
        f"【用量】 prompt_tokens={stats.get('prompt_tokens', 0)} "
        f"completion_tokens={stats.get('completion_tokens', 0)} "
        f"elapsed={float(stats.get('elapsed', 0) or 0):.2f}s"
        + (
            f" | ttft(首字)={float(stats['ttft']):.2f}s"
            if stats.get("ttft") is not None
            else ""
        ),
        flush=True,
    )
    print(sep, flush=True)


async def process_items(
    items: List[Dict[str, Any]],
    client: Any,
    model: str,
    temperature: float,
    seen: set,
    state_path: Optional[Path],
    jsonl_path: Optional[Path],
    dry_run: bool,
    max_tokens: int = 2048,
    stream: bool = False,
    max_concurrent: int = 3,
    *,
    on_item_done: Optional[
        Callable[[Dict[str, Any], Optional[Dict[str, Any]], Dict[str, Any]], None]
    ] = None,
) -> int:
    pending = [n for n in items if int(n["id"]) not in seen]
    if not pending:
        return 0

    n_done = 0
    if dry_run:
        for news in pending:
            nid = int(news["id"])
            title = (news.get("title") or "")[:80]
            logger.info("[dry-run] id=%s | %s | %s", nid, news.get("publish_time"), title)
            seen.add(nid)
            if state_path:
                save_state(state_path, seen)
            print(f"[dry-run] 已跳过 Kimi id={nid} {title}", flush=True)
            if on_item_done:
                rec = {
                    "id": nid,
                    "title": news.get("title", ""),
                    "publish_date": news.get("publish_date", ""),
                    "publish_time": news.get("publish_time", ""),
                    "level": news.get("level", ""),
                    "stock_list_cls": news.get("stock_list", ""),
                    "summary": "",
                    "stocks": [],
                    "parse_ok": True,
                    "raw_response": "",
                    "stats": {"dry_run": True},
                }
                try:
                    on_item_done(news, {}, rec)
                except Exception as e:
                    logger.warning("on_item_done 失败: %s", e)
            n_done += 1
        return n_done

    io_lock = asyncio.Lock()
    sem = asyncio.Semaphore(max(1, int(max_concurrent)))

    async def run_one(news: Dict[str, Any]) -> None:
        nonlocal n_done
        nid = int(news["id"])
        title = (news.get("title") or "")[:80]
        logger.info("分析 id=%s | %s | %s", nid, news.get("publish_time"), title)
        async with sem:
            parsed, raw, stats = await analyze_with_kimi(
                client,
                model,
                news,
                temperature,
                max_tokens=max_tokens,
                stream=stream,
            )
        rec = {
            "id": nid,
            "title": news.get("title", ""),
            "publish_date": news.get("publish_date", ""),
            "publish_time": news.get("publish_time", ""),
            "level": news.get("level", ""),
            "stock_list_cls": news.get("stock_list", ""),
            "summary": (parsed or {}).get("summary", ""),
            "stocks": (parsed or {}).get("stocks", []),
            "parse_ok": parsed is not None,
            "raw_response": raw[:8000] if raw else "",
            "stats": stats,
        }
        async with io_lock:
            if jsonl_path:
                append_jsonl(jsonl_path, rec)
            seen.add(nid)
            if state_path:
                save_state(state_path, seen)
            print_analysis_result(news, parsed, raw, stats)
            n_done += 1
            if on_item_done:
                try:
                    on_item_done(news, parsed, rec)
                except Exception as e:
                    logger.warning("on_item_done 失败: %s", e)

    await asyncio.gather(*[run_one(n) for n in pending])
    return n_done


def main() -> None:
    parser = argparse.ArgumentParser(description="财联社电报实时拉取 + Kimi A 股分析")
    parser.add_argument(
        "--mode",
        choices=["once", "monitor"],
        default="once",
        help="once=只跑一轮；monitor=按间隔轮询",
    )
    parser.add_argument("--interval", type=int, default=60, help="monitor 间隔秒数")
    parser.add_argument("--max-rounds", type=int, default=None, help="monitor 最大轮数")
    parser.add_argument("--max-items", type=int, default=10, help="每轮最多分析几条（按时间新→旧）")
    parser.add_argument("--keyword", default="", help="搜索关键词")
    parser.add_argument("--category", default="", help="分类")
    parser.add_argument("--level", default="C", choices=["A", "B", "C"], help="最低等级")
    parser.add_argument("--cls-dir", default="cls_csv", help="爬虫输出目录（状态无关，仅占位）")
    parser.add_argument("--delay", type=float, default=1.0, help="爬虫请求间隔（monitor 轮与轮之间仍用 --interval）")
    parser.add_argument(
        "--realtime-pages",
        type=int,
        default=25,
        help="与官网电报一致：lastTime=当前时间起连翻页数，防漏稿",
    )

    parser.add_argument(
        "--api-key",
        default=None,
        help="Moonshot API Key；默认读 MOONSHOT_API_KEY / KIMI_API_KEY",
    )
    parser.add_argument(
        "--base-url",
        default="https://api.moonshot.cn/v1",
        help="OpenAI 兼容 Base URL",
    )
    parser.add_argument(
        "--model",
        default="kimi-k2.6",
        help="模型名（与 analyze_api.py 默认一致）",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1,
        help="采样温度；Kimi 多款模型仅支持 1（与 analyze_api 默认一致）",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=2048,
        help="单行回复上限；仅缩短「最坏情况」长度，对 kimi-k2.6 等模型总耗时常由生成速度决定，可试换更快模型",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="流式接收（总时长相近，但可更早看到首字；stats 中会打印 ttft）",
    )
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=3,
        help="同一轮内并发调用 Kimi 的路数（注意账号 QPS/并发上限）",
    )

    parser.add_argument(
        "--state-file",
        default="cls_telegraph_kimi_state.json",
        help="已分析 news id 去重（空路径可改为不保存：用 --no-state）",
    )
    parser.add_argument("--no-state", action="store_true", help="不读写状态文件")
    parser.add_argument(
        "--output-jsonl",
        default="cls_telegraph_kimi_results.jsonl",
        help="追加写入每条分析结果；空字符串表示不写文件",
    )
    parser.add_argument("--dry-run", action="store_true", help="只拉新闻不打 Kimi")
    parser.add_argument("--verbose", "-v", action="store_true", help="DEBUG 日志")

    args = parser.parse_args()
    logging.getLogger().setLevel(logging.DEBUG if args.verbose else logging.INFO)

    api_key = (
        args.api_key
        or os.environ.get("MOONSHOT_API_KEY")
        or os.environ.get("KIMI_API_KEY")
    )
    if not args.dry_run and not api_key:
        logger.error("未配置 API Key，请设置 MOONSHOT_API_KEY 或传入 --api-key")
        return

    if AsyncOpenAI is None:
        logger.error("请安装 openai: pip install openai")
        return

    aclient = None if args.dry_run else AsyncOpenAI(api_key=api_key, base_url=args.base_url)

    state_path = None if args.no_state else Path(args.state_file)
    jsonl_path = Path(args.output_jsonl) if args.output_jsonl else None

    seen: set = load_state(state_path) if state_path else set()
    crawler = CaiLianSheTelegraphCrawler(output_dir=args.cls_dir, delay=args.delay)

    if args.mode == "once":
        page = crawler.fetch_realtime_batch(
            keyword=args.keyword,
            category=args.category,
            max_pages=args.realtime_pages,
            min_level=args.level,
        )
        take = page[: args.max_items]
        asyncio.run(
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
            )
        )
        return

    # monitor
    rnd = 0
    try:
        while True:
            rnd += 1
            if args.max_rounds and rnd > args.max_rounds:
                break
            logger.info("—— 第 %s 轮 ——", rnd)
            page = crawler.fetch_realtime_batch(
                keyword=args.keyword,
                category=args.category,
                max_pages=args.realtime_pages,
                min_level=args.level,
            )
            take = page[: args.max_items]
            n = asyncio.run(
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
                )
            )
            if n == 0:
                logger.info("本轮无新稿或未解析到待处理条")
            time.sleep(max(1, args.interval))
    except KeyboardInterrupt:
        logger.info("已停止 monitor")


if __name__ == "__main__":
    main()
