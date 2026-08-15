#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
财联社A股24小时电报爬虫

数据源（与浏览器打开电报页一致）：
- 页面：https://www.cls.cn/telegraph （仅前端；并不提供独立「电报 JSON URL」）
- 列表接口：POST https://www.cls.cn/api/csw
  前端 telegraph.js 中即为 request({ url: "/api/csw", method: "post", data: {...} })

签名：
app=CailianpressWeb&os=web&sv=8.4.6 → SHA1 → MD5

lastTime 语义：
- 按天查历史：lasttime = 当日 23:59:59（Unix），再 ctime-1 翻页（fetch 模式）
- 实时电报：与 telegraph 页首屏一致，lastTime = 当前 Unix 时间，再 ctime-1 翻页（fetch_realtime_batch / monitor / latest）

示例：
python3 cls_telegraph_crawler.py --mode fetch --start 2020-01-01 --end 2026-04-30
python3 cls_telegraph_crawler.py --mode fetch --start 2026-04-04 --end 2026-04-06 --level A  # 只获取A级
"""

import requests
import csv
import hashlib
import time
import os
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Optional, Set, Callable
import random
import argparse

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

_DEFAULT_RAW_DIR = str(Path(__file__).resolve().parent / "data" / "raw")


class CaiLianSheTelegraphCrawler:
    """财联社电报爬虫 —— 按日期翻页，直接输出CSV"""

    def __init__(self, output_dir: str = _DEFAULT_RAW_DIR, delay: float = 1.0):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.delay = delay
        self.session = requests.Session()

        # 电报页 https://www.cls.cn/telegraph 使用的即是本站 POST /api/csw（无单独「电报域名」接口）
        self.telegraph_page_url = "https://www.cls.cn/telegraph"
        self.site_origin = "https://www.cls.cn"
        self.csw_base = f"{self.site_origin}/api/csw"
        self.app = "CailianpressWeb"
        self.os = "web"
        self.csw_sv = "8.4.6"
        self._csw_sign = self._sign(f"app={self.app}&os={self.os}&sv={self.csw_sv}")

        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "zh-CN,zh;q=0.9",
            "Referer": self.telegraph_page_url,
            "Content-Type": "application/json",
            "Origin": self.site_origin,
        }

        self._seen_ids: Set[int] = set()

        self._fields = [
            "id", "title", "content", "brief", "ctime", "publish_date", "publish_time",
            "level", "reading_num", "comment_num", "share_num", "subjects", "stock_list",
            "shareurl", "is_ad", "has_img", "category",
        ]

    # ───────────────────────────────────────────────
    # 工具
    # ───────────────────────────────────────────────

    def _sign(self, s: str) -> str:
        sha1 = hashlib.sha1()
        sha1.update(s.encode("utf-8"))
        md5 = hashlib.md5()
        md5.update(sha1.hexdigest().encode("utf-8"))
        return md5.hexdigest()

    def _day_end_ts(self, year: int, month: int, day: int) -> int:
        return int(datetime(year, month, day, 23, 59, 59).timestamp())

    def _day_start_ts(self, year: int, month: int, day: int) -> int:
        return int(datetime(year, month, day, 0, 0, 0).timestamp())

    def _write_csv(self, rows: List[Dict], path: str, mode: str = "a") -> int:
        if not rows:
            return 0
        file_exists = os.path.exists(path)
        with open(path, mode, newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=self._fields)
            if not file_exists or mode == "w":
                writer.writeheader()
            writer.writerows(rows)
        return len(rows)

    # ───────────────────────────────────────────────
    # 解析（两接口统一）
    # ───────────────────────────────────────────────

    def _parse(self, raw: Dict) -> Optional[Dict]:
        try:
            ctime = raw.get("ctime", 0)
            dt = datetime.fromtimestamp(ctime)

            subjects = []
            for s in raw.get("subjects", []) or []:
                if isinstance(s, dict) and s.get("subject_name"):
                    subjects.append(s["subject_name"])

            stocks = []
            for s in raw.get("stock_list", []) or []:
                if isinstance(s, dict):
                    name, code = s.get("name", ""), s.get("StockID", "")
                    if name and code:
                        stocks.append(f"{name}({code})")
                    elif name:
                        stocks.append(name)

            return {
                "id": raw.get("id", 0),
                "title": raw.get("title", ""),
                "content": raw.get("content", ""),
                "brief": raw.get("brief", ""),
                "ctime": ctime,
                "publish_date": dt.strftime("%Y-%m-%d"),
                "publish_time": dt.strftime("%Y-%m-%d %H:%M:%S"),
                "level": raw.get("level", "C"),
                "reading_num": raw.get("reading_num", 0),
                "comment_num": raw.get("comment_num", 0),
                "share_num": raw.get("share_num", 0),
                "subjects": ", ".join(subjects),
                "stock_list": ", ".join(stocks),
                "shareurl": raw.get("shareurl", ""),
                "is_ad": raw.get("is_ad", 0),
                "has_img": 1 if raw.get("images") else 0,
                "category": raw.get("category", ""),
            }
        except Exception as e:
            logger.warning(f"解析失败 id={raw.get('id')}: {e}")
            return None

    # ───────────────────────────────────────────────
    # 源: /api/csw（历史用当日结束时间；实时用当前时间，见 fetch_realtime_batch）
    # ───────────────────────────────────────────────

    def _fetch_csw(self, last_time: int, keyword: str = "", category: str = "") -> List[Dict]:
        body = {
            "lastTime": last_time,
            "keyword": keyword,
            "category": category,
            "os": self.os,
            "sv": self.csw_sv,
            "app": self.app,
        }
        try:
            url = f"{self.csw_base}?app={self.app}&os={self.os}&sv={self.csw_sv}&sign={self._csw_sign}"
            resp = self.session.post(url, headers=self.headers, json=body, timeout=15)
            resp.raise_for_status()
            return resp.json().get("list", [])
        except Exception as e:
            logger.error(f"csw 请求失败: {e}")
            return []

    def fetch_realtime_batch(
        self,
        keyword: str = "",
        category: str = "",
        max_pages: int = 30,
        min_level: Optional[str] = None,
    ) -> List[Dict]:
        """
        实时电报流：首屏 lastTime=当前 Unix 时间（与 www.cls.cn/telegraph 前端一致），
        之后用返回条目的 ctime-1 连续翻页，合并去重。
        """
        level_rank = {"A": 3, "B": 2, "C": 1}
        min_rank = level_rank.get(min_level.upper(), 1) if min_level else 0

        last_time = int(time.time())
        collected: List[Dict] = []
        seen_ids: Set[int] = set()

        for page in range(1, max_pages + 1):
            raw_items = self._fetch_csw(last_time, keyword, category)
            if not raw_items:
                logger.debug(f"实时拉取 页{page}: 无数据")
                break

            for raw in raw_items:
                news = self._parse(raw)
                if not news:
                    continue
                nid = int(news["id"])
                if nid in seen_ids:
                    continue
                if min_rank and level_rank.get(str(news.get("level", "C")).upper(), 1) < min_rank:
                    continue
                seen_ids.add(nid)
                collected.append(news)

            last_time = int(raw_items[-1]["ctime"]) - 1
            logger.debug(
                f"实时拉取 页{page}: 本页原始{len(raw_items)}条 → 累计解析{len(collected)} | 下次 lastTime={last_time}"
            )

            if page < max_pages:
                time.sleep(self.delay + random.uniform(0, 0.3))

        collected.sort(key=lambda x: int(x["ctime"]), reverse=True)
        return collected

    # ───────────────────────────────────────────────
    # 核心：按日期爬取
    # ───────────────────────────────────────────────

    def fetch(
        self,
        start_date: str,
        end_date: Optional[str] = None,
        keyword: str = "",
        category: str = "",
        min_level: Optional[str] = None,
        output_file: Optional[str] = None,
    ) -> str:
        """
        按日期范围爬取电报数据

        Args:
            start_date: 起始日期 YYYY-MM-DD
            end_date:   结束日期 YYYY-MM-DD（默认=今天）
            keyword:    搜索关键词
            category:   分类过滤
            min_level:  最低等级 A/B/C
            output_file: 输出CSV路径
        """
        if end_date is None:
            end_date = datetime.now().strftime("%Y-%m-%d")

        if output_file is None:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = str(self.output_dir / f"cls_telegraph_{ts}.csv")

        start_dt = datetime.strptime(start_date, "%Y-%m-%d")
        end_dt = datetime.strptime(end_date, "%Y-%m-%d")

        level_rank = {"A": 3, "B": 2, "C": 1}
        min_rank = level_rank.get(min_level.upper(), 1) if min_level else 0

        total_seen: Set[int] = set()
        total_saved = 0
        saved_files: List[str] = []

        logger.info(f"🚀 开始爬取: {start_date} ~ {end_date}")
        logger.info(f"keyword={keyword!r}, category={category!r}, min_level={min_level!r}")
        logger.info(f"输出目录: {self.output_dir}")
        logger.info("━" * 40)
        logger.info("📡 /api/csw (按日期精确翻页)")
        logger.info("━" * 40)

        current_dt = start_dt
        while current_dt <= end_dt:
            date_str = current_dt.strftime("%Y-%m-%d")
            day_news: List[Dict] = []
            day_seen: Set[int] = set()

            day_end = self._day_end_ts(current_dt.year, current_dt.month, current_dt.day)
            last_time = day_end

            logger.info(f"📅 {date_str}:")

            for page in range(1, 1000):
                raw_items = self._fetch_csw(last_time, keyword, category)
                if not raw_items:
                    logger.info(f"  页{page}: 无数据")
                    break

                page_new = 0
                page_dup = 0
                for raw in raw_items:
                    news = self._parse(raw)
                    if not news:
                        continue
                    nid = news["id"]
                    if nid in day_seen or nid in total_seen:
                        page_dup += 1
                        continue
                    if min_level and level_rank.get(news["level"].upper(), 1) < min_rank:
                        continue
                    day_seen.add(nid)
                    day_news.append(news)
                    page_new += 1

                ctime_range = f"ctime={raw_items[0]['ctime']}~{raw_items[-1]['ctime']}"
                logger.info(f"  页{page}: {page_new}条新 | 重复{page_dup} | {ctime_range} | 累计{len(day_news)}")

                # 翻页终止条件：
                # 1. last_time 已超出当天范围（说明爬完了）
                # 2. 返回空数据（服务端无更多数据）
                # 注意：即使本页全部重复，也继续翻页，因为可能后面还有新数据
                last_time = raw_items[-1]["ctime"] - 1
                day_start = self._day_start_ts(current_dt.year, current_dt.month, current_dt.day)
                if last_time < day_start:
                    break

                if page < 999:
                    time.sleep(self.delay + random.uniform(0, 0.3))

            if day_news:
                total_seen.update(day_seen)
                self._seen_ids.update(day_seen)

                # 按 ctime 正序排序当天新闻
                day_news.sort(key=lambda x: x["ctime"], reverse=False)

                # 生成当天文件路径
                day_file = str(self.output_dir / f"cls_telegraph_{date_str}.csv")
                self._write_csv(day_news, day_file, mode="w")
                saved_files.append(day_file)
                total_saved += len(day_news)

                # 当天等级统计
                day_level_counts = {}
                for n in day_news:
                    lv = n["level"].upper()
                    day_level_counts[lv] = day_level_counts.get(lv, 0) + 1

                logger.info(f"✅ {len(day_news)} 条 → {day_file}")
                logger.info(f"   等级分布: {day_level_counts}")
            else:
                logger.info("无数据")

            current_dt += timedelta(days=1)

        # ── 汇总 ──
        if total_saved > 0:
            logger.info(f"💾 总计 {total_saved} 条，已保存 {len(saved_files)} 个文件")
            for f in saved_files:
                logger.info(f"   {f}")
        else:
            logger.warning("⚠️ 无数据")

        return saved_files

    # ───────────────────────────────────────────────
    # 实时监控
    # ───────────────────────────────────────────────

    def monitor(
        self,
        interval: int = 60,
        keyword: str = "",
        category: str = "",
        min_level: str = "C",
        callback: Optional[Callable] = None,
        max_rounds: Optional[int] = None,
        output_file: Optional[str] = None,
        realtime_pages: int = 30,
    ) -> str:
        if output_file is None:
            ts = datetime.now().strftime("%Y%m%d")
            output_file = str(self.output_dir / f"cls_telegraph_realtime_{ts}.csv")

        logger.info(f"🔴 实时监控启动 → {output_file}")
        logger.info(
            f"间隔={interval}s, keyword={keyword!r}, 最低等级={min_level}, 每轮实时翻页≤{realtime_pages}"
        )
        logger.info("按 Ctrl+C 停止")

        round_num = 0
        total_saved = 0

        try:
            while True:
                round_num += 1
                if max_rounds and round_num > max_rounds:
                    break

                ts = datetime.now().strftime("%H:%M:%S")
                logger.info(f"[{ts}] #{round_num} 检查...")

                new_items = []
                batch = self.fetch_realtime_batch(
                    keyword=keyword,
                    category=category,
                    max_pages=realtime_pages,
                    min_level=min_level,
                )
                for news in batch:
                    if news["id"] not in self._seen_ids:
                        new_items.append(news)
                        self._seen_ids.add(news["id"])

                # 按ctime倒序去重
                seen_in_round = set()
                deduped = []
                for n in sorted(new_items, key=lambda x: x["ctime"], reverse=True):
                    if n["id"] not in seen_in_round:
                        seen_in_round.add(n["id"])
                        deduped.append(n)

                if deduped:
                    saved = self._write_csv(deduped, output_file, mode="a")
                    total_saved += saved
                    logger.info(f"🆕 {saved} 条新电报（累计{total_saved}）")

                    for n in deduped[:10]:  # 只显示前10条
                        icon = {"A": "🔴", "B": "🟡", "C": "⚪"}.get(n["level"].upper(), "⚪")
                        logger.info(f"  {icon} [{n['publish_time']}] {n['content'][:70]}...")
                        if n["stock_list"]:
                            logger.info(f"     📈 {n['stock_list']}")

                    if callback:
                        callback(deduped)
                else:
                    logger.info("无更新")

                time.sleep(interval)

        except KeyboardInterrupt:
            logger.info(f"🛑 监控已停止，累计保存 {total_saved} 条 → {output_file}")

        return output_file

    # ───────────────────────────────────────────────
    # 快速拉取
    # ───────────────────────────────────────────────

    def pull_latest(
        self,
        keyword: str = "",
        category: str = "",
        output_file: Optional[str] = None,
        realtime_pages: int = 25,
    ) -> str:
        if output_file is None:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = str(self.output_dir / f"cls_telegraph_{ts}.csv")

        all_news = self.fetch_realtime_batch(
            keyword=keyword,
            category=category,
            max_pages=realtime_pages,
            min_level=None,
        )
        seen = {int(n["id"]) for n in all_news}

        if all_news:
            self._write_csv(all_news, output_file, mode="w")
            self._seen_ids.update(seen)
            logger.info(f"💾 已写入 {len(all_news)} 条 → {output_file}")
        else:
            logger.warning("⚠️ 无新数据")

        return output_file

    # ───────────────────────────────────────────────
    # CSV合并
    # ───────────────────────────────────────────────

    def merge_csv(self, *filepaths: str, output: Optional[str] = None) -> str:
        if not filepaths:
            raise ValueError("至少提供一个文件路径")

        all_rows = []
        seen = set()

        for fp in filepaths:
            if not os.path.exists(fp):
                logger.warning(f"⚠️ 文件不存在: {fp}")
                continue
            with open(fp, "r", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    nid = int(row["id"])
                    if nid in seen:
                        continue
                    seen.add(nid)
                    all_rows.append(row)

        all_rows.sort(key=lambda r: int(r["ctime"]), reverse=True)

        if output is None:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            output = str(self.output_dir / f"cls_telegraph_merged_{ts}.csv")

        with open(output, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=self._fields)
            writer.writeheader()
            writer.writerows(all_rows)

        logger.info(f"💾 合并完成: {len(all_rows)} 条（去重后）→ {output}")
        return output


# ═══════════════════════════════════════════════════
# 命令行入口
# ═══════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="财联社A股24小时电报爬虫")
    parser.add_argument("--mode", choices=["fetch", "monitor", "latest", "merge"], default="fetch")
    parser.add_argument("--start", default=None, help="起始日期 YYYY-MM-DD（fetch模式）")
    parser.add_argument("--end", default=None, help="结束日期 YYYY-MM-DD（默认=今天）")
    parser.add_argument("--keyword", default="", help="搜索关键词")
    parser.add_argument("--category", default="", help="分类过滤")
    parser.add_argument("--level", default=None, choices=["A", "B", "C"], help="最低等级 A/B/C")
    parser.add_argument("--interval", type=int, default=60, help="监控轮询间隔（秒）")
    parser.add_argument(
        "--realtime-pages",
        type=int,
        default=30,
        help="实时模式每轮最多翻页数（lastTime=当前时间起，再 ctime-1）",
    )
    parser.add_argument("--output", default=None, help="输出CSV路径")
    parser.add_argument("--dir", default=_DEFAULT_RAW_DIR, help="输出目录")
    parser.add_argument("--files", nargs="+", default=None, help="合并模式：CSV文件列表")

    args = parser.parse_args()
    crawler = CaiLianSheTelegraphCrawler(output_dir=args.dir)

    if args.mode == "fetch":
        if not args.start:
            logger.error("❌ fetch 模式需指定 --start YYYY-MM-DD")
            return
        path = crawler.fetch(
            start_date=args.start,
            end_date=args.end,
            keyword=args.keyword,
            category=args.category,
            min_level=args.level,
            output_file=args.output,
        )
        logger.info(f"✅ 输出: {path}")

    elif args.mode == "monitor":
        crawler.monitor(
            interval=args.interval,
            keyword=args.keyword,
            category=args.category,
            min_level=args.level or "C",
            output_file=args.output,
            realtime_pages=args.realtime_pages,
        )

    elif args.mode == "latest":
        path = crawler.pull_latest(
            keyword=args.keyword,
            category=args.category,
            output_file=args.output,
            realtime_pages=args.realtime_pages,
        )
        logger.info(f"✅ 输出: {path}")

    elif args.mode == "merge":
        if not args.files:
            logger.error("❌ 合并模式需指定 --files a.csv b.csv")
            return
        crawler.merge_csv(*args.files, output=args.output)


if __name__ == "__main__":
    main()
