#!/usr/bin/env python3
"""
使用阿里云 DashScope API 分析财联社新闻与A股关联
无需本地加载模型，直接调用云端 Qwen API
"""

import os
import re
import json
import asyncio
import time
import pandas as pd
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from tqdm import tqdm
import argparse
import logging
import warnings
warnings.filterwarnings('ignore')

# OpenAI 客户端（用于调用 DashScope）
try:
    from openai import AsyncOpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    print("警告: openai 未安装，请运行: pip install openai")

# 配置
DEFAULT_INPUT_DIR = "cls_csv"
DEFAULT_OUTPUT_DIR = "news_out/cls_stock_analysis_api"
MAX_CONTENT_LENGTH = 1500

# 系统提示词
SYSTEM_PROMPT = """你是专业A股金融分析师。分析新闻与A股的关联。

分析要求：
1. 识别新闻直接相关的A股行业板块（如：新能源、半导体、医药、金融等）
2. 识别具体提到的A股上市公司股票名称和代码
3. 分析新闻对板块/股票的利好/利空/中性影响
4. 必须只返回JSON格式，不要任何解释、思考过程或markdown

股票代码格式：
- 沪市股票：600xxx.SH 或 688xxx.SH
- 深市股票：000xxx.SZ 或 300xxx.SZ

必须返回的JSON格式示例：
{"sectors":[{"name":"新能源汽车","impact":"positive","confidence":0.9,"reason":"比亚迪销量大增利好整个板块"}],"stocks":[{"name":"比亚迪","code":"002594.SZ","impact":"positive","confidence":0.95,"reason":"公司销量突破300万辆，业绩超预期"}],"summary":"比亚迪销量大增利好新能源汽车板块"}

规则：
- 无关A股的新闻返回：{"sectors":[],"stocks":[],"summary":"与A股无明显关联"}
- 禁止输出任何JSON之外的内容
- 禁止输出思考过程、解释说明、markdown格式"""


# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)


def strip_thinking(text: str) -> str:
    """去掉思维链（包括think标签和Thinking Process），便于解析 JSON。"""
    if not text:
        return text
    # 官方 <|think|>...|</think|> 或 <think>...</think>
    t = re.sub(
        r"[<\|]think[>\|][\s\S]*?[<\|]/think[>\|]",
        "",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    # 兼容日志里被脱敏展示的写法
    t = re.sub(
        r"[\s\S]*?redients",
        "",
        t,
        flags=re.DOTALL | re.IGNORECASE,
    )
    # Thinking Process: 开头的英文提纲
    t = re.sub(r"(?is)^Thinking Process:\s*[\s\S]*?(?=\{|\[|```)", "", t)
    return t.strip()


def extract_json_from_response(response: str) -> Optional[Dict]:
    """从模型响应中提取JSON"""
    if not response:
        return None

    response = strip_thinking(response)

    # 1. 尝试提取markdown代码块中的JSON
    code_block_pattern = r'```(?:json)?\s*\n?([\s\S]*?)```'
    matches = re.findall(code_block_pattern, response)
    for match in matches:
        try:
            data = json.loads(match.strip())
            if "sectors" in data or "stocks" in data:
                return data
        except:
            continue

    # 2. 清理响应
    cleaned = re.sub(r'```json\s*', '', response)
    cleaned = re.sub(r'```\s*', '', cleaned)

    # 3. 尝试匹配平衡的JSON对象
    depth = 0
    start_idx = -1
    for i, char in enumerate(cleaned):
        if char == '{':
            if depth == 0:
                start_idx = i
            depth += 1
        elif char == '}':
            depth -= 1
            if depth == 0 and start_idx != -1:
                try:
                    candidate = cleaned[start_idx:i+1]
                    data = json.loads(candidate)
                    if "sectors" in data or "stocks" in data:
                        return data
                except:
                    continue

    return None


def flatten_results(results: List[Optional[Dict]], news_data: List[Tuple], contents: List[str]) -> List[Dict]:
    """扁平化分析结果，包含原始新闻内容"""
    rows = []

    for i, result in enumerate(results):
        if not result:
            continue

        news_id, title, publish_date = news_data[i]
        content = contents[i]  # 原始新闻内容
        sectors = result.get("sectors", [])
        stocks = result.get("stocks", [])

        # 处理股票
        for stock in stocks:
            rows.append({
                "news_id": news_id,
                "title": title,
                "content": content,  # 添加原始内容
                "publish_date": publish_date,
                "type": "stock",
                "name": stock.get("name", ""),
                "code": stock.get("code", ""),
                "sector": "",
                "impact": stock.get("impact", "neutral"),
                "confidence": stock.get("confidence", 0),
                "reason": stock.get("reason", ""),
                "summary": result.get("summary", "")
            })

        # 处理板块（无股票时）
        if not stocks and sectors:
            for sector in sectors:
                rows.append({
                    "news_id": news_id,
                    "title": title,
                    "content": content,  # 添加原始内容
                    "publish_date": publish_date,
                    "type": "sector",
                    "name": sector.get("name", ""),
                    "code": "",
                    "sector": sector.get("name", ""),
                    "impact": sector.get("impact", "neutral"),
                    "confidence": sector.get("confidence", 0),
                    "reason": sector.get("reason", ""),
                    "summary": result.get("summary", "")
                })

    return rows


class DashScopeAnalyzer:
    """阿里云 DashScope API 分析器"""

    def __init__(self, api_key: str, base_url: str, model: str,
                 max_concurrent: int = 10, temperature: float = 0.2):
        if not OPENAI_AVAILABLE:
            raise RuntimeError("openai 未安装，请运行: pip install openai")

        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.max_concurrent = max_concurrent
        self.temperature = temperature

        # 创建异步客户端
        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
        )

        # 信号量控制并发
        self.semaphore = asyncio.Semaphore(max_concurrent)

    async def analyze_single(self, content: str, item_idx: int = 0) -> Tuple[Optional[Dict], str, Dict]:
        """异步分析单条新闻"""
        truncated = content[:MAX_CONTENT_LENGTH] if len(content) > MAX_CONTENT_LENGTH else content

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"分析新闻：{truncated}"}
        ]

        start_time = time.time()

        # 使用信号量控制并发
        async with self.semaphore:
            try:
                response = await self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=2048,
                )
                elapsed = time.time() - start_time

                raw_text = response.choices[0].message.content
                result = extract_json_from_response(raw_text)

                stats = {
                    "elapsed_time": elapsed,
                    "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
                    "output_tokens": response.usage.completion_tokens if response.usage else 0,
                    "total_tokens": response.usage.total_tokens if response.usage else 0,
                    "finish_reason": response.choices[0].finish_reason,
                }

                logger.debug(
                    f"[Item {item_idx}] API调用完成: "
                    f"{stats['prompt_tokens']} prompt, {stats['output_tokens']} output, "
                    f"耗时:{elapsed:.2f}s, finish_reason={stats['finish_reason']}"
                )

                return result, raw_text, stats

            except Exception as e:
                logger.error(f"[Item {item_idx}] API调用失败: {e}")
                return None, "", {"error": str(e), "elapsed_time": time.time() - start_time}

    async def analyze_batch(self, contents: List[str], batch_idx: int = 0) -> List[Optional[Dict]]:
        """异步批量分析"""
        batch_size = len(contents)
        logger.info(f"[Batch {batch_idx} Start] 批大小: {batch_size}, 并发数: {self.max_concurrent}")
        start_time = time.time()

        # 创建所有任务
        tasks = [self.analyze_single(content, i) for i, content in enumerate(contents)]

        # 并发执行
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # 处理结果
        processed_results = []
        all_stats = []
        success_count = 0
        fail_count = 0
        total_prompt_tokens = 0
        total_output_tokens = 0

        for i, result_tuple in enumerate(results):
            if isinstance(result_tuple, Exception):
                logger.error(f"[Item {i+1}] 异常: {result_tuple}")
                processed_results.append(None)
                fail_count += 1
                continue

            result, raw_response, stats = result_tuple
            all_stats.append(stats)

            total_prompt_tokens += stats.get("prompt_tokens", 0)
            total_output_tokens += stats.get("output_tokens", 0)

            if result:
                processed_results.append(result)
                success_count += 1
                stocks = len(result.get("stocks", []))
                sectors = len(result.get("sectors", []))
                logger.debug(f"[Item {i+1}] 解析成功 - 股票:{stocks}, 板块:{sectors}")
            else:
                processed_results.append(None)
                fail_count += 1
                logger.warning(f"[Item {i+1}] 解析失败")
                # 打印原始输出（前2500字符）
                ro_show = raw_response[:2500] if len(raw_response) <= 2500 else raw_response[:2500] + "... [截断]"
                logger.debug(f"[Item {i+1}] 原始输出:\n{ro_show}")

        inference_time = time.time() - start_time
        avg_time = inference_time / batch_size if batch_size > 0 else 0

        logger.info(
            f"[Batch {batch_idx} Complete] 批大小:{batch_size}, 耗时:{inference_time:.2f}s, "
            f"成功率:{success_count}/{batch_size}, 失败:{fail_count}, 平均每条:{avg_time:.2f}s"
        )
        logger.info(
            f"[Batch {batch_idx} Stats] Prompt tokens:{total_prompt_tokens}, "
            f"Output tokens:{total_output_tokens}, "
            f"Total tokens:{total_prompt_tokens + total_output_tokens}"
        )

        return processed_results


async def process_csv_file(
    analyzer: DashScopeAnalyzer,
    csv_path: Path,
    output_dir: str,
    batch_size: int = 50
) -> Tuple[int, int]:
    """处理单个CSV文件"""
    logger.info(f"\n{'='*60}")
    logger.info(f"[File Start] 开始处理: {csv_path.name}")
    file_start_time = time.time()

    try:
        df = pd.read_csv(csv_path)
        logger.info(f"[File Load] 读取CSV成功: {len(df)} 行")
    except Exception as e:
        logger.error(f"[File Error] 读取失败: {e}")
        return 0, 0

    if 'content' not in df.columns:
        logger.error(f"[File Error] CSV文件缺少content字段")
        return 0, 0

    # 过滤有效内容
    valid_df = df[df['content'].notna() & (df['content'].str.len() > 10)].copy()
    total = len(valid_df)

    if total == 0:
        logger.warning(f"[File Warning] 无有效内容")
        return 0, 0

    logger.info(f"[File Info] 有效新闻: {total} 条, 批大小: {batch_size}")

    all_rows = []

    # 批量处理
    pbar = tqdm(total=total, desc="  进度", ncols=70)

    for batch_idx, start_idx in enumerate(range(0, total, batch_size)):
        end_idx = min(start_idx + batch_size, total)
        batch_df = valid_df.iloc[start_idx:end_idx]
        current_batch_size = len(batch_df)

        contents = batch_df['content'].tolist()
        news_data = [
            (row.get('id', start_idx+i), row.get('title', ''), row.get('publish_date', ''))
            for i, (_, row) in enumerate(batch_df.iterrows())
        ]

        # API批量分析
        try:
            results = await analyzer.analyze_batch(contents, batch_idx)
            rows = flatten_results(results, news_data, contents)  # 传入 contents
            all_rows.extend(rows)
        except Exception as e:
            logger.error(f"[Batch {batch_idx+1} Error] 批次处理出错: {e}")

        pbar.update(current_batch_size)

    pbar.close()

    # 保存结果
    file_total_time = time.time() - file_start_time

    if all_rows:
        result_df = pd.DataFrame(all_rows)
        output_path = Path(output_dir) / f"{csv_path.stem}_stocks.csv"
        result_df.to_csv(output_path, index=False, encoding='utf-8-sig')

        stock_count = len(result_df[result_df['type'] == 'stock'])
        sector_count = len(result_df[result_df['type'] == 'sector'])

        logger.info(f"[File Complete] {csv_path.name}")
        logger.info(f"  总耗时: {file_total_time:.2f}s")
        logger.info(f"  处理速度: {total/file_total_time:.2f} 条/秒")
        logger.info(f"  发现关联: {len(result_df)} 条")
        logger.info(f"    - 股票记录: {stock_count}")
        logger.info(f"    - 板块记录: {sector_count}")
        logger.info(f"  输出文件: {output_path}")

        return len(result_df), total
    else:
        logger.warning(f"[File Complete] {csv_path.name} - 未发现A股关联")
        logger.info(f"  总耗时: {file_total_time:.2f}s")
        return 0, total


async def main_async(args):
    """异步主函数"""
    start_time = time.time()

    print("=" * 60)
    print("财联社新闻A股分析工具 (阿里云 DashScope API 版)")
    print("=" * 60)
    logger.info("[System] 启动API分析工具")

    if not OPENAI_AVAILABLE:
        logger.error("openai 未安装")
        print("=" * 60)
        print("错误: openai 未安装")
        print("=" * 60)
        print("\n请安装 openai:")
        print("  pip install openai")
        print("=" * 60)
        return

    # 获取API密钥
    api_key = args.api_key or os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        logger.error("未提供API密钥")
        print("=" * 60)
        print("错误: 未提供API密钥")
        print("=" * 60)
        print("\n请通过以下方式之一提供API密钥:")
        print("  1. 环境变量: export DASHSCOPE_API_KEY=your_key")
        print("  2. 命令行参数: --api-key your_key")
        print("=" * 60)
        return

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    logger.info(f"[System] 输出目录: {args.output_dir}")

    # 创建API分析器
    analyzer = DashScopeAnalyzer(
        api_key=api_key,
        base_url=args.base_url,
        model=args.model,
        max_concurrent=args.max_concurrent,
        temperature=args.temperature,
    )

    # 获取CSV文件
    csv_files = sorted(Path(args.input_dir).glob(args.file_pattern))

    if args.max_files:
        csv_files = csv_files[:args.max_files]

    if not csv_files:
        print(f"未找到CSV文件: {args.input_dir}")
        return

    print(f"找到 {len(csv_files)} 个文件")
    print(f"使用模型: {args.model}")
    print(f"并发数: {args.max_concurrent}")
    print("-" * 60)

    # 统计
    total_records = 0
    total_news = 0

    # 处理文件
    for csv_file in csv_files:
        records, news = await process_csv_file(
            analyzer, csv_file, args.output_dir, args.batch_size
        )
        total_records += records
        total_news += news

    # 汇总
    total_time = time.time() - start_time
    print("\n" + "=" * 60)
    print("处理完成!")
    print(f"  文件数: {len(csv_files)}")
    print(f"  新闻数: {total_news}")
    print(f"  关联记录: {total_records}")
    print(f"  总耗时: {total_time:.2f}s")
    print(f"  平均速度: {total_news/total_time:.2f} 条/秒" if total_news > 0 else "  平均速度: N/A")
    print(f"  输出目录: {args.output_dir}/")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description='使用阿里云 DashScope API 分析财联社新闻与A股关联'
    )
    parser.add_argument('--input-dir', default=DEFAULT_INPUT_DIR, help='输入CSV目录')
    parser.add_argument('--output-dir', default=DEFAULT_OUTPUT_DIR, help='输出目录')
    parser.add_argument('--batch-size', type=int, default=50,
                        help='每批处理的新闻数（默认50，API建议50-100）')
    parser.add_argument('--max-files', type=int, default=None, help='最大处理文件数')
    parser.add_argument('--file-pattern', default='*.csv', help='文件匹配模式')

    # API 参数
    parser.add_argument('--api-key', default='sk-fkuabLOTICCOggu5ASa38IWurgSVBSiBzU4LbHeNVyh1XFTY',
                        help='DashScope API密钥（默认从环境变量DASHSCOPE_API_KEY读取）')
    parser.add_argument('--base-url', default="https://api.moonshot.cn/v1",
                        help='DashScope API基础URL')
    parser.add_argument('--model', default="kimi-k2.6",
                        help='模型名称（默认qwen-plus，可选qwen-max、qwen-turbo等）')
    parser.add_argument('--max-concurrent', type=int, default=40,
                        help='最大并发请求数（默认10，API有QPS限制）')
    parser.add_argument('--temperature', type=float, default=1,
                        help='采样温度（默认0.2）')

    # 日志参数
    parser.add_argument('--log-level', default='INFO',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                        help='日志级别（默认INFO）')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='详细日志模式')

    args = parser.parse_args()

    # 设置日志级别
    log_level = 'DEBUG' if args.verbose else args.log_level
    logging.getLogger().setLevel(getattr(logging, log_level))
    logger.info(f"[System] 日志级别设置为: {log_level}")

    # 运行异步主函数
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
