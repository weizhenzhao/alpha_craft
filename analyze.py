#!/usr/bin/env python3
"""
使用 vLLM + asyncio + 线程池 异步分析财联社新闻与A股关联
结合 vLLM 的高吞吐量和 asyncio 的并发能力
"""

import os
import re
import json
import asyncio
import time
import pandas as pd
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
import argparse
import logging
import warnings
from transformers import AutoTokenizer

from cls_news.sentiment.judge import (
    impact_agrees_keyword,
    keyword_sentiment_from_title_content,
)

warnings.filterwarnings('ignore')

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

# vLLM 导入
try:
    from vllm import AsyncLLMEngine, SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    VLLM_AVAILABLE = True
except ImportError:
    VLLM_AVAILABLE = False
    print("警告: vLLM 未安装，请运行: pip install vllm")

# 配置
MODEL_PATH = "/root/autodl-tmp/models/Qwen/Qwen3.6-35B-A3B"
DEFAULT_INPUT_DIR = "cls_csv"
DEFAULT_OUTPUT_DIR = "news_out/cls_stock_analysis_vllm_async"
MAX_CONTENT_LENGTH = 1500

# 系统提示词：顶层仅 summary + stocks[]（旧版含 sectors/leading_stocks 的输出仍可在程序里兼容）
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

def strip_qwen_thinking(text: str) -> str:
    """去掉 Qwen 思维链标签及常见英文「思考过程」前缀，便于解析 JSON。"""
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
    # 兼容日志里被脱敏展示的写法（若出现）
    t = re.sub(
        r"<think>[\s\S]*?</think>",
        "",
        t,
        flags=re.DOTALL | re.IGNORECASE,
    )
    t = re.sub(r"(?is)^Thinking Process:\s*[\s\S]*?(?=\{|\[|```)", "", t)
    # 常见英文思考标题（只剥单行，长思维链交给 extract 里多候选 JSON 解析）
    t = re.sub(r"(?im)^\s*Here'?s a thinking process:\s*", "", t)
    t = re.sub(r"(?im)^\s*#*\s*Thinking\s+process:\s*", "", t)
    return t.strip()


def _iter_balanced_json_objects(s: str):
    """从每个「起始 {」扫描一个平衡花括号子串（忽略字符串内的括号需简化：新闻 JSON 一般无嵌套花括号字符串问题）。"""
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


def extract_json_from_response(response: str) -> Optional[Dict]:
    """从模型响应中提取 JSON（兼容思维链写在 JSON 之前、且文中含 { 的情况）。"""
    if not response:
        return None

    response = strip_qwen_thinking(response)

    # 1. 尝试提取 markdown 代码块中的 JSON
    code_block_pattern = r"```(?:json)?\s*\n?([\s\S]*?)```"
    matches = re.findall(code_block_pattern, response)
    for match in matches:
        try:
            data = json.loads(match.strip())
            if isinstance(data, dict) and ("stocks" in data or "sectors" in data):
                return data
        except Exception:
            continue

    # 2. 清理响应
    cleaned = re.sub(r"```json\s*", "", response)
    cleaned = re.sub(r"```\s*", "", cleaned)

    # 3. 枚举所有平衡 {…} 子串，优先取「能解析且含 stocks（或旧版 sectors）」的最后一个
    candidates: List[str] = list(_iter_balanced_json_objects(cleaned))
    for cand in reversed(candidates):
        try:
            data = json.loads(cand)
            if isinstance(data, dict) and ("stocks" in data or "sectors" in data):
                return data
        except Exception:
            continue

    # 4. 回退：旧版逐字符深度（不计字符串）——少数无引号嵌套场景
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


def _norm_code(code: object) -> str:
    if code is None:
        return ""
    return str(code).strip().upper()


def flatten_results(results: List[Optional[Dict]], news_data: List[Tuple]) -> List[Dict]:
    """扁平化分析结果；news_data 每项为 (news_id, title, publish_date, publish_time, content)。

    publish_time 来自财联社 CSV 的精确发布时间（含秒），可能为空字符串。
    只输出带合法股票代码的行（不写 type=sector 的纯板块行）。
    """
    rows: List[Dict] = []

    for i, result in enumerate(results):
        if not result:
            continue

        news_id, title, publish_date, publish_time, content = news_data[i]
        content = content if content is not None else ""
        publish_time = (publish_time or "").strip() if publish_time is not None else ""
        sectors = result.get("sectors", []) or []
        stocks = result.get("stocks", []) or []
        summary = result.get("summary", "")

        kw_fields = keyword_sentiment_from_title_content(title, content)
        base = {
            "news_id": news_id,
            "title": title,
            "publish_date": publish_date,
            "publish_time": publish_time,
            "content": content,
            **kw_fields,
        }

        seen_codes: set[str] = set()

        def append_stock_row(
            stock: Dict,
            *,
            sector_name: str,
            extra_reason_prefix: str = "",
        ) -> None:
            code = _norm_code(stock.get("code"))
            if not code:
                return
            if code in seen_codes:
                return
            seen_codes.add(code)
            name = stock.get("name", "") or ""
            reason = stock.get("reason", "") or ""
            if extra_reason_prefix:
                reason = f"{extra_reason_prefix}{reason}" if reason else extra_reason_prefix.rstrip("：;；")

            im = stock.get("impact", "neutral")
            rows.append({
                **base,
                "type": "stock",
                "name": name,
                "code": code,
                "sector": sector_name or (stock.get("sector") or "") or "",
                "impact": im,
                "confidence": stock.get("confidence", 0),
                "reason": reason,
                "summary": summary,
                "from_sector_leader": bool(extra_reason_prefix),
                "impact_agrees_keyword": impact_agrees_keyword(im, base["keyword_sentiment"]),
            })

        # 新版：仅 stocks；旧版：sectors[].leading_stocks（仍兼容，后处理以去重）
        for stock in stocks:
            if not isinstance(stock, dict):
                continue
            sec = (stock.get("sector") or "").strip()
            append_stock_row(stock, sector_name=sec, extra_reason_prefix="")

        for sector in sectors:
            if not isinstance(sector, dict):
                continue
            sname = (sector.get("name") or "").strip()
            leaders = sector.get("leading_stocks") or []
            if not isinstance(leaders, list):
                continue
            for ls in leaders:
                if not isinstance(ls, dict):
                    continue
                append_stock_row(
                    ls,
                    sector_name=sname,
                    extra_reason_prefix=f"【板块龙头·{sname}】" if sname else "【板块龙头】",
                )

    return rows


class AsyncVLLMAnalyzer:
    """异步 vLLM 分析器 - 使用 AsyncLLMEngine 实现真正的异步推理"""

    def __init__(self, model_path: str, tensor_parallel_size: int = 1,
                 gpu_memory_utilization: float = 0.95, dtype: str = "bfloat16",
                 max_workers: int = 4,
                 moe_backend: str = "auto",
                 print_sample_io: bool = True,
                 show_prompt: bool = False,
                 show_prompt_n: int = 1,
                 show_prompt_max_chars: int = 0,
                 fail_prompt_log_chars: int = 12000):
        if not VLLM_AVAILABLE:
            raise RuntimeError("vLLM 未安装，请运行: pip install vllm")

        self.model_path = model_path
        self.tensor_parallel_size = tensor_parallel_size
        self.gpu_memory_utilization = gpu_memory_utilization
        self.dtype = dtype
        self.max_workers = max_workers
        self.moe_backend = moe_backend
        self.print_sample_io = print_sample_io
        self._sample_io_printed = False

        self.show_prompt = show_prompt
        self.show_prompt_n = show_prompt_n
        self.show_prompt_max_chars = show_prompt_max_chars
        self._show_prompt_emitted = 0
        self.fail_prompt_log_chars = fail_prompt_log_chars

        self.engine = None
        self.tokenizer = None
        self.sampling_params = SamplingParams(
            temperature=0.2,
            top_p=0.9,
            max_tokens=2048,
        )

    async def load(self):
        """异步加载模型 - 使用 AsyncLLMEngine"""
        print(f"使用 vLLM AsyncLLMEngine 异步加载模型...")
        print(f"  路径: {self.model_path}")
        print(f"  数据类型: {self.dtype}")
        print(f"  GPU利用率: {self.gpu_memory_utilization}")
        print(f"  张量并行: {self.tensor_parallel_size}")

        # 检查 vLLM 日志级别
        vllm_log_level = os.environ.get('VLLM_LOGGING_LEVEL', 'INFO')
        print(f"  vLLM日志级别: {vllm_log_level} (可通过 VLLM_LOGGING_LEVEL 环境变量设置)")

        # MoE：SM12（如 RTX 5090）上 FlashInfer CUTLASS 会 JIT compute_120f，需 CUDA 12.9+ 的 nvcc；
        # 系统自带 nvcc 过旧时会报 Unsupported gpu architecture 'compute_120f'。
        moe_backend = self.moe_backend
        if moe_backend == "auto":
            try:
                import torch

                if torch.cuda.is_available():
                    cap_major, _ = torch.cuda.get_device_capability(0)
                    if cap_major == 12:
                        moe_backend = "triton"
            except Exception:
                pass
        print(f"  MoE 后端: {moe_backend}")

        # 配置 AsyncLLMEngine 参数
        engine_args = AsyncEngineArgs(
            model=self.model_path,
            dtype=self.dtype,
            tensor_parallel_size=self.tensor_parallel_size,
            gpu_memory_utilization=self.gpu_memory_utilization,
            trust_remote_code=True,
            max_model_len=4096,
            max_num_seqs=256,
            enable_log_requests=True,  # 启用请求日志记录
            disable_log_stats=False,    # 启用统计日志
            moe_backend=moe_backend,
        )

        # 创建异步引擎
        self.engine = AsyncLLMEngine.from_engine_args(engine_args)

        # 与模型自带 chat_template 一致；关闭 thinking 避免长思维链占满输出、JSON 解析失败
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, trust_remote_code=True
        )

        print("✓ vLLM AsyncLLMEngine 加载完成！\n")

    def _maybe_print_sample_io(
        self,
        batch_idx: int,
        item_idx: int,
        truncated_user_text: str,
        original_content_len: int,
        response: str,
        result: Optional[Dict],
    ) -> None:
        """整次运行中打印一条样例：用户侧输入（送入模型的正文片段）与模型原始输出 / 解析结果。"""
        if not self.print_sample_io or self._sample_io_printed:
            return
        if batch_idx != 0 or item_idx != 0:
            return
        self._sample_io_printed = True

        lim_in, lim_out = 2500, 5000
        tin = truncated_user_text
        if len(tin) > lim_in:
            tin = (
                tin[:lim_in]
                + f"\n... [输入已截断，本段长度 {len(truncated_user_text)}，"
                f"CSV 原文总长度 {original_content_len}]"
            )

        rout = response or ""
        if len(rout) > lim_out:
            rout = rout[:lim_out] + f"\n... [原始输出已截断，总长 {len(response)}]"

        parsed = (
            json.dumps(result, ensure_ascii=False, indent=2)
            if result
            else "(未能解析为 JSON)"
        )

        print(
            f"\n{'=' * 60}\n"
            f"[样例 I/O] 全任务仅打印一次（batch={batch_idx}, item={item_idx}）\n"
            f"{'=' * 60}\n"
            f"【输入】送入模型的用户正文（与 MAX_CONTENT_LENGTH={MAX_CONTENT_LENGTH} 截断规则一致）:\n"
            f"{'-' * 60}\n{tin}\n"
            f"{'-' * 60}\n"
            f"【输出】模型原始文本:\n"
            f"{'-' * 60}\n{rout}\n"
            f"{'-' * 60}\n"
            f"【输出】解析后的 JSON（extract_json_from_response）:\n"
            f"{'-' * 60}\n{parsed}\n"
            f"{'=' * 60}\n",
            flush=True,
        )

    async def analyze_single(
        self,
        content: str,
        request_id: str,
        item_idx: int = 0,
        batch_idx: int = 0,
    ) -> Tuple[Optional[Dict], str, Dict]:
        """异步分析单条新闻，返回 (解析结果, 原始响应, 统计信息)"""
        truncated = content[:MAX_CONTENT_LENGTH] if len(content) > MAX_CONTENT_LENGTH else content
        orig_len = len(content) if content else 0
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"分析新闻：{truncated}\n（只输出 JSON：summary + stocks。）"}
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            chat_template_kwargs={"enable_thinking": False},
        )
        # Qwen 模板里 <|think|> 后面常跟空白，去掉略省 token
        prompt = re.sub(r"(<\|think\|>)\s*", r"\1", prompt)
        prompt = prompt[:-1]

        # logger.info(f"===================== start ===========================")
        # logger.info(f"[Prompt] {prompt}")
        # logger.info(f"===================== end ===========================")



        # 记录开始时间
        start_time = time.time()

        # 使用 AsyncLLMEngine.generate 进行异步推理
        results_generator = self.engine.generate(
            prompt=prompt,
            sampling_params=self.sampling_params,
            request_id=request_id
        )

        # 获取最终结果（async for 会等到生成完成）
        final_output = None
        token_count = 0

        async for request_output in results_generator:
            final_output = request_output
            # 记录生成的token数
            if final_output.outputs:
                token_count = len(final_output.outputs[0].token_ids)

        elapsed_time = time.time() - start_time

        stats = {
            "elapsed_time": elapsed_time,
            "token_count": token_count,
            "request_id": request_id,
        }

        if final_output and final_output.outputs:
            response = final_output.outputs[0].text
            result = extract_json_from_response(response)

            # 解析失败时附带输入 prompt，便于对照「Thinking Process」类输出
            if result is None:
                stats["input_prompt"] = prompt

            # 添加更多统计信息
            if hasattr(final_output, 'prompt_token_ids'):
                stats["prompt_tokens"] = len(final_output.prompt_token_ids)
            if hasattr(final_output, 'outputs') and final_output.outputs:
                out0 = final_output.outputs[0]
                stats["output_tokens"] = len(out0.token_ids)
                fr = getattr(out0, "finish_reason", None)
                if fr is not None:
                    stats["finish_reason"] = fr

            logger.debug(
                f"  [Item {item_idx}] 生成完成: {stats.get('prompt_tokens', 0)} prompt tokens, "
                f"{stats.get('output_tokens', 0)} output tokens, "
                f"finish_reason={stats.get('finish_reason', 'n/a')}, "
                f"耗时:{elapsed_time:.2f}s"
            )

            self._maybe_print_sample_io(
                batch_idx, item_idx, truncated, orig_len, response, result
            )
            return result, response, stats

        stats["input_prompt"] = prompt
        self._maybe_print_sample_io(batch_idx, item_idx, truncated, orig_len, "", None)
        return None, "", stats

    async def analyze_batch(self, contents: List[str], batch_idx: int = 0) -> List[Optional[Dict]]:
        """异步批量分析 - 并发执行多个 analyze_single"""
        batch_size = len(contents)
        logger.info(f"[Batch {batch_idx} Start] 批大小: {batch_size}, 开始并发异步推理...")
        start_time = time.time()

        # 创建所有任务的协程
        tasks = []
        for i, content in enumerate(contents):
            request_id = f"batch_{batch_idx}_item_{i}"
            task = self.analyze_single(content, request_id, i, batch_idx)
            tasks.append(task)

        # 并发执行所有任务
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # 处理结果和异常
        processed_results = []
        all_stats = []
        success_count = 0
        fail_count = 0
        total_prompt_tokens = 0
        total_output_tokens = 0

        for i, result_tuple in enumerate(results):
            if isinstance(result_tuple, Exception):
                logger.error(f"  [Item {i+1}] 异常: {result_tuple}")
                processed_results.append(None)
                fail_count += 1
            else:
                # result_tuple 是 (解析结果, 原始响应, 统计信息)
                result, raw_response, stats = result_tuple
                all_stats.append(stats)

                # 累加token统计
                total_prompt_tokens += stats.get("prompt_tokens", 0)
                total_output_tokens += stats.get("output_tokens", 0)

                if result:
                    processed_results.append(result)
                    success_count += 1
                    stocks = len(result.get("stocks", []))
                    sectors = len(result.get("sectors", []))
                    logger.debug(f"  [Item {i+1}] 解析成功 - 股票:{stocks}, 板块:{sectors}")
                else:
                    processed_results.append(None)
                    fail_count += 1
                    logger.warning(f"  [Item {i+1}] 解析失败")
                    ro = raw_response
                    ro_lim = 2500
                    ro_show = ro if len(ro) <= ro_lim else (ro[:ro_lim] + f"... [原始输出截断，总长 {len(ro)} 字符]")
                    logger.debug(f"  [Item {i+1}] 原始输出:\n{ro_show}")
                    inp = stats.get("input_prompt")
                    if inp:
                        lim = self.fail_prompt_log_chars
                        if lim and len(inp) > lim:
                            in_show = inp[:lim] + f"\n... [输入 prompt 截断，总长 {len(inp)} 字符，可用 --fail-prompt-log-chars 0 输出全文]"
                        else:
                            in_show = inp
                        logger.warning(f"  [Item {i+1}] 本次请求送入模型的输入 prompt:\n{in_show}")

        inference_time = time.time() - start_time

        # 计算平均速度
        avg_time = inference_time / batch_size if batch_size > 0 else 0
        tokens_per_sec = total_output_tokens / inference_time if inference_time > 0 else 0

        logger.info(f"[Batch {batch_idx} Complete] 批大小:{batch_size}, 耗时:{inference_time:.2f}s, "
                   f"成功率:{success_count}/{batch_size}, 失败:{fail_count}")
        logger.info(f"[Batch {batch_idx} Stats] Prompt tokens:{total_prompt_tokens}, "
                   f"Output tokens:{total_output_tokens}, "
                   f"生成速度:{tokens_per_sec:.2f} tokens/s, 平均每条:{avg_time:.2f}s")

        return processed_results

    async def close(self):
        """清理资源"""
        if self.engine:
            # AsyncLLMEngine 有自己的清理逻辑
            pass


async def process_csv_file_async(
    analyzer: AsyncVLLMAnalyzer,
    csv_path: Path,
    output_dir: str,
    batch_size: int = 32
) -> Tuple[int, int]:
    """异步处理单个CSV文件"""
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
    total_batches = (total + batch_size - 1) // batch_size

    if total == 0:
        logger.warning(f"[File Warning] 无有效内容")
        return 0, 0

    logger.info(f"[File Info] 有效新闻: {total} 条")
    logger.info(f"[File Info] 批大小: {batch_size}, 预计批次: {total_batches}")

    all_rows = []
    total_inference_time = 0

    # 批量处理
    pbar = tqdm(total=total, desc="  进度", ncols=70)

    for batch_idx, start_idx in enumerate(range(0, total, batch_size)):
        end_idx = min(start_idx + batch_size, total)
        batch_df = valid_df.iloc[start_idx:end_idx]
        current_batch_size = len(batch_df)

        contents = batch_df['content'].tolist()
        news_data = [
            (
                row.get("id", start_idx + i),
                row.get("title", ""),
                row.get("publish_date", ""),
                str(row.get("publish_time", "") or "").strip(),
                str(row.get("content", "") or ""),
            )
            for i, (_, row) in enumerate(batch_df.iterrows())
        ]

        # vLLM 异步批量分析
        batch_start = time.time()
        try:
            results = await analyzer.analyze_batch(contents, batch_idx)
            batch_time = time.time() - batch_start
            total_inference_time += batch_time

            rows = flatten_results(results, news_data)
            all_rows.extend(rows)

            # 统计本批次
            success = sum(1 for r in results if r is not None)
            found_stocks = sum(len(r.get("stocks", [])) for r in results if r)
            found_sectors = sum(len(r.get("sectors", [])) for r in results if r)

            logger.debug(f"[Batch {batch_idx+1}/{total_batches}] 耗时:{batch_time:.2f}s, "
                        f"成功:{success}/{current_batch_size}, "
                        f"发现股票:{found_stocks}, 板块:{found_sectors}")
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

        leader_count = int(result_df["from_sector_leader"].sum()) if "from_sector_leader" in result_df.columns else 0

        logger.info(f"[File Complete] {csv_path.name}")
        logger.info(f"  总耗时: {file_total_time:.2f}s (推理: {total_inference_time:.2f}s)")
        logger.info(f"  处理速度: {total/file_total_time:.2f} 条/秒")
        logger.info(f"  发现关联: {len(result_df)} 条（均为带代码的股票行）")
        logger.info(f"    - 其中板块龙头补充: {leader_count}")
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
    print("财联社新闻A股分析工具 (vLLM + asyncio 异步版)")
    print("=" * 60)
    logger.info("[System] 启动分析工具")

    if not VLLM_AVAILABLE:
        logger.error("vLLM 未安装")
        print("=" * 60)
        print("错误: vLLM 未安装")
        print("=" * 60)
        print("\n请安装 vLLM:")
        print("  pip install vllm")
        print("\n注意: vLLM 需要特定版本的 PyTorch 和 CUDA")
        print("=" * 60)
        return

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    logger.info(f"[System] 输出目录: {args.output_dir}")

    # 创建异步 vLLM 分析器
    analyzer = AsyncVLLMAnalyzer(
        model_path=MODEL_PATH,
        moe_backend=args.moe_backend,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype=args.dtype,
        max_workers=args.max_workers,
        show_prompt=args.show_prompt,
        show_prompt_n=args.show_prompt_n,
        show_prompt_max_chars=args.show_prompt_max_chars,
        fail_prompt_log_chars=args.fail_prompt_log_chars,
        print_sample_io=args.print_sample_io,
    )

    # 异步加载模型
    await analyzer.load()

    # 获取CSV文件
    csv_files = sorted(Path(args.input_dir).glob(args.file_pattern))

    if args.max_files:
        csv_files = csv_files[:args.max_files]

    if not csv_files:
        print(f"未找到CSV文件: {args.input_dir}")
        await analyzer.close()
        return

    print(f"找到 {len(csv_files)} 个文件")
    print("-" * 60)

    # 统计
    total_records = 0
    total_news = 0

    # 处理文件
    for csv_file in csv_files:
        records, news = await process_csv_file_async(
            analyzer, csv_file, args.output_dir, args.batch_size
        )
        total_records += records
        total_news += news

    # 清理
    await analyzer.close()

    # 汇总
    total_time = time.time() - start_time
    logger.info("\n" + "=" * 60)
    logger.info("[Final Summary] 处理完成!")
    logger.info(f"  处理文件数: {len(csv_files)}")
    logger.info(f"  处理新闻数: {total_news}")
    logger.info(f"  发现关联记录: {total_records}")
    logger.info(f"  总耗时: {total_time:.2f}s")
    logger.info(f"  平均速度: {total_news/total_time:.2f} 条/秒" if total_news > 0 else "  平均速度: N/A")
    logger.info(f"  输出目录: {args.output_dir}/")
    logger.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description='使用vLLM+asyncio异步分析财联社新闻与A股关联'
    )
    parser.add_argument('--input-dir', default=DEFAULT_INPUT_DIR, help='输入CSV目录')
    parser.add_argument('--output-dir', default=DEFAULT_OUTPUT_DIR, help='输出目录')
    parser.add_argument('--batch-size', type=int, default=256,
                        help='vLLM批处理大小（默认32，可设置64-128）')
    parser.add_argument('--max-files', type=int, default=None, help='最大处理文件数')
    parser.add_argument('--file-pattern', default='*.csv', help='文件匹配模式')

    # vLLM 特有参数
    parser.add_argument('--dtype', default='bfloat16',
                        choices=['float16', 'bfloat16', 'float32'],
                        help='数据类型（默认bfloat16）')
    parser.add_argument('--tensor-parallel-size', type=int, default=4,
                        help='张量并行大小（多GPU时使用）')
    parser.add_argument('--gpu-memory-utilization', type=float, default=0.95,
                        help='GPU显存利用率（0-1，默认0.95）')
    parser.add_argument(
        '--moe-backend',
        default='auto',
        choices=[
            'auto', 'triton', 'deep_gemm', 'deep_gemm_mega_moe', 'cutlass',
            'flashinfer_trtllm', 'flashinfer_cutlass', 'flashinfer_cutedsl',
            'marlin', 'aiter', 'emulation',
        ],
        help='vLLM MoE 算子后端；默认 auto 在 SM12（如 RTX 5090）上自动选 triton，'
             '避免旧 nvcc 无法编译 FlashInfer 的 compute_120f',
    )

    # asyncio 参数
    parser.add_argument('--max-workers', type=int, default=4,
                        help='线程池最大工作线程数（默认4）')

    # 日志参数
    parser.add_argument('--log-level', default='DEBUG',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                        help='日志级别（默认INFO）')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='详细日志模式（等同于--log-level DEBUG）')

    parser.add_argument('--show-prompt', action='store_true',
                        help='将实际送入模型的 prompt 打印到终端（默认只打印第 1 条）')
    parser.add_argument('--show-prompt-n', type=int, default=1,
                        help='配合 --show-prompt：打印前 N 条请求的 prompt（默认 1）')
    parser.add_argument(
        '--show-prompt-chars',
        type=int,
        default=12000,
        dest='show_prompt_max_chars',
        help='每条 prompt 最多打印字符数，0 表示不截断（默认 12000）',
    )
    parser.add_argument(
        '--fail-prompt-log-chars',
        type=int,
        default=12000,
        dest='fail_prompt_log_chars',
        help='解析失败时打印输入 prompt 的最大字符数，0 表示不截断（默认 12000）',
    )

    parser.set_defaults(print_sample_io=True)
    parser.add_argument(
        '--no-print-sample-io',
        action='store_false',
        dest='print_sample_io',
        help='关闭「一条样例输入/输出」在 stdout 的打印（默认会打印一次）',
    )

    args = parser.parse_args()

    # 设置日志级别
    log_level = 'DEBUG' if args.verbose else args.log_level
    logging.getLogger().setLevel(getattr(logging, log_level))
    logger.info(f"[System] 日志级别设置为: {log_level}")

    # 运行异步主函数
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
