# 财联社新闻A股关联分析工具

使用Qwen3.5-9B大模型分析财联社新闻与A股板块和股票的关联关系。

## 功能说明

1. **加载Qwen3.5-9B模型** - 使用bf16高精度，GPU并行推理
2. **读取CSV新闻数据** - 从`cls_csv`目录读取财联社新闻
3. **AI分析新闻内容** - 识别与A股相关的板块和具体股票
4. **JSON格式输出** - 返回结构化的分析结果
5. **CSV结果导出** - 提取股票名称和代码保存到新CSV

## 文件说明

| 文件 | 说明 |
|------|------|
| `analyze.py` | **本地版** - vLLM AsyncLLMEngine 真正异步版（需要本地GPU） |
| `analyze_api.py` | **API版** - 阿里云 DashScope API（无需本地GPU，需要API密钥） |
| `demo_analyze.py` | 演示脚本，处理4条示例新闻用于快速验证 |
| `demo_async.py` | 异步演示脚本，展示并发处理效果 |
| `test_model.py` | 模型测试脚本，验证模型加载和基本功能 |
| `requirements.txt` | 依赖包列表 |

## 安装依赖

```bash
pip install -r requirements.txt
```

## 安装 vLLM（本地版必需）

```bash
pip install vllm
```

## 安装 openai（API版必需）

```bash
pip install openai
```

## 使用方法

### 方案一：API版（推荐，无需本地GPU）

使用阿里云 DashScope API，无需本地加载大模型，只要有API密钥即可运行。

#### 1. 设置API密钥

```bash
# 方式1：环境变量
export DASHSCOPE_API_KEY=your_api_key_here

# 方式2：命令行参数（不推荐，会暴露在历史记录中）
python analyze_api.py --api-key your_api_key_here
```

#### 2. 运行分析

```bash
# 基础使用（默认使用 qwen-plus 模型）
python analyze_api.py

# 使用更强的 qwen-max 模型
python analyze_api.py --model qwen-max

# 调整并发数（默认10，API有QPS限制）
python analyze_api.py --max-concurrent 5

# 只处理前5个文件
python analyze_api.py --max-files 5

# 详细日志
python analyze_api.py -v
```

#### API版特点

- **无需GPU**：所有计算在云端完成
- **更快启动**：无需加载本地模型（本地版首次加载需几分钟）
- **按需付费**：根据token使用量计费
- **自动限流**：内置信号量控制并发，避免触发API限流

### 方案二：本地版（需要GPU）

使用本地 vLLM 加载 Qwen3.5-9B 模型，适合有高性能GPU的环境。

#### 1. 快速演示（推荐首次使用）

处理4条示例新闻，快速验证模型效果：

```bash
python demo_analyze.py
```

### 2. 批量处理CSV文件（主功能）

处理`cls_csv`目录下的所有CSV文件：

```bash
python analyze.py
```

#### 本地版高级用法

```bash
# 只处理前5个文件
python analyze.py --max-files 5

# 指定输入/输出目录
python analyze.py --input-dir cls_csv --output-dir results

# 调整批处理大小（默认32）
python analyze.py --batch-size 64

# 调整线程数（默认4）
python analyze.py --max-workers 8

# 只处理特定日期的文件
python analyze.py --file-pattern "*2025-01-*.csv"

# 打印实际送入模型的 prompt（调试用，默认只打印第 1 条）
python analyze.py --show-prompt

# 打印前 3 条、全文不截断
python analyze.py --show-prompt --show-prompt-n 3 --show-prompt-chars 0

# 解析失败时顺带打印「本次请求的输入 prompt」（默认最多 12000 字符）
python analyze.py --fail-prompt-log-chars 8000

# 失败时打印完整 prompt（可能很长）
python analyze.py --fail-prompt-log-chars 0
```

### 3. 显存不足时的选择

如果显存不足（<24GB），可以使用4bit量化版本（需要额外安装bitsandbytes）：

```bash
# 暂未提供，如需使用请参考 analyze.py 修改 dtype 参数
```

## 输出格式

### JSON分析结果结构

```json
{
  "sectors": [
    {
      "name": "新能源汽车",
      "impact": "positive",
      "confidence": 0.9,
      "reason": "比亚迪销量大增利好整个板块"
    }
  ],
  "stocks": [
    {
      "name": "比亚迪",
      "code": "002594.SZ",
      "impact": "positive",
      "confidence": 0.95,
      "reason": "公司销量突破300万辆，业绩超预期"
    }
  ],
  "summary": "比亚迪销量大增利好新能源汽车板块"
}
```

### CSV输出字段

生成的CSV文件包含以下字段：

| 字段 | 说明 |
|------|------|
| `news_id` | 新闻ID |
| `title` | 新闻标题 |
| `publish_date` | 发布日期 |
| `type` | 类型：stock(股票) / sector(板块) |
| `name` | 股票/板块名称 |
| `code` | 股票代码（如002594.SZ） |
| `sector` | 所属板块 |
| `impact` | 影响：positive(利好)/negative(利空)/neutral(中性) |
| `confidence` | 置信度(0-1) |
| `reason` | 影响原因 |
| `summary` | 整体分析摘要 |

## 性能说明

| GPU | 批大小 | 预计处理时间(200条新闻) | GPU利用率 |
|-----|-------|----------------------|----------|
| RTX 4090 (24GB) | 32 | 5-8分钟 | ~95% |
| A100 (80GB) | 64 | 3-5分钟 | ~95% |

- **模型大小**: Qwen3.5-9B (~18GB bf16)
- **显存需求**: ~20-24GB
- **处理速度**: vLLM 提供最高吞吐量

## 参数调优

### 批处理大小

```bash
# RTX 4090 (24GB)
python analyze.py --batch-size 32

# A100 (80GB)
python analyze.py --batch-size 64
```

### 线程数

```bash
# 根据CPU核心数调整
python analyze.py --max-workers 4
```

### vLLM 日志级别

vLLM 的日志级别通过环境变量设置：

```bash
# 设置 vLLM 日志级别为 DEBUG（最详细）
export VLLM_LOGGING_LEVEL=DEBUG
python analyze.py

# 或者一次性设置
VLLM_LOGGING_LEVEL=INFO python analyze.py

# 日志级别选项：DEBUG, INFO, WARNING, ERROR
```

日志级别说明：
- `DEBUG`: 显示详细的请求信息、提示词输入、token IDs等
- `INFO`: 显示请求ID、参数、LoRA请求等（默认）
- `WARNING`: 只显示警告信息
- `ERROR`: 只显示错误信息

## 常见问题

### 1. vLLM 安装失败

vLLM 需要特定版本的 PyTorch 和 CUDA。如果安装失败：

```bash
# 查看 vLLM 官方安装指南
# https://docs.vllm.ai/en/latest/getting_started/installation.html
```

### 2. CUDA out of memory

如果显存不足，可以减小批处理大小：

```bash
python analyze.py --batch-size 16
```

### 3. 处理速度太慢

- 确认使用GPU（vLLM 会自动检测）
- 增大批处理大小
- 检查GPU利用率（nvidia-smi）

## 示例输出

```
==================================================
财联社新闻A股分析工具 (vLLM + asyncio 异步版)
==================================================

使用 vLLM + asyncio 异步加载模型...
  路径: /root/autodl-tmp/models/Qwen/Qwen3.5-9B
  数据类型: bfloat16
  GPU利用率: 0.95
  张量并行: 1
  线程池大小: 4
✓ vLLM 异步模型加载完成！

找到 10 个文件
--------------------------------------------------

处理: cls_telegraph_2025-01-01.csv
  - 共 186 条新闻待分析
  - vLLM异步批处理大小: 32
  进度: 100%|████████████████████| 186/186 [01:23<00:00]
  ✓ 完成: 45 条关联
    - 股票: 28, 板块: 17
```

## 作者

自动生成于 2026-05-02
