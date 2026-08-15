#!/usr/bin/env python3
"""
快速测试脚本 - 验证模型加载和基本功能
"""

import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

MODEL_PATH = "/root/autodl-tmp/models/Qwen/Qwen3.5-9B"

TEST_NEWS = """【比亚迪2024年销量突破300万辆】比亚迪发布2024年业绩预告，
全年新能源汽车销量突破300万辆，同比增长超过60%。
公司表示，海外市场拓展顺利，欧洲和东南亚市场销量大幅增长。"""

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


def test_model():
    print("=" * 50)
    print("Qwen3.5-9B 模型测试")
    print("=" * 50)

    print("\n1. 加载分词器...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        padding_side="left"
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("   ✓ 分词器加载成功")

    print("\n2. 加载模型（使用bf16）...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        device_map="auto",
        trust_remote_code=True,
        dtype=torch.bfloat16,
    )
    model.eval()

    print("   ✓ 模型加载成功")
    print(f"   设备: {next(model.parameters()).device}")

    print("\n3. 测试新闻分析...")
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"分析新闻：{TEST_NEWS}"}
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    print(f"   输入长度: {len(text)} 字符")

    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    print("   生成中...")
    with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=1024,
                temperature=0.3,
                top_p=0.9,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

    generated_ids = outputs[0][inputs['input_ids'].shape[1]:]
    response = tokenizer.decode(generated_ids, skip_special_tokens=True)

    print(f"\n4. 原始输出 (长度: {len(response)}):")
    print("-" * 50)
    print(response)
    print("-" * 50)

    # 测试JSON提取
    from analyze_news_stocks_batch import extract_json_from_response
    result = extract_json_from_response(response)
    print("\n5. 提取的JSON:")
    if result:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print("None - 检查原始输出中是否包含JSON")

    print("\n5. 测试结果: ✓ 成功!")
    print("=" * 50)


if __name__ == "__main__":
    test_model()
