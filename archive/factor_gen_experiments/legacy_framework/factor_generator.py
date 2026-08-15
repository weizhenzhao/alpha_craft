#!/usr/bin/env python3
"""
因子 IC/ICIR 评估器。根据 alpha 因子值与未来收益率计算日均横截面 Spearman 相关系数（IC）及 ICIR。
支持加载 prompt 调用大模型按因子类型生成新因子。
供 factor_calculate_batch 等模块调用。
"""

import os
import re
import json
import argparse
import pandas as pd
import numpy as np


class ICEvaluator:
    """
    计算因子 IC（Information Coefficient）与 ICIR。
    - IC：每日横截面 Spearman 相关系数（alpha vs future_return）的均值
    - ICIR：mean_ic / std_ic，衡量 IC 的稳定性
    """

    def __init__(self, df: pd.DataFrame):
        """
        Args:
            df: 长表格式数据，需包含列 dt, 代码, future_return
        """
        self.df = df
        if 'future_return' not in df.columns:
            raise ValueError("df 需包含 future_return 列")

    def calculate_ic(self, alpha_values: pd.Series) -> tuple:
        """
        计算 alpha 因子与 future_return 的 IC 与 ICIR。

        Args:
            alpha_values: 与 df 行对齐的 alpha 因子值 Series（索引与 df.index 一致或可对齐）

        Returns:
            (ic_value, icir): 日均 IC 与 ICIR
        """
        if alpha_values is None or len(alpha_values) == 0:
            return np.nan, np.nan
        # 对齐：alpha_values 索引与 df 一致
        eval_df = self.df[['dt', '代码', 'future_return']].copy()
        eval_df['alpha'] = alpha_values.reindex(eval_df.index).values
        eval_df = eval_df.dropna(how='any')
        if len(eval_df) < 2:
            return np.nan, np.nan
        daily_ics = []
        for dt, g in eval_df.groupby('dt'):
            if len(g) < 2:
                continue
            ic = g['alpha'].corr(g['future_return'], method='spearman')
            if not (np.isnan(ic) or np.isinf(ic)):
                daily_ics.append(ic)
        if not daily_ics:
            return np.nan, np.nan
        mean_ic = float(np.mean(daily_ics))
        std_ic = float(np.std(daily_ics)) if len(daily_ics) > 1 else 0.0
        icir = (mean_ic / std_ic) if std_ic > 0 else (0.0 if daily_ics else np.nan)
        return mean_ic, icir


# ---------- 因子生成（大模型） ----------

FACTOR_CATEGORIES = [
    ('1', '动量/趋势追踪类'),
    ('2', '反转/均值回复类'),
    ('3', '波动率与风险类'),
    ('4', '成交量与资金流类'),
    ('5', '价格形态与几何关系类'),
    ('6', '统计套利与相关性类'),
    ('7', '复杂复合与多条件类'),
]


def load_prompt_and_parse_categories(prompt_path: str) -> tuple:
    """
    加载 prompt 文件并解析出各因子类别及其示例表达式。
    Returns:
        (header_text, categories_dict)
        - header_text: 规范说明等前置内容（含原始示例标题）
        - categories_dict: {category_id: {'name': str, 'examples': [str, ...]}}
    """
    with open(prompt_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # 找到「# 原始示例阿尔法」之前的内容作为 header
    idx = content.find('# 原始示例阿尔法')
    if idx < 0:
        header_text = content
        raw_examples = ''
    else:
        header_text = content[:idx].strip()
        raw_examples = content[idx:]

    categories = {}
    # 仅匹配行首的 (N) 类别名，避免匹配表达式内的 (2)、(3) 等
    cat_pattern = re.compile(r'^\((\d+)\)\s*([^\n]+?)\s*$', re.MULTILINE)
    matches = list(cat_pattern.finditer(raw_examples))
    for i, m in enumerate(matches):
        cat_id = m.group(1)
        cat_name = m.group(2).strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(raw_examples)
        block = raw_examples[start:end]
        examples = []
        for line in block.split('\n'):
            line = line.strip()
            if not line:
                continue
            # 匹配 1、expr 或 1. expr
            ex_m = re.match(r'^\d+[、．.]\s*(.+)$', line)
            if ex_m:
                examples.append(ex_m.group(1).strip())
        if examples:
            categories[cat_id] = {'name': cat_name, 'examples': examples}
    return header_text, categories


def build_generation_prompt(header: str, category_id: str, category_data: dict) -> str:
    """构建针对某因子类型的生成 prompt。"""
    lines = [
        header,
        '',
        '# 原始示例阿尔法（请基于以下进行改进，每次输出数量与该类别示例数量相同）：',
        '',
        f'({category_id}) {category_data["name"]}',
    ]
    for i, ex in enumerate(category_data['examples'], 1):
        lines.append(f'{i}、{ex}')
    lines.extend([
        '',
        '## 限制',
        '无需访问真实行情数据，我会提供足够信息供你决策。',
        '不得使用列表之外的特征或运算符。',
        '基于原始示例因子进行改进，输出数量与示例数量相同；改进后的表达式之间要有多样性；不必追求更复杂的表达式。',
        '',
        '请直接输出改进后的表达式，每行一个，格式为：序号、表达式',
        '例如：',
        '1、close-Delay(close,3)',
        '2、...',
    ])
    return '\n'.join(lines)


def call_llm(prompt: str, model: str = None, api_key: str = None, base_url: str = None) -> str:
    """
    调用大模型 API 生成因子。支持 OpenAI 兼容接口。
    环境变量：OPENAI_API_KEY, OPENAI_BASE_URL, OPENAI_MODEL
    """
    api_key = api_key or os.environ.get('OPENAI_API_KEY')
    base_url = base_url or os.environ.get('OPENAI_BASE_URL', 'https://api.openai.com/v1')
    model = model or os.environ.get('OPENAI_MODEL', 'gpt-4o-mini')

    if not api_key:
        raise ValueError('请设置 OPENAI_API_KEY 环境变量或传入 api_key')

    try:
        from openai import OpenAI
    except ImportError:
        import urllib.request
        import urllib.error
        body = json.dumps({
            'model': model,
            'messages': [{'role': 'user', 'content': prompt}],
            'temperature': 0.7,
        }).encode('utf-8')
        req = urllib.request.Request(
            f'{base_url.rstrip("/")}/chat/completions',
            data=body,
            headers={
                'Content-Type': 'application/json',
                'Authorization': f'Bearer {api_key}',
            },
            method='POST',
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode('utf-8'))
        return data['choices'][0]['message']['content']

    client = OpenAI(api_key=api_key, base_url=base_url)
    resp = client.chat.completions.create(
        model=model,
        messages=[{'role': 'user', 'content': prompt}],
        temperature=0.7,
    )
    return resp.choices[0].message.content or ''


def parse_llm_expressions(text: str) -> list:
    """从 LLM 输出中解析出因子表达式列表。"""
    exprs = []
    for line in text.split('\n'):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        m = re.match(r'^\d+[、．.]\s*(.+)$', line)
        if m:
            ex = m.group(1).strip()
            # 去除行尾注释
            if '#' in ex:
                ex = ex.split('#')[0].strip()
            # 与 factor_calculate_batch 一致：self.xxx -> xxx
            ex = re.sub(r'self\.(\w+)', r'\1', ex)
            exprs.append(ex)
        elif '=' in line and not line.startswith('='):
            part = line.split('#')[0].split('=')[0].strip()
            if re.match(r'^\d+[、．.]', part):
                ex = re.sub(r'^\d+[、．.]\s*', '', part)
                ex = re.sub(r'self\.(\w+)', r'\1', ex)
                exprs.append(ex)
    return exprs


def run_factor_generation(
    prompt_path: str,
    category_ids: list = None,
    model: str = None,
    api_key: str = None,
    base_url: str = None,
    output_file: str = None,
) -> list:
    """
    按因子类型调用大模型生成因子。
    category_ids: 要生成的类别 ID 列表，如 ['1','2']，None 表示全部
    """
    header, categories = load_prompt_and_parse_categories(prompt_path)
    if not categories:
        raise ValueError(f'无法从 {prompt_path} 解析出因子类别')

    ids = category_ids or list(categories.keys())
    all_expressions = []

    for cid in ids:
        if cid not in categories:
            print(f"  跳过未知类别: {cid}")
            continue
        cat = categories[cid]
        print(f"\n生成因子类型: ({cid}) {cat['name']} ({len(cat['examples'])} 个示例)")
        prompt = build_generation_prompt(header, cid, cat)
        try:
            resp = call_llm(prompt, model=model, api_key=api_key, base_url=base_url)
            exprs = parse_llm_expressions(resp)
            print(f"  解析到 {len(exprs)} 个表达式")
            for i, e in enumerate(exprs[:20], 1):
                print(f"    {i}. {e[:80]}{'...' if len(e) > 80 else ''}")
            if len(exprs) > 20:
                print(f"    ... 共 {len(exprs)} 个")
            all_expressions.extend([(cid, cat['name'], ex) for ex in exprs])
        except Exception as e:
            print(f"  调用失败: {e}")

    if output_file and all_expressions:
        with open(output_file, 'w', encoding='utf-8') as f:
            for cid, cname, ex in all_expressions:
                f.write(f"# ({cid}) {cname}\n")
                f.write(f"{ex}\n")
        print(f"\n已保存到: {output_file}")

    return all_expressions


def main():
    """主入口：IC 评估 或 大模型因子生成。"""
    parser = argparse.ArgumentParser(description='因子 IC/ICIR 评估 或 大模型因子生成')
    parser.add_argument('--generate', action='store_true', help='启用因子生成模式（加载 prompt 调用大模型）')
    parser.add_argument('--list-categories', action='store_true', help='列出 prompt 中的因子类型（不调用大模型）')
    parser.add_argument('--prompt', type=str, default=None, help='prompt 文件路径，默认 prompt.txt.bak')
    parser.add_argument('--category', type=str, default=None,
                        help='因子类型 ID，如 1,2,3 或 all；不指定则生成全部')
    parser.add_argument('--model', type=str, default=None, help='大模型名称，默认从 OPENAI_MODEL 读取')
    parser.add_argument('--output', type=str, default=None, help='生成因子输出文件路径')
    parser.add_argument('--cache-dir', type=str, default=None, help='factor_cache 目录（IC 评估用）')
    parser.add_argument('--alpha-col', type=str, default=None,
                        help='指定单个 alpha 列评估（如 alpha_0），不指定则评估融合因子')
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    if args.list_categories:
        prompt_path = args.prompt or os.path.join(base_dir, 'prompt.txt.bak')
        if not os.path.exists(prompt_path):
            print(f"未找到 prompt 文件: {prompt_path}")
            return 1
        _, categories = load_prompt_and_parse_categories(prompt_path)
        print("因子类型（--category 可指定 ID，如 --category 1,2,3）：")
        for cid, c in sorted(categories.items(), key=lambda x: int(x[0])):
            print(f"  {cid}: {c['name']} ({len(c['examples'])} 个示例)")
        return 0

    if args.generate:
        prompt_path = args.prompt or os.path.join(base_dir, 'prompt.txt.bak')
        if not os.path.exists(prompt_path):
            print(f"未找到 prompt 文件: {prompt_path}")
            return 1
        category_ids = None
        if args.category and args.category.lower() != 'all':
            category_ids = [x.strip() for x in args.category.split(',') if x.strip()]
        output_path = args.output or os.path.join(base_dir, 'generated_factors.txt')
        print("=" * 60)
        print("大模型因子生成")
        print("=" * 60)
        print(f"Prompt: {prompt_path}")
        run_factor_generation(
            prompt_path,
            category_ids=category_ids,
            model=args.model,
            output_file=output_path,
        )
        return 0

    # IC 评估模式
    cache_dir = args.cache_dir or os.path.join(base_dir, 'factor_cache')
    try:
        from factor_gen.factor_predict import _get_factor_values_path
    except ImportError:
        from factor_predict import _get_factor_values_path
    factor_path, fmt = _get_factor_values_path(cache_dir)
    if not os.path.exists(factor_path):
        print(f"未找到因子文件: {factor_path}")
        return 1

    print("=" * 60)
    print("因子 IC/ICIR 评估")
    print("=" * 60)
    print(f"\n加载: {factor_path} ({fmt})")
    if fmt == 'parquet':
        df = pd.read_parquet(factor_path)
    else:
        df = pd.read_csv(factor_path, encoding='utf-8-sig')
    df['dt'] = pd.to_datetime(df['dt'])

    if 'future_return' not in df.columns:
        print("错误: factor_values 需包含 future_return 列")
        return 1

    if args.alpha_col and args.alpha_col in df.columns:
        alpha_values = df[args.alpha_col]
        print(f"评估单因子: {args.alpha_col}")
    else:
        weights_path = os.path.join(cache_dir, 'linear_weights.json')
        scale_path = os.path.join(cache_dir, 'scaling_params.csv')
        if not os.path.exists(weights_path) or not os.path.exists(scale_path):
            print("评估融合因子需 linear_weights.json 与 scaling_params.csv")
            return 1
        with open(weights_path, 'r', encoding='utf-8') as f:
            params = json.load(f)
        scale_df = pd.read_csv(scale_path, encoding='utf-8-sig').set_index('column')
        alpha_cols = sorted([c for c in df.columns if c.startswith('alpha_') and c in scale_df.index],
                            key=lambda x: int(x.split('_')[1]) if '_' in x else 0)
        X = df[alpha_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
        mean_s = scale_df.loc[alpha_cols, 'mean']
        std_s = scale_df.loc[alpha_cols, 'std'].replace(0, 1).replace(np.nan, 1)
        X_scaled = (X - mean_s) / std_s
        coef = np.array(params['coef'][:len(alpha_cols)])
        alpha_values = pd.Series(X_scaled.values @ coef + params['intercept'], index=df.index)
        print("评估融合因子（线性回归加权）")

    evaluator = ICEvaluator(df)
    ic_value, icir = evaluator.calculate_ic(alpha_values)
    print(f"\nIC:  {ic_value:.6f}")
    print(f"ICIR: {icir:.6f}")
    print("=" * 60)
    return 0


if __name__ == '__main__':
    exit(main())
