#!/usr/bin/env python3
"""
解析 factor_cache_news_xgb 中 XGBoost 模型的分裂规则并导出可读报告。

说明：分裂阈值作用在「训练时送入 XGB 的尺度」上（按日横截面 z-score + 指数残差b1 全样本 z-score），
不是原始财报/行情单位。规则用于理解模型逻辑，不能直接把阈值当作「净利润>X 万元」。

用法:
  python3 -m factor_gen.explain_xgb_news_trees
  python3 -m factor_gen.explain_xgb_news_trees --cache-dir factor_cache_news_xgb --max-trees 10
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from html import escape

import pandas as pd

try:
    import xgboost as xgb
except ImportError as e:
    raise ImportError('请安装 xgboost: pip install xgboost') from e

FACTOR_CACHE_NEWS_XGB = 'factor_cache_news_xgb'


def load_name_map(cache_dir: str) -> dict[str, str]:
    path = os.path.join(cache_dir, 'alpha_expressions.json')
    with open(path, 'r', encoding='utf-8') as f:
        exprs = json.load(f)
    return {f"alpha_{e['alpha_idx']}": e['expression'] for e in exprs}


def load_booster(cache_dir: str):
    meta_path = os.path.join(cache_dir, 'xgb_model_meta.json')
    model_path = os.path.join(cache_dir, 'xgb_model.json')
    with open(meta_path, 'r', encoding='utf-8') as f:
        meta = json.load(f)
    model = xgb.XGBRegressor()
    model.load_model(model_path)
    booster = model.get_booster()
    if booster.feature_names is None:
        booster.feature_names = meta['feature_columns']
    return booster, meta


def _fmt_threshold(v: float) -> str:
    if abs(v) >= 100:
        return f'{v:.4g}'
    return f'{v:.6f}'


def extract_tree_paths(
    trees_df: pd.DataFrame,
    tree_id: int,
    name_map: dict[str, str],
) -> list[dict]:
    """枚举一棵树从根到叶的所有规则路径。"""
    sub = trees_df[trees_df['Tree'] == tree_id].copy()
    if sub.empty:
        return []

    by_id = {row['ID']: row for _, row in sub.iterrows()}

    def node_label(nid: str) -> str:
        row = by_id[nid]
        if row['Feature'] == 'Leaf':
            gain = float(row['Gain'])
            cover = float(row['Cover'])
            return f'Leaf → 修正≈{gain:+.6f} (cover={cover:.0f})'
        feat = str(row['Feature'])
        expr = name_map.get(feat, feat)
        thr = float(row['Split'])
        return f'{expr} ≤ {_fmt_threshold(thr)}'

    paths: list[dict] = []

    def dfs(nid: str, conds: list[str]) -> None:
        row = by_id[nid]
        if row['Feature'] == 'Leaf':
            paths.append({
                'tree': tree_id,
                'depth': len(conds),
                'conditions': conds.copy(),
                'leaf_gain': float(row['Gain']),
                'cover': float(row['Cover']),
                'rule': ' AND '.join(conds) if conds else '(root leaf)',
            })
            return
        yes_id = str(row['Yes'])
        no_id = str(row['No'])
        base = node_label(nid)
        # Yes 分支：条件成立（≤ threshold）
        dfs(yes_id, conds + [base])
        # No 分支：条件不成立（> threshold）
        feat = str(row['Feature'])
        expr = name_map.get(feat, feat)
        thr = float(row['Split'])
        dfs(no_id, conds + [f'{expr} > {_fmt_threshold(thr)}'])

    root_id = f'{tree_id}-0'
    if root_id not in by_id:
        root_id = sub.iloc[0]['ID']
    dfs(root_id, [])
    return paths


def build_split_summary(trees_df: pd.DataFrame, name_map: dict[str, str]) -> pd.DataFrame:
    splits = trees_df[trees_df['Feature'] != 'Leaf'].copy()
    splits['expression'] = splits['Feature'].map(lambda f: name_map.get(f, f))
    agg = (
        splits.groupby(['Feature', 'expression'], as_index=False)
        .agg(
            n_splits=('Gain', 'count'),
            total_gain=('Gain', 'sum'),
            mean_gain=('Gain', 'mean'),
            mean_cover=('Cover', 'mean'),
            threshold_min=('Split', 'min'),
            threshold_max=('Split', 'max'),
        )
        .sort_values('total_gain', ascending=False)
    )
    return agg


def build_path_pair_stats(all_paths: list[dict], top_n: int = 30) -> pd.DataFrame:
    """统计同一路径上成对出现的条件（交互雏形）。"""
    counter: Counter[tuple[str, str]] = Counter()
    for p in all_paths:
        conds = [c.split(' ≤ ')[0].split(' > ')[0] for c in p['conditions']]
        conds = sorted(set(conds))
        for i in range(len(conds)):
            for j in range(i + 1, len(conds)):
                counter[(conds[i], conds[j])] += 1
    rows = [
        {'feature_a': a, 'feature_b': b, 'n_paths': n}
        for (a, b), n in counter.most_common(top_n)
    ]
    return pd.DataFrame(rows)


def write_text_report(
    out_path: str,
    meta: dict,
    split_summary: pd.DataFrame,
    all_paths: list[dict],
    max_trees: int,
) -> None:
    lines = [
        '新闻情感 XGBoost 树规则摘要',
        '=' * 60,
        f"树数量: {meta.get('xgb_params', {}).get('n_estimators', '?')} "
        f"(best_iter={meta.get('xgb_params', {}).get('best_iteration', '?')})",
        f"max_depth: {meta.get('xgb_params', {}).get('max_depth', '?')}, "
        f"lr: {meta.get('xgb_params', {}).get('learning_rate', '?')}",
        '',
        '【重要】阈值在标准化后的特征空间，不是原始单位（万元、% 等）。',
        '「A ≤ t」表示进入左子树；「A > t」表示进入右子树。',
        '',
        '--- 分裂增益 Top20（全树累计）---',
    ]
    for _, r in split_summary.head(20).iterrows():
        lines.append(
            f"  {r['expression']}: splits={int(r['n_splits'])}, "
            f"total_gain={r['total_gain']:.4f}, "
            f"thr∈[{r['threshold_min']:.4g}, {r['threshold_max']:.4g}]"
        )
    lines.append('')
    lines.append(f'--- 前 {max_trees} 棵树的全部路径（根→叶）---')
    for tid in range(max_trees):
        tree_paths = [p for p in all_paths if p['tree'] == tid]
        if not tree_paths:
            continue
        lines.append(f'\n## Tree {tid}')
        for i, p in enumerate(tree_paths, 1):
            lines.append(f"  [{i}] cover={p['cover']:.0f}, leaf_gain={p['leaf_gain']:+.6f}")
            lines.append(f"      IF {p['rule']}")
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


def write_html_report(
    out_path: str,
    meta: dict,
    split_summary: pd.DataFrame,
    all_paths: list[dict],
    pair_stats: pd.DataFrame,
    max_trees: int,
) -> None:
    xp = meta.get('xgb_params', {})
    parts = [
        '<!DOCTYPE html><html><head><meta charset="utf-8">',
        '<title>新闻 XGB 树规则</title>',
        '<style>',
        'body{font-family:system-ui,sans-serif;margin:24px;max-width:1100px}',
        'table{border-collapse:collapse;width:100%;margin:12px 0}',
        'th,td{border:1px solid #ddd;padding:8px;text-align:left}',
        'th{background:#f5f5f5}',
        '.tree{margin:16px 0;padding:12px;background:#fafafa;border-radius:8px}',
        '.path{font-family:monospace;font-size:13px;margin:6px 0}',
        '.warn{color:#a63}',
        '</style></head><body>',
        '<h1>新闻情感 XGBoost — 树分裂规则</h1>',
        f'<p class="warn"><b>注意：</b>阈值在<strong>标准化后</strong>的特征上（按日 z-score 等），'
        '不能解读为「净利润 &gt; 某万元」。用于理解模型在用什么维度切样本。</p>',
        '<h2>模型配置</h2><ul>',
        f"<li>树数: {xp.get('n_estimators', '?')}，best_iteration: {xp.get('best_iteration', '?')}</li>",
        f"<li>max_depth: {xp.get('max_depth')}，learning_rate: {xp.get('learning_rate')}</li>",
        f"<li>reg_lambda: {xp.get('reg_lambda')}，min_child_weight: {xp.get('min_child_weight')}</li>",
        '</ul>',
        '<h2>分裂特征汇总（按 total_gain）</h2>',
        split_summary.head(25).to_html(index=False, float_format='%.4f'),
        '<h2>路径上常共现的特征对（交互参考）</h2>',
        pair_stats.head(20).to_html(index=False),
        f'<h2>单棵树路径（前 {max_trees} 棵）</h2>',
    ]
    for tid in range(max_trees):
        tree_paths = [p for p in all_paths if p['tree'] == tid]
        if not tree_paths:
            continue
        parts.append(f'<div class="tree"><h3>Tree {tid}</h3>')
        for p in tree_paths:
            rule = escape(p['rule'])
            parts.append(
                f'<div class="path">cover={p["cover"]:.0f} · leafΔ={p["leaf_gain"]:+.6f}<br>'
                f'<b>IF</b> {rule}</div>'
            )
        parts.append('</div>')
    parts.append('</body></html>')
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(''.join(parts))


def try_plot_trees(booster, cache_dir: str, name_map: dict[str, str], max_trees: int) -> None:
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from xgboost import plot_tree
    except ImportError:
        print('  跳过 PNG：未安装 matplotlib')
        return

    out_dir = os.path.join(cache_dir, 'xgb_tree_plots')
    os.makedirs(out_dir, exist_ok=True)
    n = min(max_trees, booster.num_boosted_rounds())
    try:
        for i in range(n):
            fig, ax = plt.subplots(figsize=(20, 10))
            plot_tree(booster, num_trees=i, ax=ax)
            ax.set_title(f'Tree {i} (scaled features)')
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, f'tree_{i:02d}.png'), dpi=120)
            plt.close(fig)
        print(f'  树图 PNG: {out_dir}/tree_00.png … tree_{n - 1:02d}.png')
    except ImportError as e:
        print(f'  跳过 PNG：{e}')


def main() -> None:
    parser = argparse.ArgumentParser(description='解析新闻 XGB 树规则')
    parser.add_argument('--cache-dir', type=str, default=None)
    parser.add_argument('--max-trees', type=int, default=5, help='导出前 N 棵树的完整路径')
    parser.add_argument('--no-png', action='store_true', help='不生成 matplotlib 树图')
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cache_dir = args.cache_dir or os.path.join(base_dir, FACTOR_CACHE_NEWS_XGB)

    print('=' * 60)
    print('解析 XGB 树规则')
    print('=' * 60)
    print(f'  缓存: {cache_dir}')

    name_map = load_name_map(cache_dir)
    booster, meta = load_booster(cache_dir)
    trees_df = booster.trees_to_dataframe()

    split_summary = build_split_summary(trees_df, name_map)
    split_path = os.path.join(cache_dir, 'xgb_tree_split_summary.csv')
    split_summary.to_csv(split_path, index=False, encoding='utf-8-sig')

    n_trees = booster.num_boosted_rounds()
    all_paths: list[dict] = []
    for tid in range(n_trees):
        all_paths.extend(extract_tree_paths(trees_df, tid, name_map))
    paths_rows = [
        {
            'tree': p['tree'],
            'depth': p['depth'],
            'leaf_gain': p['leaf_gain'],
            'cover': p['cover'],
            'rule': p['rule'],
        }
        for p in all_paths
    ]
    paths_df = pd.DataFrame(paths_rows)
    paths_path = os.path.join(cache_dir, 'xgb_tree_paths.csv')
    paths_df.to_csv(paths_path, index=False, encoding='utf-8-sig')

    pair_stats = build_path_pair_stats(all_paths)
    pair_path = os.path.join(cache_dir, 'xgb_tree_pair_stats.csv')
    pair_stats.to_csv(pair_path, index=False, encoding='utf-8-sig')

    txt_path = os.path.join(cache_dir, 'xgb_tree_rules.txt')
    write_text_report(txt_path, meta, split_summary, all_paths, args.max_trees)

    html_path = os.path.join(cache_dir, 'xgb_tree_rules.html')
    write_html_report(html_path, meta, split_summary, all_paths, pair_stats, args.max_trees)

    if not args.no_png:
        try_plot_trees(booster, cache_dir, name_map, args.max_trees)

    # 示例：含 净利润 + alpha205 的路径
    examples = [
        p for p in all_paths
        if any('净利润' in c for c in p['conditions'])
        and any('alpha205' in c for c in p['conditions'])
    ]
    print('\n含「净利润」且「alpha205」的路径数:', len(examples))
    for p in examples[:5]:
        print(f"  Tree {p['tree']}: {p['rule'][:120]}…")

    print('\n已生成:')
    print(f'  {split_path}')
    print(f'  {paths_path}')
    print(f'  {pair_path}')
    print(f'  {txt_path}')
    print(f'  {html_path}')
    print('=' * 60)


if __name__ == '__main__':
    main()
