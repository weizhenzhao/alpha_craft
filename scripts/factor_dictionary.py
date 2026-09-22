#!/usr/bin/env python3
"""合成因子中文字典: 语义分类 × 行为统计 × IC 衰减 × 模型权重。

输入:
  factor_gen/build_factor_category_map.py ALPHA_CATEGORY (语义)
  data/factor_descriptions.json              (中文现象描述)
  data/factor_portrait_csi300_full125.csv    (行为簇/风格暴露/冗余)
  data/batch_ic_eval_csi300.csv              (多视野 IC 衰减)
  factor_cache_csi300/linear_alpha_weights.csv (生产模型权重)

输出:
  data/factor_dictionary_csi300.csv  机读字典
  docs/factor_dictionary_csi300.md   按行为簇分组的中文说明书
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

CAT_CN = {
    "momentum": "动量/趋势",
    "mean_reversion": "均值回归/超跌反转",
    "volatility": "波动/振幅",
    "volume_price": "量价关系",
    "liquidity": "流动性/换手",
    "fundamental": "基本面/规模/估值",
    "other": "其他复合",
    "aux": "辅助特征",
}

# 簇标签的语义众数 → 现象一句话
CLUSTER_PHENOMENON = {
    "mean_reversion": "价格偏离短期锚(均价/均线)后的回拉力——跌多的票短期要弹",
    "momentum": "趋势延续性——近期强的票继续强",
    "volatility": "波动结构——高波动/振幅异常的票风险补偿与拥挤度",
    "volume_price": "量价配合结构——放量滞涨/缩量下跌等主力行为痕迹",
    "liquidity": "流动性与换手水平——筹码活跃度",
    "fundamental": "规模/估值/盈利等风格暴露",
    "other": "复合公式, 行为需看统计",
    "aux": "辅助特征(风格/基本面)",
}


def decay_shape(row) -> str:
    ic1, ic20 = row.get("ic1"), row.get("ic20")
    if pd.isna(ic1) or pd.isna(ic20):
        return "数据不足"
    t = row.get("diff20_1_t", np.nan)
    if ic1 > 0 and ic20 < 0:
        return "短线情绪(短多长空)"
    if ic1 < 0 and ic20 > 0:
        return "长线反转(短空长多)"
    if ic1 > 0 and ic20 > 0:
        if not pd.isna(t) and t < -2:
            return "衰减偏快"
        return ic20 > ic1 * 0.5 and "信号持久" or "衰减偏快"
    return "反向使用"


def build_html(df: pd.DataFrame, cluster_info: dict, out: Path) -> None:
    """自包含交互式 HTML: 侧边栏大类导航 + 单类视图 + 搜索筛选。"""
    rows_json = json.dumps(df.to_dict(orient="records"), ensure_ascii=False, default=str)

    tmpl = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>CSI300 因子字典</title>
<style>
  :root {
    --ink: #16324f;          /* 侧栏深蓝墨 */
    --ink-2: #1d3d5e;
    --paper: #f7f5f1;        /* 暖纸色背景 */
    --card: #ffffff;
    --line: #e6e2da;         /* 暖色分隔线 */
    --text: #2b2b2b;
    --muted: #8a8578;
    --accent: #b8860b;       /* 金铜色点缀 */
    --accent-ink: #96690a;
    --pos: #1e7a4f;          /* 深翡翠绿 */
    --neg: #b3372c;          /* 砖红 */
    --warn: #a06010;
    --mono: "SF Mono", "Cascadia Code", Menlo, Consolas, "PingFang SC", monospace;
    --sans: -apple-system, "PingFang SC", "Hiragino Sans GB", "Source Han Sans SC", "Microsoft YaHei", sans-serif;
    --serif: "Songti SC", "Noto Serif SC", "Source Han Serif SC", Georgia, serif;
  }
  * { box-sizing: border-box; margin: 0; }
  body { font-family: var(--sans); background: var(--paper); color: var(--text);
         font-size: 14px; -webkit-font-smoothing: antialiased; }

  /* ---- 侧栏（深色） ---- */
  aside { background: linear-gradient(175deg, var(--ink) 0%, var(--ink-2) 100%);
          color: #e8e4da; width: 264px; padding: 28px 22px; position: fixed;
          top: 0; bottom: 0; left: 0; overflow-y: auto; }
  aside h1 { font-family: var(--serif); font-size: 24px; font-weight: 700; color: #fff;
             letter-spacing: 1px; line-height: 1.3; }
  aside .tagline { font-size: 11.5px; color: #9db1c4; margin: 6px 0 20px; line-height: 1.6; }
  .search { width: 100%; padding: 9px 13px; border: 1px solid rgba(255,255,255,.14);
            border-radius: 8px; font-size: 13px; margin-bottom: 18px;
            background: rgba(255,255,255,.07); color: #fff; font-family: var(--sans); }
  .search::placeholder { color: #7e93a8; }
  .search:focus { outline: none; border-color: var(--accent);
                  background: rgba(255,255,255,.11); }
  nav .divider { font-size: 10.5px; color: #7e93a8; padding: 14px 10px 6px;
                 letter-spacing: 2px; }
  nav button { display: flex; justify-content: space-between; align-items: center;
    width: 100%; text-align: left; padding: 8px 11px; border: none; background: none;
    border-radius: 7px; font-size: 13.5px; cursor: pointer; color: #cdd8e3;
    font-family: var(--sans); transition: background .12s; }
  nav button:hover { background: rgba(255,255,255,.08); color: #fff; }
  nav button.active { background: rgba(184,134,11,.22); color: #f3d68b; font-weight: 600; }
  nav button .cnt { font-size: 10.5px; color: #7e93a8; background: rgba(255,255,255,.08);
                    padding: 1px 7px; border-radius: 999px; font-family: var(--mono);
                    font-variant-numeric: tabular-nums; }
  .legend { margin-top: 22px; padding: 13px 14px; background: rgba(255,255,255,.05);
            border: 1px solid rgba(255,255,255,.09); border-radius: 9px; font-size: 11.5px;
            color: #9db1c4; line-height: 2; }
  .legend .tag { margin-left: 0; margin-right: 6px; }
  .kpis { display: flex; gap: 5px; flex-wrap: wrap; margin-top: 20px; }
  .kpi { font-size: 11px; color: #9db1c4; background: rgba(255,255,255,.06);
         padding: 3px 10px; border-radius: 999px; white-space: nowrap;
         font-variant-numeric: tabular-nums; }
  .kpi b { color: #f3d68b; font-family: var(--mono); font-weight: 600; }

  /* ---- 主区（暖白） ---- */
  main { margin-left: 264px; padding: 34px 40px 60px; max-width: 1500px; }
  .major-title { margin-bottom: 6px; }
  .major-title h2 { font-family: var(--serif); font-size: 27px; font-weight: 700;
                    color: var(--ink); letter-spacing: .5px; display: inline; }
  .major-title .desc { color: var(--muted); font-size: 13px; margin-left: 12px; }
  .rule { height: 2px; background: linear-gradient(90deg, var(--accent) 0 56px, var(--line) 56px 100%);
          margin: 10px 0 16px; border: none; }
  .filters { display: flex; gap: 8px; margin: 0 0 18px; flex-wrap: wrap; }
  .filters select { padding: 6px 11px; border: 1px solid var(--line); border-radius: 7px;
                    font-size: 12.5px; background: var(--card); color: var(--text);
                    font-family: var(--sans); box-shadow: 0 1px 2px rgba(43,36,20,.04); }

  /* ---- 组卡片: 每组一个识别色(--gc), 组头/表头/左边条同色系 ---- */
  .group-card { background: color-mix(in srgb, var(--gc) 3%, #ffffff);
                border: 1px solid color-mix(in srgb, var(--gc) 22%, var(--line));
                border-left: 4px solid var(--gc);
                border-radius: 10px; margin-bottom: 16px; overflow: hidden;
                box-shadow: 0 1px 3px rgba(43,36,20,.05), 0 4px 14px rgba(43,36,20,.03); }
  .group-head { padding: 11px 18px; border-bottom: 1px solid color-mix(in srgb, var(--gc) 20%, var(--line));
                background: color-mix(in srgb, var(--gc) 9%, #ffffff);
                display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .group-head .gname { font-weight: 650; font-size: 14px; color: var(--gc);
                       font-family: var(--serif); letter-spacing: .3px; }
  .group-head .gnote { color: var(--warn); font-size: 12px; }
  .group-head .gmeta { color: var(--muted); font-size: 11.5px; margin-left: auto;
                       font-variant-numeric: tabular-nums; }

  /* ---- 表格 ---- */
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th { text-align: left; padding: 9px 16px; background: var(--gc, #4a5568); color: #fff;
       font-size: 11px; font-weight: 600; letter-spacing: 1px;
       border-bottom: 2px solid color-mix(in srgb, var(--gc, #4a5568) 70%, #000);
       white-space: nowrap; }
  th.num { text-align: right; }
  td { padding: 10px 16px; border-bottom: 1px solid color-mix(in srgb, var(--gc, #999) 8%, #f0ede6); vertical-align: top; }
  tbody tr:nth-child(even) td { background: color-mix(in srgb, var(--gc, #999) 2.5%, #ffffff); }
  tbody tr:hover td { background: color-mix(in srgb, var(--gc, #999) 7%, #ffffff); }
  tr:last-child td { border-bottom: none; }
  td.desc { line-height: 1.6; min-width: 300px; color: #3d3a33; }
  .d-f { color: var(--muted); font-size: 12.5px; }
  .d-n { color: var(--text); font-weight: 650; font-size: 13px; }
  td.factor { white-space: nowrap; }
  .alpha { font-weight: 600; font-family: var(--mono); font-size: 13px; color: var(--ink);
           letter-spacing: .2px; }
  .cl { color: var(--muted); font-size: 10.5px; font-family: var(--mono); margin-top: 2px; }
  td.num, .num { font-family: var(--mono); font-variant-numeric: tabular-nums;
                 text-align: right; white-space: nowrap; font-size: 12.5px; }
  .pos { color: var(--pos); } .neg { color: var(--neg); }
  .shape { white-space: nowrap; font-size: 12px; color: #5d5849; }
  .shape.good { color: var(--pos); font-weight: 600; }
  .shape.bad { color: var(--neg); font-weight: 600; }

  .tag { display: inline-block; font-size: 10px; padding: 1.5px 8px; border-radius: 999px;
         margin-left: 7px; white-space: nowrap; vertical-align: 1px; letter-spacing: .3px; }
  .tag.clone { background: #fdf3e3; color: var(--warn); border: 1px solid #ecd9b4; }
  .tag.redund { background: #eef2f7; color: var(--ink); border: 1px solid #d5dde8; }
  .tag.mis { background: #faeded; color: var(--neg); border: 1px solid #ecd0cd; }

  .empty { text-align: center; color: var(--muted); padding: 70px 0; font-size: 14px; }
  .wcard { background: var(--card); border: 1px solid var(--line); border-radius: 10px;
           overflow: hidden; box-shadow: 0 1px 3px rgba(43,36,20,.05); }
  @media (max-width: 1100px) {
    aside { position: static; width: 100%; }
    main { margin-left: 0; padding: 20px; }
  }
</style>
</head>
<body>
<aside>
  <h1>CSI300<br>因子字典</h1>
  <div class="tagline">语义 × 行为 × 衰减<br>三重交叉验证的因子画像</div>
  <input class="search" id="q" type="search" placeholder="搜索因子 / 描述 / 风格…">
  <nav id="nav"></nav>
  <div class="legend">
    <span class="tag clone">风格克隆</span> 风格马甲 · 非独立alpha<br>
    <span class="tag redund">冗余 ×n</span> 与 n 个因子高相关<br>
    <span class="tag mis">名不副实</span> 公式语义 ≠ 实际行为<br>
    IC 正绿负红 · 短多长空标红
  </div>
  <div class="kpis" id="kpis"></div>
</aside>
<main id="main"></main>

<script>
const ROWS = __ROWS__;
const $ = s => document.querySelector(s);
const esc = s => s == null ? '' : String(s);
const MAJOR_ORDER = ['均值回归/超跌反转','动量/趋势','量价关系','波动/振幅','流动性/换手','基本面/规模/估值'];
const MAJOR_DESC = {
  '均值回归/超跌反转': '价格偏离锚之后的回拉——跌多了要弹',
  '动量/趋势': '趋势惯性——A 股中期动量多为反指',
  '量价关系': '量价配合——放量滞涨/缩量下跌等主力痕迹',
  '波动/振幅': '波动结构——风险补偿与拥挤度',
  '流动性/换手': '成交活跃度——筹码热度',
  '基本面/规模/估值': '规模/估值/盈利风格暴露',
};
const STYLE_NOTE = {
  '个股动量_20d': '中期动量马甲 · 行为等同20日涨幅',
  '个股动量_5d': '短期动量马甲 · 行为等同5日涨幅',
  '换手率(%)': '换手率马甲', '净利润': '盈利规模马甲 · 与大市值同源',
  '总市值(万元)': '市值马甲', '净资产': '账面规模马甲', 'PE市盈率': '估值马甲',
  '成交量(万股)': '成交量马甲', '营业收入': '体量马甲', '指数残差b1': '独立性马甲',
};
let curView = '均值回归/超跌反转';
let fltShape = '';
let fltFlag = '';

function fmt(v, d=3, sign=false) {
  if (v == null || v === 'nan' || isNaN(parseFloat(v))) return '—';
  const n = parseFloat(v);
  return (sign && n > 0 ? '+' : '') + n.toFixed(d);
}
function ncls(v) {
  const n = parseFloat(v);
  if (isNaN(n) || Math.abs(n) < 1e-9) return 'num';
  return 'num ' + (n > 0 ? 'pos' : 'neg');
}
function shpCls(s) {
  if (!s) return '';
  if (s.includes('短多长空')) return 'shape bad';
  if (s.includes('持久')) return 'shape good';
  return 'shape';
}
function tags(r) {
  let t = '';
  if (r.style_clone) t += `<span class="tag clone">${esc(r.max_style_name)} ${fmt(r.max_style,2)}</span>`;
  if (r.n_redundant > 0) t += `<span class="tag redund">冗余×${r.n_redundant}</span>`;
  if ((r.cluster_label||'').split('-')[0] !== r.semantic_category_cn) t += `<span class="tag mis">名不副实</span>`;
  return t;
}
function rowHtml(r) {
  // 描述按 —— 拆两行: 第一行公式语义(浅色), 第二行市场解读(加重)
  const parts = String(r.description || '').split('——');
  const formula = esc(parts[0].trim());
  const note = parts.length > 1 ? esc(parts.slice(1).join('——').trim()) : '';
  const descHtml = note
    ? `<span class="d-f">${formula}</span><br><span class="d-n">${note}</span>`
    : `<span class="d-f">${formula}</span>`;
  return `<tr>
    <td class="factor"><span class="alpha">${esc(r.alpha)}</span><div class="cl">簇${esc(r.cluster70)}</div></td>
    <td class="desc">${descHtml}${tags(r)}</td>
    <td class="${ncls(r.ic1)}">${fmt(r.ic1)}</td>
    <td class="${ncls(r.ic20)}">${fmt(r.ic20)}</td>
    <td class="${ncls(r.ic_ir)}">${fmt(r.ic_ir,2)}</td>
    <td class="${shpCls(r.decay_shape)}">${esc(r.decay_shape)}</td>
    <td class="${ncls(r.model_weight)}">${fmt(r.model_weight,4,true)}</td>
  </tr>`;
}
function treeOf(rows) {
  const t = {};
  rows.forEach(r => {
    const mj = (r.cluster_label||'').split('-')[0];
    // 无强风格暴露的因子统一并入 "独立信号" 组, 不再按 IC 簇逐个编号
    const sg = r.style_group || '__indep';
    (t[mj] = t[mj] || {})[sg] = (t[mj][sg] || []).concat(r);
  });
  return t;
}
function filtered() {
  const qEl = $('#q');
  const q = qEl ? qEl.value.trim().toLowerCase() : '';
  const fS = fltShape, fF = fltFlag;
  return ROWS.filter(r => {
    if (fS && r.decay_shape !== fS) return false;
    const mis = (r.cluster_label||'').split('-')[0] !== r.semantic_category_cn;
    if (fF === 'clone' && !r.style_clone) return false;
    if (fF === 'mis' && !mis) return false;
    if (fF === 'clean' && (r.style_clone || mis || r.n_redundant > 0)) return false;
    if (q) {
      const blob = [r.alpha, r.description, r.semantic_category_cn, r.cluster_label,
                    r.decay_shape, r.max_style_name, r.redundant_with, r.style_group].join(' ').toLowerCase();
      if (!blob.includes(q)) return false;
    }
    return true;
  });
}
function majorOf(r) { return (r.cluster_label||'').split('-')[0]; }

function render() {
  const shown = filtered();
  const tree = treeOf(shown);
  const majors = Object.keys(tree).sort((a,b) => {
    const ia = MAJOR_ORDER.indexOf(a), ib = MAJOR_ORDER.indexOf(b);
    return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib);
  });
  if (!majors.includes(curView)) curView = majors[0] || '';

  // nav
  const counts = {};
  shown.forEach(r => counts[majorOf(r)] = (counts[majorOf(r)] || 0) + 1);
  const navBtn = (name, cnt) => `<button data-v="${esc(name)}" class="${name===curView?'active':''}">
    <span>${esc(name)}</span><span class="cnt">${cnt}</span></button>`;
  $('#nav').innerHTML =
    `<div class="divider">大类</div>` +
    MAJOR_ORDER.filter(m => counts[m]).map(m => navBtn(m, counts[m])).join('') +
    (majors.filter(m => !MAJOR_ORDER.includes(m)).length
      ? `<div class="divider">其他</div>` + majors.filter(m => !MAJOR_ORDER.includes(m)).map(m => navBtn(m, counts[m])).join('')
      : '') +
    `<div class="divider">视图</div>` + navBtn('@weights', 0) + navBtn('@clean', 0);
  document.querySelectorAll('#nav button').forEach(b =>
    b.addEventListener('click', () => { curView = b.dataset.v; render(); }));

  // main
  const main = $('#main');
  if (curView === '@weights') {
    const wTop = ROWS.filter(r => Math.abs(parseFloat(r.model_weight)||0) > 1e-9)
      .sort((a,b) => Math.abs(b.model_weight) - Math.abs(a.model_weight)).slice(0, 20);
    main.innerHTML = `<div class="major-title"><h2>模型权重 Top 20</h2>
      <span class="desc">当前生产模型实际给了非零权重的因子</span></div>
      <hr class="rule">
      <div class="wcard"><table>
      <thead><tr><th>因子</th><th>描述</th><th class="num">权重</th><th>衰减形态</th><th>大类</th></tr></thead>
      <tbody>${wTop.map(r => `<tr>
        <td class="factor"><span class="alpha">${esc(r.alpha)}</span><div class="cl">簇${esc(r.cluster70)}</div></td>
        <td class="desc">${esc(r.description)}</td>
        <td class="${ncls(r.model_weight)}">${fmt(r.model_weight,4,true)}</td>
        <td class="${shpCls(r.decay_shape)}">${esc(r.decay_shape)}</td>
        <td>${esc(majorOf(r))}</td></tr>`).join('')}</tbody></table></div>`;
    return;
  }
  if (curView === '@clean') {
    const clean = shown.filter(r => !r.style_clone && r.n_redundant === 0 &&
      (r.cluster_label||'').split('-')[0] === r.semantic_category_cn);
    main.innerHTML = `<div class="major-title"><h2>干净因子</h2>
      <span class="desc">无风格克隆 / 无冗余 / 语义与行为一致</span></div>
      <hr class="rule">` +
      (clean.length ? `<div class="wcard"><table>
      <thead><tr><th>因子</th><th>描述</th><th class="num">IC(1日)</th><th class="num">IC(20日)</th>
      <th class="num">ICIR</th><th>衰减形态</th><th class="num">模型权重</th></tr></thead>
      <tbody>${clean.sort((a,b)=>(b.ic_ir||0)-(a.ic_ir||0)).map(rowHtml).join('')}</tbody></table></div>`
      : '<div class="empty">无匹配</div>');
    return;
  }
  if (!curView) { main.innerHTML = '<div class="empty">无匹配因子</div>'; return; }

  // 风格组在前(按因子数降序), "独立信号"垫底
  const groups = Object.entries(tree[curView] || {}).sort((a,b) => {
    const ai = a[0].startsWith('__') ? 1 : 0, bi = b[0].startsWith('__') ? 1 : 0;
    if (ai !== bi) return ai - bi;
    return b[1].length - a[1].length;
  });
  const nF = groups.reduce((s,g) => s + g[1].length, 0);
  main.innerHTML = `
    <div class="major-title"><h2>${esc(curView)}</h2>
      <span class="desc">${esc(MAJOR_DESC[curView] || '')} · ${nF} 个因子</span></div>
    <hr class="rule">
    <div class="filters">
      <select id="fShape"><option value="">全部衰减形态</option>
        ${[...new Set(ROWS.filter(r => majorOf(r) === curView).map(r => r.decay_shape))]
            .map(s => `<option${s===fltShape?' selected':''}>${esc(s)}</option>`).join('')}</select>
      <select id="fFlag"><option value="">全部因子</option>
        <option value="clone"${fltFlag==='clone'?' selected':''}>仅风格克隆</option>
        <option value="mis"${fltFlag==='mis'?' selected':''}>仅名不副实</option>
        <option value="clean"${fltFlag==='clean'?' selected':''}>仅干净因子</option></select>
    </div>
    <div id="tableArea"></div>`;
  const tableArea = $('#tableArea');
  // 组识别色: 按组名稳定分配, 同一风格在任何视图下颜色一致
  const PALETTE = ['#2f5d8a', '#7a4a8f', '#a05e19', '#3d7a4f', '#8a3a4e', '#4e6f8f', '#6d5a2e'];
  const colorOf = {};
  let ci = 0;
  groups.forEach(([sg]) => { if (!(sg in colorOf)) colorOf[sg] = PALETTE[ci++ % PALETTE.length]; });
  tableArea.innerHTML = groups.length ? groups.map(([sg, grp]) => {
      const color = colorOf[sg];
      const sorted = grp.slice().sort((a,b) => (b.ic_ir||0) - (a.ic_ir||0));
      const isStyle = !sg.startsWith('__');
      const head = isStyle
        ? `<span class="gname">暴露于 ${esc(sg)}</span><span class="gnote">${esc(STYLE_NOTE[sg] || '风格组')}</span>`
        : `<span class="gname">独立信号</span><span class="gnote">无强风格暴露，各因子相对独立</span>`;
      return `<div class="group-card" style="--gc: ${color}">
        <div class="group-head">${head}
          <span class="gmeta">${grp.length} 个 · 代表 ${esc(sorted[0].alpha)}</span></div>
        <table>
          <thead><tr><th>因子</th><th>描述什么市场现象</th><th class="num">IC(1日)</th>
          <th class="num">IC(20日)</th><th class="num">ICIR</th><th>衰减形态</th><th class="num">模型权重</th></tr></thead>
          <tbody>${sorted.map(rowHtml).join('')}</tbody>
        </table></div>`;
    }).join('') : '<div class="empty">无匹配因子</div>';
  tableArea.addEventListener('change', () => {
    fltShape = $('#fShape').value; fltFlag = $('#fFlag').value; render();
  });
}

function init() {
  const nClone = ROWS.filter(r => r.style_clone).length;
  const nMis = ROWS.filter(r => (r.cluster_label||'').split('-')[0] !== r.semantic_category_cn).length;
  const nCl = new Set(ROWS.map(r => r.cluster70)).size;
  $('#kpis').innerHTML = [
    `${ROWS.length} 因子`, `${nCl} 独立信息源`, `${nClone} 风格克隆`, `${nMis} 名不副实`,
  ].map(t => `<span class="kpi">${t.replace(/^(\S+)/, '<b>$1</b>')}</span>`).join('');
  $('#q').addEventListener('input', render);
  render();
}
init();
</script>
</body>
</html>
"""
    html_out = tmpl.replace("__ROWS__", rows_json)
    out.write_text(html_out, encoding="utf-8")
    print(f"输出: {out}")


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--portrait", default="data/factor_portrait_csi300_full125.csv")
    ap.add_argument("--ic", default="data/batch_ic_eval_csi300.csv")
    ap.add_argument("--desc", default="data/factor_descriptions.json")
    ap.add_argument("--weights", default="factor_cache_csi300/linear_alpha_weights.csv")
    ap.add_argument("--out-csv", default="data/factor_dictionary_csi300.csv")
    ap.add_argument("--out-md", default="docs/factor_dictionary_csi300.md")
    ap.add_argument("--out-html", default="docs/factor_dictionary_csi300.html")
    args = ap.parse_args()

    # 语义分类
    sys.path.insert(0, str(PROJECT_ROOT / "factor_gen"))
    from build_factor_category_map import ALPHA_CATEGORY, AUX_CATEGORY
    cat_map = dict(ALPHA_CATEGORY)
    cat_map.update(AUX_CATEGORY)

    desc = json.load(open(PROJECT_ROOT / args.desc))
    portrait = pd.read_csv(PROJECT_ROOT / args.portrait)
    ic = pd.read_csv(PROJECT_ROOT / args.ic)
    if "error" in ic.columns:
        ic = ic[ic["error"].isna() | (ic["error"] == "")].drop(columns=["error"])

    w = pd.read_csv(PROJECT_ROOT / args.weights)
    weight_map = dict(zip(w["expression"], w["coef"]))

    rows = []
    for _, p in portrait.iterrows():
        name = p["alpha"]
        cat = cat_map.get(name, "other")
        icrow = ic[ic["alpha"] == name]
        icr = icrow.iloc[0] if len(icrow) else None
        r = {
            "alpha": name,
            "semantic_category": cat,
            "semantic_category_cn": CAT_CN.get(cat, cat),
            "description": desc.get(name, ""),
            "cluster70": int(p["cluster70"]),
            "cluster50": int(p["cluster50"]),
            "ic_mean": p["ic_mean"],
            "ic_ir": p["ic_ir"],
            "ic_12m": p["ic_12m"],
            "ic1": icr.get("ic1") if icr is not None else np.nan,
            "ic5": icr.get("ic5") if icr is not None else np.nan,
            "ic20": icr.get("ic20") if icr is not None else np.nan,
            "diff20_1": icr.get("diff20_1") if icr is not None else np.nan,
            "max_style": p["max_style"],
            "max_style_name": p["max_style_name"],
            "top_styles": p["top_styles"],
            "style_clone": bool(p["style_clone"]),
            "n_redundant": int(p["n_redundant"]),
            "redundant_with": p["redundant_with"],
            "model_weight": weight_map.get(name, 0.0),
        }
        r["decay_shape"] = decay_shape(r)
        rows.append(r)

    df = pd.DataFrame(rows)

    # 簇标签: 簇内语义众数 + 衰减形态众数
    cluster_info = {}
    for cl, grp in df.groupby("cluster70"):
        top_cat = Counter(grp["semantic_category"]).most_common(1)[0][0]
        top_shape = Counter(grp["decay_shape"]).most_common(1)[0][0]
        cluster_info[cl] = {
            "label": f"{CAT_CN.get(top_cat, top_cat)}-{top_shape}",
            "phenomenon": CLUSTER_PHENOMENON.get(top_cat, ""),
            "n": len(grp),
            "best": grp.loc[grp["ic_ir"].idxmax(), "alpha"] if grp["ic_ir"].notna().any() else "",
        }
    df["cluster_label"] = df["cluster70"].map(lambda c: cluster_info[c]["label"])

    # 风格组: 同一大类下, 主要风格暴露相同的簇合并成一个组(真实经济驱动一致)
    def style_group(row) -> str:
        return row["max_style_name"] if row["max_style"] >= 0.5 else ""

    df["style_group"] = df.apply(style_group, axis=1)

    # 组 key: (大类, 风格组)。无强风格暴露的因子各自按 IC 簇成组
    def group_key(row):
        prefix = cluster_info[row["cluster70"]]["label"].split("-")[0]
        sg = row["style_group"]
        if sg:
            return (prefix, sg)
        return (prefix, f"@cluster{row['cluster70']}")

    df["group_key"] = df.apply(group_key, axis=1)

    out_csv = PROJECT_ROOT / args.out_csv
    df.to_csv(out_csv, index=False)

    # ---- HTML ----
    build_html(df, cluster_info, PROJECT_ROOT / args.out_html)    # ---- Markdown ----
    md = [
        "# CSI300 生产池因子字典（125 alpha + 10 辅助）\n",
        "<style>html, body { overflow-x: auto; max-width: none; } .markdown-body { overflow-x: auto; max-width: none; } table { table-layout: fixed; width: 100%; } th:nth-child(3), td:nth-child(3) { width: 42%; }</style>\n",
    ]
    md.append(f"- 样本: 2017-01 ~ 2026-08 | 行为簇口径: IC 相关 ≥0.7 合并")
    md.append(f"- 因子数: {len(df)} | 风格克隆: {df['style_clone'].sum()} | 冗余对涉及: {(df['n_redundant'] > 0).sum()}\n")

    md.append("## 阅读指南\n")
    md.append("- **语义类别**: 按公式数学含义归类（它设计上在算什么）")
    md.append("- **行为簇**: 按月度 IC 相关聚类（它实际和谁像）——同簇因子高度同源，看一个即可")
    md.append("- **衰减形态**: ic1 vs ic20 判断信号是短线情绪还是持久趋势")
    md.append("- **风格克隆**: |风格暴露|≥0.5，本质是市值/动量等风格的马甲，不是独立 alpha")
    md.append("- **名不副实**: 语义类别与行为簇标签不一致的因子，公式写着 A 实际是 B\n")

    md.append("## 一、按大类分组（大类 → 风格组分隔行 → 因子行）\n")
    MAJOR_ORDER = ["均值回归/超跌反转", "动量/趋势", "量价关系", "波动/振幅", "流动性/换手", "基本面/规模/估值"]
    STYLE_EXPLAIN_MD = {
        "个股动量_20d": "中期动量马甲（行为等同 20 日涨幅）",
        "个股动量_5d": "短期动量马甲（行为等同 5 日涨幅）",
        "换手率(%)": "换手率马甲",
        "净利润": "盈利规模马甲（与大市值同源）",
        "总市值(万元)": "市值马甲",
        "净资产": "账面规模马甲",
        "PE市盈率": "估值马甲",
        "成交量(万股)": "成交量马甲",
        "营业收入": "体量马甲",
        "指数残差b1": "个股独立性马甲",
    }
    by_major: dict[str, dict[str, list]] = {}
    for _, r in df.iterrows():
        prefix = r["cluster_label"].split("-")[0]
        sg = r["style_group"] or "__indep"
        by_major.setdefault(prefix, {}).setdefault(sg, []).append(r)
    for mj in MAJOR_ORDER + [m for m in by_major if m not in MAJOR_ORDER]:
        groups = by_major.get(mj)
        if not groups:
            continue
        n_f = sum(len(v) for v in groups.values())
        md.append(f"### 大类：{mj}（{n_f} 个因子）\n")
        md.append(f"> {CLUSTER_PHENOMENON.get(mj, '')}\n")
        md.append("| 因子 | IC簇 | 描述什么市场现象 | IC(1日) | IC(20日) | ICIR | 衰减形态 | 模型权重 | 风格暴露 | 冗余 |")
        md.append("|------|------|------------------|--------|----------|------|----------|----------|----------|------|")
        for sg in sorted(groups, key=lambda s: (s.startswith("__"), -len(groups[s]))):
            grp = sorted(groups[sg], key=lambda r: -(r["ic_ir"] if pd.notna(r["ic_ir"]) else -9))
            label = (f"**▸ {sg} — {STYLE_EXPLAIN_MD.get(sg, '风格组')}**"
                     if not sg.startswith("__")
                     else "**▸ 独立信号 — 无强风格暴露，各因子相对独立**")
            md.append(f"| {label} （{len(grp)} 个, 代表 {grp[0]['alpha']}） | | | | | | | | | |")
            for r in grp:
                ic1 = f"{r['ic1']:.3f}" if pd.notna(r["ic1"]) else "-"
                ic20 = f"{r['ic20']:.3f}" if pd.notna(r["ic20"]) else "-"
                ir = f"{r['ic_ir']:.2f}" if pd.notna(r["ic_ir"]) else "-"
                wgt = f"{r['model_weight']:+.4f}" if abs(r["model_weight"]) > 1e-9 else "-"
                style = f"{r['max_style_name']} {r['max_style']:.2f}" if r["style_clone"] else "-"
                red = f"×{r['n_redundant']}" if r["n_redundant"] > 0 else "-"
                md.append(
                    f"| **{r['alpha']}** | {r['cluster70']} | {r['description']} "
                    f"| {ic1} | {ic20} | {ir} | {r['decay_shape']} | {wgt} | {style} | {red} |"
                )
        md.append("")

    # 名不副实
    md.append("## 二、名不副实清单（语义 ≠ 行为）\n")
    sem_first = df["cluster_label"].str.split("-").str[0]
    mismatch = df[sem_first != df["semantic_category_cn"]]
    if len(mismatch):
        md.append("| 因子 | 公式语义 | 实际行为 | 描述 |")
        md.append("|------|----------|----------|------|")
        for _, r in mismatch.iterrows():
            md.append(f"| **{r['alpha']}** | {r['semantic_category_cn']} | {r['cluster_label']} | {r['description']} |")
    else:
        md.append("- 无")

    md.append("\n## 三、风格克隆因子（本质是风格马甲）\n")
    clones = df[df["style_clone"]].sort_values("max_style", ascending=False)
    if len(clones):
        md.append("| 因子 | 语义类别 | 描述 | 主要暴露 | Top3 风格暴露 |")
        md.append("|------|----------|------|----------|----------------|")
        for _, r in clones.iterrows():
            md.append(
                f"| **{r['alpha']}** | {r['semantic_category_cn']} | {r['description']} "
                f"| {r['max_style_name']} ({r['max_style']:.2f}) | {r['top_styles']} |"
            )
    else:
        md.append("- 无")

    md.append("\n## 四、模型当前实际使用的因子权重 Top 20\n")
    top_w = df.reindex(df["model_weight"].abs().sort_values(ascending=False).index).head(20)
    used = top_w[top_w["model_weight"].abs() > 1e-9]
    if len(used):
        md.append("| 因子 | 权重 | 行为簇 | 衰减形态 | 描述 |")
        md.append("|------|------|--------|----------|------|")
        for _, r in used.iterrows():
            md.append(
                f"| **{r['alpha']}** | {r['model_weight']:+.4f} | {r['cluster_label']} "
                f"| {r['decay_shape']} | {r['description']} |"
            )
    else:
        md.append("- 当前模型在 125 池内无显著权重")

    md.append("\n## 五、衰减形态速查\n")
    for shape, grp in df.groupby("decay_shape"):
        md.append(f"- **{shape}** ({len(grp)}): {', '.join(grp['alpha'])}")

    out_md = PROJECT_ROOT / args.out_md
    out_md.write_text("\n".join(md), encoding="utf-8")
    print(f"输出: {out_csv}")
    print(f"输出: {out_md}")
    print(f"因子 {len(df)} | 簇 {len(cluster_info)} | 名不副实 {len(mismatch)} | 风格克隆 {len(clones)}")


if __name__ == "__main__":
    main()
