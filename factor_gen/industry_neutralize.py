#!/usr/bin/env python3
"""
行业中性化、市值对数中性化模块。

中性化方法：以自变量做线性回归，取残差作为中性化后的因子值。
- 行业中性化：自变量为行业哑变量
- 市值对数中性化：自变量为 log(1 + 总市值)

行业数据来源（按优先级，INDUSTRY_SOURCE=auto|jq|ifind）：
1. 聚宽 jq：data/csi800_jq_industry.csv 或 data_daily/jq_industry/（get_industry 聚宽一级 jq_l1）
2. industry 文件夹：xxx-行业名.xlsx，文件内为证券代码列表（iFinD 导出，回退用）
3. data/中证800(000906.SH)-历史成分.xlsx：同花顺全球一级（仅补充缺失代码）
"""

from __future__ import annotations

import os
import warnings
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

warnings.filterwarnings('ignore', message='.*Workbook contains no default style.*')


def _industry_source() -> str:
    # 默认申万一级（项目已统一为申万行业分类；如需聚宽一级设 INDUSTRY_SOURCE=jq）
    return os.environ.get('INDUSTRY_SOURCE', 'sw').lower()


def _active_universe() -> str:
    """当前 universe（读 ALPHA_UNIVERSE，默认 csi800）。"""
    return os.environ.get('ALPHA_UNIVERSE', 'csi800').strip().lower()


def _universe_sw_industry_path(base_dir: str) -> str:
    """该 universe 的申万行业 panel 路径。"""
    u = _active_universe()
    # 新路径: data/{u}_jq/{u}_sw_industry.csv
    new_path = os.path.join(base_dir, 'data', f'{u}_jq', f'{u}_sw_industry.csv')
    if os.path.isfile(new_path):
        return new_path
    # csi800 向后兼容旧路径
    legacy = os.path.join(base_dir, 'data', 'csi800_sw_industry.csv')
    return legacy


def _universe_jq_industry_path(base_dir: str) -> str:
    """该 universe 的聚宽行业 panel 路径。"""
    u = _active_universe()
    new_path = os.path.join(base_dir, 'data', f'{u}_jq', f'{u}_jq_industry.csv')
    if os.path.isfile(new_path):
        return new_path
    legacy = os.path.join(base_dir, 'data', 'csi800_jq_industry.csv')
    return legacy


def _universe_sw_industry_dir(base_dir: str) -> str:
    """该 universe 的申万行业中间目录。"""
    u = _active_universe()
    new_dir = os.path.join(base_dir, 'data_daily', f'sw_industry_{u}')
    if os.path.isdir(new_dir):
        return new_dir
    return os.path.join(base_dir, 'data_daily', 'sw_industry')


def _universe_jq_industry_dir(base_dir: str) -> str:
    """该 universe 的聚宽行业中间目录。"""
    u = _active_universe()
    new_dir = os.path.join(base_dir, 'data_daily', f'jq_industry_{u}')
    if os.path.isdir(new_dir):
        return new_dir
    return os.path.join(base_dir, 'data_daily', 'jq_industry')


# 行业 one-hot 固定类别（保证训练/预测维度与顺序一致）。
# INDUSTRY_SOURCE=sw 用申万一级 28 类；否则用聚宽一级 11 类。
JQ_INDUSTRY_CATEGORIES = [
    "信息技术", "主要消费", "公用事业", "原材料", "可选消费",
    "工业", "房地产", "医药卫生", "金融", "通信服务", "能源",
]
SW_INDUSTRY_CATEGORIES = [
    "交通运输", "休闲服务", "传媒", "公用事业", "农林牧渔", "化工",
    "医药生物", "商业贸易", "国防军工", "家用电器", "建筑材料", "建筑装饰",
    "房地产", "有色金属", "机械设备", "汽车", "煤炭", "环保",
    "电子", "电气设备", "石油石化", "纺织服装", "综合", "美容护理",
    "计算机", "轻工制造", "通信", "采掘", "钢铁", "银行",
    "非银金融", "食品饮料",
]


def get_industry_categories(base_dir: str | None = None) -> list[str]:
    """返回当前行业源对应的 one-hot 固定类别列表。"""
    if _industry_source() == "sw":
        return list(SW_INDUSTRY_CATEGORIES)
    return list(JQ_INDUSTRY_CATEGORIES)


def _sw_industry_available(base_dir: str) -> bool:
    panel = _universe_sw_industry_path(base_dir)
    ind_dir = _universe_sw_industry_dir(base_dir)
    if os.path.isfile(panel):
        return True
    if os.path.isdir(ind_dir):
        return any(
            f.startswith('行业序列') and f.endswith('.csv')
            for f in os.listdir(ind_dir)
        )
    return False


def _load_sw_industry_panel(base_dir: str, trade_days: list[str] | None = None) -> pd.DataFrame | None:
    """读申万行业 panel：优先 {u}_sw_industry.csv，其次 sw_industry_{u} 目录。"""
    try:
        from data_daily.jq_common import build_industry_from_dir, normalize_industry_csv_df
    except ImportError:
        try:
            import sys as _sys
            from pathlib import Path as _Path
            _sys.path.insert(0, str(_Path(base_dir) / 'data_daily'))
            from jq_common import build_industry_from_dir, normalize_industry_csv_df
        except ImportError:
            return None
    panel_path = _universe_sw_industry_path(base_dir)
    ind_dir = _universe_sw_industry_dir(base_dir)
    if os.path.isfile(panel_path):
        df = normalize_industry_csv_df(
            pd.read_csv(panel_path, encoding='utf-8-sig', low_memory=False)
        )
    elif os.path.isdir(ind_dir):
        df = build_industry_from_dir(ind_dir, trade_days=trade_days)
    else:
        return None
    if df is None or df.empty:
        return None
    df['dt'] = pd.to_datetime(df['dt'].astype(str).str[:10], errors='coerce')
    df['代码'] = df['代码'].astype(str)
    if trade_days:
        day_set = set(trade_days)
        df = df[df['dt'].dt.strftime('%Y-%m-%d').isin(day_set)]
    return df.drop_duplicates(subset=['dt', '代码'], keep='last')


def _jq_industry_available(base_dir: str) -> bool:
    panel = _universe_jq_industry_path(base_dir)
    ind_dir = _universe_jq_industry_dir(base_dir)
    if os.path.isfile(panel):
        return True
    if os.path.isdir(ind_dir):
        return any(
            f.startswith('行业序列') and f.endswith('.csv')
            for f in os.listdir(ind_dir)
        )
    return False


def _load_jq_industry_panel(base_dir: str, trade_days: list[str] | None = None) -> pd.DataFrame | None:
    try:
        from data_daily.jq_common import load_industry_panel_jq
    except ImportError:
        try:
            import sys
            from pathlib import Path
            root = Path(base_dir)
            sys.path.insert(0, str(root / 'data_daily'))
            from jq_common import load_industry_panel_jq
        except ImportError:
            return None
    return load_industry_panel_jq(base_dir, trade_days=trade_days, universe=_active_universe())


def load_industry_from_jq(base_dir: str) -> dict:
    """jq 行业 panel → 每代码最新行业（静态 map，兼容旧接口）。"""
    try:
        from data_daily.jq_common import jq_industry_code_map_latest
    except ImportError:
        try:
            import sys
            from pathlib import Path
            root = Path(base_dir)
            sys.path.insert(0, str(root / 'data_daily'))
            from jq_common import jq_industry_code_map_latest
        except ImportError:
            return {}
    return jq_industry_code_map_latest(base_dir)


def _load_industry_from_industry_folder(industry_dir: str) -> dict:
    """从 industry 文件夹加载 代码 -> 行业类型 映射。"""
    # 初始化：创建空字典 code_to_industry，用于存储「股票代码 -> 行业名」映射，后续遍历文件时逐条填充
    code_to_industry = {}

    # 前置检查：检查 industry_dir 是否为有效目录，若不存在则直接返回空字典，避免 os.listdir 报错
    if not os.path.isdir(industry_dir):
        return code_to_industry

    # 主循环：遍历目录下所有 csv/xlsx 文件，从文件名最后一个 '-' 后提取行业名，读取证券代码列并建立映射
    for fname in sorted(os.listdir(industry_dir)):
        base, ext = os.path.splitext(fname)
        if ext.lower() not in ('.csv', '.xlsx'):
            continue
        if base.startswith('.'):
            continue

        industry = base.split('-')[-1] if '-' in base else base
        path = os.path.join(industry_dir, fname)

        try:
            if ext.lower() == '.csv':
                df = pd.read_csv(path, encoding='utf-8-sig', low_memory=False)
            else:
                df = pd.read_excel(path, sheet_name=0)
            code_col = '证券代码' if '证券代码' in df.columns else '代码'
            if code_col not in df.columns:
                continue

            for code in df[code_col].astype(str).str.strip():
                if code and code != 'nan':
                    code_to_industry[code] = industry
        except Exception:
            continue

    # 返回：映射字典 {代码: 行业名}，供 load_industry_from_industry_sw_all 合并时作为主数据源使用
    return code_to_industry


def _load_industry_from_lishi_chengfen(excel_path: str) -> dict:
    """从历史成分 Excel 加载 代码 -> 同花顺全球一级行业。"""
    # 初始化：创建空字典，用于存储「股票代码 -> 同花顺全球一级行业」的映射关系
    code_to_industry = {}

    if not os.path.exists(excel_path):
        return code_to_industry

    try:
        df = pd.read_excel(excel_path, sheet_name=0)
        if '证券代码' not in df.columns or '同花顺全球一级行业' not in df.columns:
            return code_to_industry

        # 前置检查：若有日期列则转为 datetime 并按日期倒序排列，确保遍历时先遇到最新记录，实现同代码取最新
        if '日期' in df.columns:
            df['日期'] = pd.to_datetime(df['日期'], errors='coerce')
            df = df.sort_values('日期', ascending=False)

        # 主循环：遍历 Excel 每一行，提取证券代码与行业，仅当 code 未在字典中时写入，保证只保留第一次出现（即最新日期）
        for _, row in df.iterrows():
            code = str(row['证券代码']).strip()
            industry = str(row['同花顺全球一级行业']).strip()

            if code and code != 'nan' and industry and industry != 'nan':
                if code not in code_to_industry:
                    code_to_industry[code] = industry
    except Exception:
        pass

    # 返回：映射字典，供 load_industry_from_industry_sw_all 合并时补充 industry 文件夹中未找到的股票代码
    return code_to_industry


def load_industry_from_industry_sw_all(industry_dir: str = None) -> dict:
    """合并 jq / industry / 历史成分表；jq 与 industry 优先于历史表。"""
    if industry_dir:
        base_dir = os.path.dirname(industry_dir)
    else:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    source = _industry_source()
    use_jq = source == 'jq' or (source == 'auto' and _jq_industry_available(base_dir))
    if use_jq:
        jq_map = load_industry_from_jq(base_dir)
        if jq_map:
            if source == 'jq':
                return jq_map
            # auto: jq 为主，iFinD 本地仅补 jq 缺失
            code_to_industry = jq_map.copy()
            industry_dir_legacy = os.path.join(base_dir, 'industry')
            lishi_path = os.path.join(base_dir, 'data', '中证800(000906.SH)-历史成分.xlsx')
            for code, industry in _load_industry_from_industry_folder(industry_dir_legacy).items():
                if code not in code_to_industry:
                    code_to_industry[code] = industry
            for code, industry in _load_industry_from_lishi_chengfen(lishi_path).items():
                if code not in code_to_industry:
                    code_to_industry[code] = industry
            return code_to_industry

    industry_dir_legacy = os.path.join(base_dir, 'industry')
    lishi_path = os.path.join(base_dir, 'data', '中证800(000906.SH)-历史成分.xlsx')

    code_to_industry = _load_industry_from_industry_folder(industry_dir_legacy)
    lishi_map = _load_industry_from_lishi_chengfen(lishi_path)

    for code, industry in lishi_map.items():
        if code not in code_to_industry:
            code_to_industry[code] = industry

    return code_to_industry


def load_industry_from_folder(industry_dir: str) -> dict:
    """
    兼容旧接口，内部调用 load_industry_from_industry_sw_all。
    """
    return load_industry_from_industry_sw_all(industry_dir)


def get_industry_for_df(df: pd.DataFrame, base_dir: str, verbose: bool = True, code_to_industry: dict = None) -> pd.Series:
    """为 df 每行查行业；有 dt 且 jq panel 可用时按 (dt, 代码) 匹配，否则按代码静态 map。"""
    df = df.copy()
    df['代码_str'] = df['代码'].astype(str).str.strip()

    source = _industry_source()
    use_sw = source == 'sw' and _sw_industry_available(base_dir)
    use_jq = (not use_sw) and source != 'ifind' and (source == 'jq' or _jq_industry_available(base_dir))
    date_col = None
    for c in ('dt', 'trade_date', 'date'):
        if c in df.columns:
            date_col = c
            break

    # 申万一级行业源（INDUSTRY_SOURCE=sw）
    if use_sw and date_col is not None and code_to_industry is None:
        days = pd.to_datetime(df[date_col], errors='coerce').dt.strftime('%Y-%m-%d').dropna().unique().tolist()
        panel = _load_sw_industry_panel(base_dir, trade_days=days)
        if panel is not None and not panel.empty:
            panel = panel.copy()
            panel['dt_str'] = panel['dt'].dt.strftime('%Y-%m-%d')
            panel['代码_str'] = panel['代码'].astype(str).str.strip()
            panel_idx = panel.set_index(['dt_str', '代码_str'])['行业类型']
            df['dt_str'] = pd.to_datetime(df[date_col], errors='coerce').dt.strftime('%Y-%m-%d')
            keys = list(zip(df['dt_str'], df['代码_str']))
            industry_series = pd.Series(
                [panel_idx.get(k, np.nan) for k in keys],
                index=df.index,
            )
            n_missing = industry_series.isna().sum()
            industry_series = industry_series.fillna('未知')
            if verbose and n_missing > 0:
                print(f"  [申万] 未找到行业的数据: {int(n_missing)} 条")
            return industry_series

    if use_jq and date_col is not None and code_to_industry is None:
        days = pd.to_datetime(df[date_col], errors='coerce').dt.strftime('%Y-%m-%d').dropna().unique().tolist()
        panel = _load_jq_industry_panel(base_dir, trade_days=days)
        if panel is not None and not panel.empty:
            panel = panel.copy()
            panel['dt_str'] = panel['dt'].dt.strftime('%Y-%m-%d')
            panel['代码_str'] = panel['代码'].astype(str).str.strip()
            panel_idx = panel.set_index(['dt_str', '代码_str'])['行业类型']
            df['dt_str'] = pd.to_datetime(df[date_col], errors='coerce').dt.strftime('%Y-%m-%d')
            keys = list(zip(df['dt_str'], df['代码_str']))
            industry_series = pd.Series(
                [panel_idx.get(k, np.nan) for k in keys],
                index=df.index,
            )
            n_missing = industry_series.isna().sum()
            if n_missing > 0:
                static_map = load_industry_from_industry_sw_all(
                    os.path.join(base_dir, 'industry_sw_all')
                )
                fallback = df['代码_str'].map(static_map)
                industry_series = industry_series.fillna(fallback)
                n_missing = industry_series.isna().sum()
            industry_series = industry_series.fillna('未知')
            if verbose and n_missing > 0:
                print(f"  未找到行业的数据: {int(n_missing)} 条")
            return industry_series

    if code_to_industry is None:
        industry_dir = os.path.join(base_dir, 'industry_sw_all')
        code_to_industry = load_industry_from_industry_sw_all(industry_dir)

    industry_series = df['代码_str'].map(code_to_industry)
    n_missing = industry_series.isna().sum()
    industry_series = industry_series.fillna('未知')
    if verbose and n_missing > 0:
        print(f"  未找到行业的数据: {int(n_missing)} 条")
    return industry_series


def neutralize_by_industry(
    df: pd.DataFrame,
    value_col: str,
    industry_col: str,
    date_col: str = 'dt',
) -> pd.Series:
    """
    行业中性化：以行业哑变量为自变量、因子值为因变量做线性回归，取残差。
    按 date_col 分组，每日独立回归。
    df 需含 value_col, industry_col, date_col。
    返回中性化后的 Series（与 df 同索引）。
    """
    result = np.full(len(df), np.nan)
    # 将 inf 转为 nan，极端值裁剪，避免回归报错
    y_raw = df[value_col].replace([np.inf, -np.inf], np.nan).values
    y_raw = np.where(np.isfinite(y_raw), np.clip(y_raw, -1e10, 1e10), np.nan)
    for dt, g in df.groupby(date_col):  # 按日分组，每日独立回归
        idx = g.index
        pos = df.index.get_indexer(idx)
        y = y_raw[pos]
        dummies = pd.get_dummies(g[industry_col], drop_first=True)
        if dummies.empty or dummies.shape[1] == 0:  # 若当日无有效行业哑变量，用去均值代替
            # 仅一个行业，残差为去均值
            mean_val = np.nanmean(y)
            result[pos] = np.where(np.isfinite(y), y - mean_val, np.nan)
        else:  # 有哑变量则做线性回归，取残差
            X = dummies.values.astype(float)
            mask = np.isfinite(y) & ~np.isnan(X).any(axis=1)
            if mask.sum() < 2:
                result[pos] = np.where(np.isfinite(y), y, np.nan)
                continue
            model = LinearRegression(fit_intercept=True)
            model.fit(X[mask], y[mask])
            pred = np.full(len(y), np.nan)
            pred[mask] = model.predict(X[mask])
            result[pos] = np.where(np.isfinite(y), y - pred, np.nan)
    return pd.Series(result, index=df.index)


def neutralize_batch_by_industry_and_mcap(
    df: pd.DataFrame,
    value_cols: list,
    industry_col: str,
    mcap_col: str | None,
    date_col: str = 'dt',
) -> pd.DataFrame:
    """
    neutralize_by_industry_and_mcap 的多列批量向量化版本，逐列结果数值等价。

    原版对每列独立调用：每日每列重复 get_dummies + sklearn fit（135 列 × N 日
    次 Python 层调用，GIL-bound 无法并行）。本版本每日只构造一次设计矩阵
    [行业哑变量(drop_first), log_mcap, 截距]，NaN 模式相同的列分桶后一次
    np.linalg.lstsq 批量求解（多列 RHS），残差与逐列 OLS 数学等价。

    退化规则与单列版完全一致（见其 docstring）。
    返回 DataFrame（index 同 df，columns=value_cols）。
    """
    value_cols = list(value_cols)
    n, k = len(df), len(value_cols)

    missing = [c for c in value_cols if c not in df.columns]
    if missing:
        raise KeyError(
            f"因子列 {missing[:3]}{'...' if len(missing) > 3 else ''} 不在 df 中 "
            f"（df 列: {list(df.columns)[:8]}）。批量中性化要求因子值列已在传入的 df 内，"
            f"调用方需先 df[value_cols] = X[value_cols].values"
        )

    # y 矩阵：inf→nan、±1e10 裁剪（与单列版逐列处理一致）
    Y = np.empty((n, k), dtype=np.float64)
    for j, c in enumerate(value_cols):
        yj = df[c].replace([np.inf, -np.inf], np.nan).values.astype(float)
        Y[:, j] = np.where(np.isfinite(yj), np.clip(yj, -1e10, 1e10), np.nan)
    y_valid = np.isfinite(Y)

    # 行业编码为字典序 code（对齐 get_dummies 的列排序），NaN 行业 → -1（哑变量全 0 行）
    ind_vals = df[industry_col].values
    ind_nan = pd.isna(ind_vals)
    clean = pd.Series(np.where(ind_nan, None, ind_vals), dtype=object)
    uniq = sorted(clean.dropna().unique().tolist())
    code = np.full(n, -1, dtype=np.int64)
    if uniq:
        cat = pd.Categorical(clean, categories=uniq)
        code = np.where(ind_nan, -1, cat.codes).astype(np.int64)

    # 市值列（与单列版一致的全 0 退化判定）
    has_mcap = mcap_col is not None and mcap_col in df.columns
    if has_mcap:
        mcap_raw = pd.to_numeric(df[mcap_col], errors='coerce').fillna(0).values
        if not np.any(np.isfinite(mcap_raw)) or np.nanmax(np.abs(mcap_raw)) < 1e-12:
            has_mcap = False
        else:
            log_mcap = np.log1p(np.maximum(mcap_raw, 0))

    result = np.full((n, k), np.nan)
    # groupby.indices 给出每日行的整数位置；哑变量/截距/log_mcap 恒有限，
    # 有效行 mask 仅由 y 决定（与单列版一致）
    for _dt, pos_arr in df.groupby(date_col, sort=False).indices.items():
        pos = np.asarray(pos_arr)
        m = len(pos)
        Yd = Y[pos]
        mv = y_valid[pos]
        codes_day = code[pos]
        present = np.unique(codes_day[codes_day >= 0])
        multi_industry = len(present) > 1

        if multi_industry:
            keep = present[1:]  # drop_first：剔除字典序最小的行业
            D = (codes_day[:, None] == keep[None, :]).astype(np.float64)
            if has_mcap:
                X = np.column_stack([D, log_mcap[pos], np.ones(m)])
            else:
                X = np.column_stack([D, np.ones(m)])
        elif has_mcap:
            # 当日单行业/无行业 + 有市值：仅对 [log_mcap, 截距] 回归
            X = np.column_stack([log_mcap[pos], np.ones(m)])
        else:
            # 当日单行业/无行业且无市值：纯去均值
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', category=RuntimeWarning)
                col_mean = np.nanmean(Yd, axis=0)
            shifted = np.where(np.isfinite(col_mean)[None, :], Yd - col_mean[None, :], np.nan)
            result[pos] = np.where(mv, shifted, np.nan)
            continue

        if mv.all():
            coef, *_ = np.linalg.lstsq(X, Yd, rcond=None)
            result[pos] = Yd - X @ coef
            continue

        # 列按有效行模式分桶，同桶列批量求解
        buckets: dict[bytes, list[int]] = {}
        for j in range(k):
            buckets.setdefault(mv[:, j].tobytes(), []).append(j)
        for key, cols_j in buckets.items():
            mask = np.frombuffer(key, dtype=bool)
            cols_arr = np.asarray(cols_j)
            sub = np.ix_(mask, cols_arr)
            if int(mask.sum()) < 2:
                result[np.ix_(pos[mask], cols_arr)] = Yd[sub]  # 样本不足保留原值
                continue
            coef, *_ = np.linalg.lstsq(X[mask], Yd[sub], rcond=None)
            result[np.ix_(pos[mask], cols_arr)] = Yd[sub] - X[mask] @ coef

    return pd.DataFrame(result, index=df.index, columns=value_cols)


def neutralize_by_mcap_log(
    df: pd.DataFrame,
    value_col: str,
    mcap_col: str,
    date_col: str = 'dt',
) -> pd.Series:
    """
    市值对数中性化：以 log(1 + 市值) 为自变量、因子值为因变量做线性回归，取残差。
    按 date_col 分组，每日独立回归。
    df 需含 value_col, mcap_col, date_col。mcap_col 通常为 总市值(万元)。
    返回中性化后的 Series（与 df 同索引）。
    """
    if mcap_col not in df.columns:
        return df[value_col]
    result = np.full(len(df), np.nan)
    y_raw = df[value_col].replace([np.inf, -np.inf], np.nan).values
    y_raw = np.where(np.isfinite(y_raw), np.clip(y_raw, -1e10, 1e10), np.nan)
    mcap_raw = pd.to_numeric(df[mcap_col], errors='coerce').fillna(0).values
    log_mcap = np.log1p(np.maximum(mcap_raw, 0))
    for dt, g in df.groupby(date_col):  # 按日分组，每日独立回归
        idx = g.index
        pos = df.index.get_indexer(idx)
        y = y_raw[pos]
        x = log_mcap[pos].reshape(-1, 1)
        mask = np.isfinite(y) & np.isfinite(x).flatten() & (x.flatten() > -np.inf)
        if mask.sum() < 2:
            result[pos] = np.where(np.isfinite(y), y, np.nan)
            continue
        model = LinearRegression(fit_intercept=True)
        model.fit(x[mask], y[mask])
        pred = np.full(len(y), np.nan)
        pred[mask] = model.predict(x[mask])
        result[pos] = np.where(np.isfinite(y), y - pred, np.nan)
    return pd.Series(result, index=df.index)


def neutralize_by_industry_and_mcap(
    df: pd.DataFrame,
    value_col: str,
    industry_col: str,
    mcap_col: str | None,
    date_col: str = 'dt',
) -> pd.Series:
    """
    行业 + 市值对数联合中性化：每日独立做一次 OLS，自变量为
    [行业哑变量(drop_first) + log(1+mcap)]，取残差。

    相比先行业后市值的序贯两步法，联合回归同时控制行业和市值，
    避免行业间市值分布不均对市值系数的污染（Barra 风格）。

    退化规则：
    - mcap_col 为 None / 列不存在 / 全 0 → 退化为纯行业中性化（等价 neutralize_by_industry）
    - 当日只有一个行业（哑变量为空）且无 mcap → 去均值
    - 当日只有一个行业且有 mcap → 仅对 log_mcap 回归取残差
    - 有效样本 < 2 → 保留原值
    """
    has_mcap = mcap_col is not None and mcap_col in df.columns
    if has_mcap:
        mcap_raw = pd.to_numeric(df[mcap_col], errors='coerce').fillna(0).values
        # 全 0 / 全 nan 视为无市值信息，退化为纯行业中性化
        if not np.any(np.isfinite(mcap_raw)) or np.nanmax(np.abs(mcap_raw)) < 1e-12:
            has_mcap = False
        else:
            log_mcap = np.log1p(np.maximum(mcap_raw, 0))

    result = np.full(len(df), np.nan)
    y_raw = df[value_col].replace([np.inf, -np.inf], np.nan).values
    y_raw = np.where(np.isfinite(y_raw), np.clip(y_raw, -1e10, 1e10), np.nan)

    for dt, g in df.groupby(date_col):  # 按日分组，每日独立回归
        idx = g.index
        pos = df.index.get_indexer(idx)
        y = y_raw[pos]
        dummies = pd.get_dummies(g[industry_col], drop_first=True)

        if dummies.empty or dummies.shape[1] == 0:
            # 当日仅一个行业：无哑变量
            if has_mcap:
                x = log_mcap[pos].reshape(-1, 1)
                mask = np.isfinite(y) & np.isfinite(x.flatten())
                if mask.sum() < 2:
                    result[pos] = np.where(np.isfinite(y), y, np.nan)
                    continue
                model = LinearRegression(fit_intercept=True)
                model.fit(x[mask], y[mask])
                pred = np.full(len(y), np.nan)
                pred[mask] = model.predict(x[mask])
                result[pos] = np.where(np.isfinite(y), y - pred, np.nan)
            else:
                mean_val = np.nanmean(y)
                result[pos] = np.where(np.isfinite(y), y - mean_val, np.nan)
        else:
            X_dummies = dummies.values.astype(float)
            if has_mcap:
                X = np.column_stack([X_dummies, log_mcap[pos].reshape(-1, 1)])
            else:
                X = X_dummies
            mask = np.isfinite(y) & ~np.isnan(X).any(axis=1)
            if mask.sum() < 2:
                result[pos] = np.where(np.isfinite(y), y, np.nan)
                continue
            model = LinearRegression(fit_intercept=True)
            model.fit(X[mask], y[mask])
            pred = np.full(len(y), np.nan)
            pred[mask] = model.predict(X[mask])
            result[pos] = np.where(np.isfinite(y), y - pred, np.nan)
    return pd.Series(result, index=df.index)


def add_industry_and_neutralize(
    df: pd.DataFrame,
    value_col: str,
    base_dir: str,
    date_col: str = 'dt',
    code_col: str = '代码',
    mcap_col: str = None,
    code_to_industry: dict = None,
) -> pd.DataFrame:
    """
    为 df 添加行业列，并对 value_col 做行业 + 市值对数联合中性化。
    df 需含 date_col, code_col, value_col。若 mcap_col 指定且存在，则联合回归
    [行业哑变量 + log(1+mcap)] 取残差；否则退化为纯行业中性化。
    code_to_industry: 若提供则传入 get_industry_for_df，避免重复加载。
    返回 df 的副本，新增列：行业类型, {value_col}_neutral
    """
    df = df.copy()
    verbose = code_to_industry is None  # 预加载时不再逐次打印
    df['行业类型'] = get_industry_for_df(df[[date_col, code_col]].copy(), base_dir, verbose=verbose, code_to_industry=code_to_industry)
    df[f'{value_col}_neutral'] = neutralize_by_industry_and_mcap(
        df, value_col, '行业类型', mcap_col, date_col
    )
    return df


def add_industry_mcap_and_neutralize(
    df: pd.DataFrame,
    value_col: str,
    base_dir: str,
    mcap_col: str = '总市值(万元)',
    date_col: str = 'dt',
    code_col: str = '代码',
) -> pd.DataFrame:
    """
    行业中性化 + 市值对数中性化。等价于 add_industry_and_neutralize(..., mcap_col=mcap_col)。
    """
    return add_industry_and_neutralize(df, value_col, base_dir, date_col=date_col, code_col=code_col, mcap_col=mcap_col)
