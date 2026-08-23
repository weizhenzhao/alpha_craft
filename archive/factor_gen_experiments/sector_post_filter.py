"""
板块宽表（64 列）后置筛选：模型仅用 Alpha 等特征预测，选股时限制在近期强势板块成分股内。

板块动量 = 各申万一级行业「板块涨跌幅」在信号日 T 的 rolling N 日累计和，取 top-K 行业。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


SECTOR_RETURN_PREFIX = '板块涨跌幅_'


@dataclass
class SectorPostFilterConfig:
    window: int = 5
    top_n: int = 10
    enabled: bool = False

    @classmethod
    def from_dict(cls, d: dict | None) -> SectorPostFilterConfig:
        if not d:
            return cls(enabled=False)
        return cls(
            window=int(d.get('window', 5)),
            top_n=int(d.get('top_n', 10)),
            enabled=bool(d.get('enabled', False)),
        )

    def to_dict(self) -> dict:
        return {
            'enabled': self.enabled,
            'window': self.window,
            'top_n': self.top_n,
        }


def sector_breadth_model_exclude_cols(valid_exprs: list, all_columns: list) -> list[str]:
    """64 列板块宽表 alpha 列名（不参与模型训练/预测）。"""
    try:
        from factor_train_raw import sector_breadth_alpha_cols
    except ImportError:
        from factor_gen.factor_train_raw import sector_breadth_alpha_cols
    return [c for c in sector_breadth_alpha_cols(valid_exprs) if c in all_columns]


def model_training_columns(
    all_columns: list,
    valid_exprs: list,
    *,
    sector_breadth_in_model: bool,
) -> list[str]:
    """模型实际使用的特征列。"""
    if sector_breadth_in_model:
        return list(all_columns)
    exclude = set(sector_breadth_model_exclude_cols(valid_exprs, all_columns))
    return [c for c in all_columns if c not in exclude]


def sector_return_column_map(name_map: dict[str, str]) -> dict[str, str]:
    """行业名 -> alpha 列名（板块涨跌幅）。"""
    out: dict[str, str] = {}
    for col, expr in name_map.items():
        if expr.startswith(SECTOR_RETURN_PREFIX):
            out[expr[len(SECTOR_RETURN_PREFIX):]] = col
    return out


def stock_return_column(name_map: dict[str, str]) -> str | None:
    """个股涨跌幅 alpha 列名（expression 为 涨跌幅(%)）。"""
    for col, expr in name_map.items():
        if expr == '涨跌幅(%)':
            return col
    return None


def build_sector_return_panel(
    factor_df: pd.DataFrame,
    name_map: dict[str, str],
) -> pd.DataFrame:
    """index=dt, columns=行业名, values=当日板块涨跌幅（来自 factor_values 中的板块宽表列）。"""
    col_map = sector_return_column_map(name_map)
    if not col_map or factor_df.empty or 'dt' not in factor_df.columns:
        return pd.DataFrame()

    factor_df = factor_df.copy()
    factor_df['dt'] = pd.to_datetime(factor_df['dt']).dt.normalize()
    days = sorted(factor_df['dt'].dropna().unique())
    records: list[dict] = []
    for dt in days:
        sub = factor_df[factor_df['dt'] == dt]
        if sub.empty:
            continue
        row = sub.iloc[0]
        rec: dict = {}
        for sector, col in col_map.items():
            if col not in row.index:
                continue
            v = row[col]
            rec[sector] = float(v) if pd.notna(v) else 0.0
        if rec:
            rec['_dt'] = dt
            records.append(rec)
    if not records:
        return pd.DataFrame()
    panel = pd.DataFrame(records).set_index('_dt').sort_index()
    panel.index.name = 'dt'
    return panel


def build_sector_return_panel_from_stocks(
    factor_df: pd.DataFrame,
    name_map: dict[str, str],
    *,
    base_dir: str | None = None,
) -> pd.DataFrame:
    """index=dt, columns=行业名；由个股涨跌幅按行业日均聚合（训练未写入板块宽表时使用）。"""
    if factor_df.empty or 'dt' not in factor_df.columns or '代码' not in factor_df.columns:
        return pd.DataFrame()
    ret_col = stock_return_column(name_map)
    if not ret_col or ret_col not in factor_df.columns:
        return pd.DataFrame()

    df = factor_df[['dt', '代码', ret_col]].copy()
    if '行业类型' in factor_df.columns:
        df['行业类型'] = factor_df['行业类型'].astype(str).values
    df['dt'] = pd.to_datetime(df['dt']).dt.normalize()
    df['ret'] = pd.to_numeric(df[ret_col], errors='coerce').fillna(0.0)
    df = ensure_industry_column(df, base_dir=base_dir)
    if '行业类型' not in df.columns:
        return pd.DataFrame()

    daily = df.groupby(['dt', '行业类型'], as_index=False)['ret'].mean()
    panel = daily.pivot(index='dt', columns='行业类型', values='ret').sort_index()
    panel.index.name = 'dt'
    return panel


def build_sector_return_panel_from_stock_csv(
    factor_df: pd.DataFrame,
    *,
    base_dir: str | None = None,
    data_csv: str | None = None,
) -> pd.DataFrame:
    """从行情 CSV 聚合行业日均涨跌幅（factor_cache 无 涨跌幅(%) 特征时的兜底）。"""
    if factor_df.empty or 'dt' not in factor_df.columns:
        return pd.DataFrame()
    try:
        from stock_data import stock_data_path
    except ImportError:
        from factor_gen.stock_data import stock_data_path
    import os

    path = data_csv or (stock_data_path(base_dir) if base_dir else None)
    if not path or not os.path.exists(path):
        return pd.DataFrame()
    dates = pd.to_datetime(factor_df['dt']).dt.normalize().dropna().unique()
    if len(dates) == 0:
        return pd.DataFrame()
    usecols = ['dt', '代码', '涨跌幅(%)']
    try:
        raw = pd.read_csv(path, encoding='utf-8-sig', usecols=usecols, low_memory=False)
    except (ValueError, KeyError):
        return pd.DataFrame()
    raw['dt'] = pd.to_datetime(raw['dt'].astype(str).str[:10]).dt.normalize()
    raw = raw[raw['dt'].isin(dates)]
    if raw.empty:
        return pd.DataFrame()
    pct = raw['涨跌幅(%)'].astype(str).str.replace('%', '', regex=False).str.replace(',', '')
    raw['ret'] = pd.to_numeric(pct, errors='coerce').fillna(0.0) / 100.0
    raw = ensure_industry_column(raw[['dt', '代码', 'ret']], base_dir=base_dir)
    if '行业类型' not in raw.columns:
        return pd.DataFrame()
    daily = raw.groupby(['dt', '行业类型'], as_index=False)['ret'].mean()
    panel = daily.pivot(index='dt', columns='行业类型', values='ret').sort_index()
    panel.index.name = 'dt'
    return panel


def build_sector_momentum_lookup(
    factor_df: pd.DataFrame,
    name_map: dict[str, str],
    window: int,
    *,
    base_dir: str | None = None,
    data_csv: str | None = None,
) -> pd.DataFrame:
    """index=dt, columns=行业名, values=近 window 日板块涨跌幅累计。"""
    panel = build_sector_return_panel(factor_df, name_map)
    if panel.empty:
        panel = build_sector_return_panel_from_stocks(
            factor_df, name_map, base_dir=base_dir,
        )
    if panel.empty:
        panel = build_sector_return_panel_from_stock_csv(
            factor_df, base_dir=base_dir, data_csv=data_csv,
        )
    if panel.empty:
        return panel
    w = max(1, int(window))
    return panel.rolling(w, min_periods=1).sum()


def top_sectors_on_date(
    momentum_lookup: pd.DataFrame,
    signal_dt,
    top_n: int,
) -> list[str]:
    """信号日 T 动量最高的 top_n 个行业名。"""
    if momentum_lookup is None or momentum_lookup.empty:
        return []
    ts = pd.Timestamp(signal_dt).normalize()
    if ts in momentum_lookup.index:
        row = momentum_lookup.loc[ts]
    else:
        prior = momentum_lookup.index[momentum_lookup.index <= ts]
        if len(prior) == 0:
            return []
        row = momentum_lookup.loc[prior[-1]]
    s = pd.to_numeric(row, errors='coerce').dropna()
    if s.empty:
        return []
    n = max(1, min(int(top_n), len(s)))
    return s.nlargest(n).index.tolist()


def ensure_industry_column(
    day_df: pd.DataFrame,
    *,
    base_dir: str | None = None,
) -> pd.DataFrame:
    """保证 day_df 含「行业类型」列。"""
    if '行业类型' in day_df.columns and day_df['行业类型'].notna().any():
        out = day_df.copy()
        out['行业类型'] = out['行业类型'].astype(str)
        return out
    if base_dir is None or '代码' not in day_df.columns or 'dt' not in day_df.columns:
        return day_df
    try:
        from industry_neutralize import get_industry_for_df
    except ImportError:
        from factor_gen.industry_neutralize import get_industry_for_df
    out = day_df.copy()
    out['行业类型'] = get_industry_for_df(out[['dt', '代码']], base_dir).astype(str)
    return out


def apply_sector_momentum_filter(
    day_df: pd.DataFrame,
    signal_dt,
    momentum_lookup: pd.DataFrame,
    config: SectorPostFilterConfig,
    *,
    base_dir: str | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """
    在已算 predicted_future_return 的 day_df 上，保留强势板块成分股。
    若过滤后为空，回退为不过滤（避免无票可选）。
    """
    if not config.enabled or config.window <= 0:
        return day_df, []
    day_df = ensure_industry_column(day_df, base_dir=base_dir)
    if '行业类型' not in day_df.columns:
        return day_df, []

    top_sectors = top_sectors_on_date(momentum_lookup, signal_dt, config.top_n)
    if not top_sectors:
        return day_df, []

    filtered = day_df[day_df['行业类型'].isin(top_sectors)].copy()
    if filtered.empty:
        return day_df, top_sectors
    return filtered, top_sectors
