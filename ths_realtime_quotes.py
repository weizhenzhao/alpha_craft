#!/usr/bin/env python3
"""
获取同花顺 iFinD 实时行情，并按 ths_merge_quotes_basic 的字段映射重命名为中文列名。

默认流程：
  1) 聚宽 jq_stock_fundamentals：拉当日基本面 csv（同花顺不提供财报；仅 --merge-panel 时需要）
  2) 同花顺实时：股票 + 指数行情
  3) 股票：写入按日 xlsx data_daily/jq_daily/行情序列YYYYMMDD_YYYYMMDD.xlsx
     - 与 jqdata_daily.py 输出同路径同文件名，盘后聚宽数据会覆盖实时快照
     - csi800_jq_stock_daily.csv 由 jq_stock_daily.py 统一合并，避免数据源混杂
     指数：直接增量合并到 csi800_jq_index_daily.csv（按日期覆盖，盘后聚宽会再覆盖）
     - 指数只有一只，覆盖风险低；append_index_daily_csv 会覆盖同 trade_date 的行

如需把股票实时数据也合并到大 panel csv，显式传 --merge-panel：
  python ths_realtime_quotes.py --merge-panel
注意：--merge-panel 会把同花顺实时快照直接覆盖聚宽 panel，可能污染日频数据，
      收盘后请务必重跑 jqdata_daily.py + jq_stock_daily.py 恢复一致性。

用法:
  python ths_realtime_quotes.py                             # 默认：股票写 jq_daily xlsx，指数合并 csv
  python ths_realtime_quotes.py --no-fundamentals           # 跳过聚宽基本面拉取（仅 --merge-panel 时需要）
  python ths_realtime_quotes.py --ifind-xlsx                # 股票同时写旧 iFinD同花顺股票日行情/ 目录
  python ths_realtime_quotes.py --merge-panel --no-xlsx     # 股票也合并到 panel（旧行为）
  python ths_realtime_quotes.py --index-out data/中证800.xlsx  # 额外写指数 xlsx
"""

import argparse
import os
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import requests

from ths_merge_quotes_basic import codes as DEFAULT_CODES

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "data_daily"))
from jq_common import (  # noqa: E402
    JQ_FUNDAMENTALS_DIR,
    JQ_INDEX_DAILY_CSV,
    JQ_STOCK_DAILY_CSV,
    JQ_DAILY_DIR,
    append_index_daily_csv,
    append_stock_daily_csv,
    finalize_stock_panel_df,
    jq_daily_xlsx_path,
    jq_fundamentals_csv_path,
    load_trade_days,
    merge_fundamentals_dir_into_panel,
)
from jq_stock_fundamentals import update_fundamentals_for_days  # noqa: E402

pd.set_option('float_format', lambda x: '%.2f' % x)
pd.set_option('display.unicode.ambiguous_as_wide', True)
pd.set_option('display.unicode.east_asian_width', True)
pd.set_option('display.max_columns', 20)
pd.set_option('display.width', 500)

GET_ACCESS_TOKEN_URL = 'https://quantapi.51ifind.com/api/v1/get_access_token'
REALTIME_URL = 'https://quantapi.51ifind.com/api/v1/real_time_quotation'

REFRESH_TOKEN=""

DEFAULT_INDICATORS = (
    'preClose,open,high,low,latest,avgPrice,change,changeRatio,'
    'volume,amount,turnoverRatio,totalCapital,pe_ttm'
)

COL_RENAME = {
    'time': '时间',
    'open': '开盘价(元)',
    'high': '最高价(元)',
    'low': '最低价(元)',
    'latest': '收盘价(元)',  # 实时接口用 latest，无 close
    'avgPrice': '均价(元)',
    'preClose': '前收盘价(元)',
    'change': '涨跌(元)',
    'changeRatio': '涨跌幅(%)',
    'volume': '成交量(万股)',
    'amount': '成交金额(万元)',
    'totalCapital': '总市值(万元)',
    'pe': 'PE市盈率',
    'pe_ttm': 'PE市盈率',
    'turnoverRatio': '换手率(%)',
}

OUTPUT_COL_ORDER = [
    '代码', '时间',
    '开盘价(元)', '最高价(元)', '最低价(元)', '收盘价(元)', '均价(元)', '前收盘价(元)',
    '涨跌(元)', '涨跌幅(%)',
    '成交量(万股)', '成交金额(万元)', '总市值(万元)', 'PE市盈率', '换手率(%)',
]

CODES_INDEX = '000906.SH'
INDICATORS_INDEX = 'open,high,low,latest,change,changeRatio,volume,amount'

COL_RENAME_INDEX = {
    'time': '交易日期',
    'open': '开盘点位',
    'high': '最高点位',
    'low': '最低点位',
    'latest': '收盘价',  # 实时接口用 latest，无 close
    'change': '涨跌',
    'changeRatio': '涨跌幅',
    'volume': '成交量(股)',
    'amount': '成交额(元,CNY)',
}

INDEX_OUTPUT_COL_ORDER = [
    '交易日期', '开盘点位', '最高点位',
    '最低点位', '收盘价', '涨跌', '涨跌幅', '开始日累计涨跌', '开始日累计涨跌幅',
    '成交量(股)', '成交额(元,CNY)',
]

INDEX_HISTORY_FILENAME = '中证800(000906.SH)-历史价格.xlsx'

INDEX_PANEL_COLS = [
    'trade_date', 'open', 'high', 'low', 'close', 'pre_close', 'pct_change', 'volume', 'money',
]


def get_access_token(refresh_token: str) -> str:
    headers = {'Content-Type': 'application/json', 'refresh_token': refresh_token}
    resp = requests.post(url=GET_ACCESS_TOKEN_URL, headers=headers, timeout=30)
    resp.raise_for_status()
    payload = resp.json()
    return payload['data']['access_token']


def _first_value(value):
    if isinstance(value, list):
        return value[0] if value else None
    return value


def parse_realtime_tables(data: dict) -> pd.DataFrame:
    """将 real_time_quotation 返回的 tables 展开为每只股票一行。"""
    tables = data.get('tables') or []
    rows = []
    for item in tables:
        table = (item.get('table') or {}).copy()
        row = {k: _first_value(v) for k, v in table.items()}
        row['thscode'] = item.get('thscode')
        if 'time' in item:
            row['time'] = _first_value(item['time'])
        rows.append(row)
    return pd.DataFrame(rows)


def fetch_realtime_quotes(
    codes: str,
    indicators: str,
    refresh_token: str,
) -> pd.DataFrame:
    access_token = get_access_token(refresh_token)
    headers = {'Content-Type': 'application/json', 'access_token': access_token}
    params = {'codes': codes, 'indicators': indicators,"functionpara": {"Fill": "Previous", "CPS": "2"}}
    resp = requests.post(url=REALTIME_URL, json=params, headers=headers, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    if data.get('errorcode', 0) != 0:
        raise RuntimeError(f"实时行情接口错误: {data.get('errmsg', data)}")
    return parse_realtime_tables(data)


def normalize_units(df: pd.DataFrame) -> pd.DataFrame:
    """与 ths_merge_quotes_basic 保持一致的数量级处理。"""
    out = df.copy()
    if '总市值(万元)' in out.columns:
        out['总市值(万元)'] = pd.to_numeric(out['总市值(万元)'], errors='coerce').fillna(0) / 10000.0
    if '成交量(万股)' in out.columns:
        out['成交量(万股)'] = pd.to_numeric(out['成交量(万股)'], errors='coerce').fillna(0) / 100.0
    if '成交金额(万元)' in out.columns:
        out['成交金额(万元)'] = pd.to_numeric(out['成交金额(万元)'], errors='coerce').fillna(0) / 10000.0
    return out


def rename_realtime_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.rename(columns=COL_RENAME)
    if 'thscode' in out.columns:
        out = out.rename(columns={'thscode': '代码'})
    return out


def rename_index_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.rename(columns=COL_RENAME_INDEX)
    if '交易日期' in out.columns:
        out['交易日期'] = pd.to_datetime(out['交易日期']).dt.strftime('%Y-%m-%d')
    return out


def format_index_like_history(df: pd.DataFrame) -> pd.DataFrame:
    """按 ths_merge_quotes_basic 与历史价格 xlsx 相同格式整理指数行。"""
    out = df.copy()
    out['开始日累计涨跌'] = 0
    out['开始日累计涨跌幅'] = 0
    out['成交量(股)'] = pd.to_numeric(out['成交量(股)'], errors='coerce').fillna(0) * 100
    out['涨跌幅'] = pd.to_numeric(out['涨跌幅'], errors='coerce').round(2).astype(str) + '%'
    for col in ('开盘点位', '最高点位', '最低点位', '收盘价', '涨跌'):
        out[col] = pd.to_numeric(out[col], errors='coerce').round(2)
    out['成交量(股)'] = out['成交量(股)'].apply(
        lambda x: format(int(x), ',d') if pd.notna(x) else ''
    )
    out['成交额(元,CNY)'] = pd.to_numeric(out['成交额(元,CNY)'], errors='coerce').fillna(0).astype(int)
    return out[[c for c in INDEX_OUTPUT_COL_ORDER if c in out.columns]]


def ths_index_to_jq_panel(df_index: pd.DataFrame) -> pd.DataFrame:
    """同花顺指数实时一行（rename_index_columns 后）→ csi800_jq_index_daily.csv 列。"""
    if df_index.empty:
        return pd.DataFrame(columns=INDEX_PANEL_COLS)

    row = df_index.iloc[0]
    trade_date = pd.to_datetime(row['交易日期'], errors='coerce').strftime('%Y-%m-%d')
    close = float(pd.to_numeric(row['收盘价'], errors='coerce'))
    change = float(pd.to_numeric(row['涨跌'], errors='coerce'))
    pre_close = close - change

    chg_ratio = pd.to_numeric(row.get('涨跌幅'), errors='coerce')
    if pd.notna(chg_ratio):
        pct_change = float(chg_ratio) / 100.0
    elif pre_close not in (0, None):
        pct_change = close / pre_close - 1
    else:
        pct_change = None

    # 与 format_index_like_history 一致：实时接口 volume 需 ×100 才与 jq 指数 CSV 单位（股）对齐
    volume = pd.to_numeric(row.get('成交量(股)'), errors='coerce')
    if pd.notna(volume):
        volume = float(volume) * 100.0
    money = pd.to_numeric(row.get('成交额(元,CNY)'), errors='coerce')

    return pd.DataFrame([{
        'trade_date': trade_date,
        'open': float(pd.to_numeric(row['开盘点位'], errors='coerce')),
        'high': float(pd.to_numeric(row['最高点位'], errors='coerce')),
        'low': float(pd.to_numeric(row['最低点位'], errors='coerce')),
        'close': close,
        'pre_close': pre_close,
        'pct_change': pct_change,
        'volume': volume,
        'money': float(money) if pd.notna(money) else None,
    }], columns=INDEX_PANEL_COLS)


def prefetch_jq_fundamentals(
    trade_days: list[str],
    *,
    fundamentals_dir: Path,
    jq_user: str | None,
    jq_password: str | None,
    force: bool = False,
) -> int:
    """合并 panel 前：用 jq_stock_fundamentals 补齐缺失日基本面 csv。"""
    if not trade_days:
        return 0

    if force:
        missing = list(trade_days)
    else:
        missing = [
            d for d in trade_days
            if not jq_fundamentals_csv_path(d, fundamentals_dir).is_file()
        ]

    if not missing:
        print(f'基本面 csv 已存在: {", ".join(trade_days)}，跳过 jq_stock_fundamentals', flush=True)
        return 0

    print('=' * 60)
    print('[1/3] 聚宽基本面（jq_stock_fundamentals）')
    print('=' * 60)
    print(f'待拉取: {", ".join(missing)}', flush=True)
    return update_fundamentals_for_days(
        missing,
        output_dir=fundamentals_dir,
        jq_user=jq_user,
        jq_password=jq_password,
    )


def merge_stock_into_panel(
    df_stock: pd.DataFrame,
    *,
    panel_csv: Path,
    merge_fundamentals: bool = True,
    fundamentals_dir: Path | None = None,
) -> tuple[Path, int, pd.Timestamp]:
    """股票 iFinD 实时行情 → 增量写入 csi800_jq_stock_daily.csv。"""
    if df_stock.empty:
        raise ValueError('股票行情为空，无法合并 panel')

    panel = finalize_stock_panel_df(df_stock.copy())
    if '时间' in panel.columns:
        trade_days = sorted(panel['dt'].dt.strftime('%Y-%m-%d').unique())
    else:
        trade_days = []

    if merge_fundamentals and trade_days:
        fund_dir = fundamentals_dir or JQ_FUNDAMENTALS_DIR
        if fund_dir.is_dir():
            print(f'合并基本面: {fund_dir}', flush=True)
            panel = merge_fundamentals_dir_into_panel(
                panel, fund_dir, trade_days=trade_days,
            )
        else:
            print(f'警告: 基本面目录不存在 {fund_dir}，跳过基本面合并', flush=True)

    out_path, total_rows, max_dt = append_stock_daily_csv(panel, panel_csv)
    return out_path, total_rows, max_dt


def prepend_index_history(df_new: pd.DataFrame, index_path: str) -> None:
    """将当日指数实时行情插入历史文件首行（与 merge 脚本一致）。"""
    if os.path.exists(index_path):
        df_old = pd.read_excel(index_path)
        if not df_old.empty and '交易日期' in df_old.columns:
            latest_date = str(df_new['交易日期'].iloc[0])
            df_old['交易日期'] = pd.to_datetime(
                df_old['交易日期'].astype(str).str[:10], errors='coerce'
            ).dt.strftime('%Y-%m-%d')
            df_old = df_old[df_old['交易日期'] != latest_date]
        df_out = pd.concat([df_new, df_old], ignore_index=True)
    else:
        df_out = df_new
    os.makedirs(os.path.dirname(index_path) or '.', exist_ok=True)
    df_out.to_excel(index_path, index=False)


def main() -> pd.DataFrame:
    parser = argparse.ArgumentParser(
        description='同花顺实时行情 → jq_daily 按日 xlsx（默认）；可选 --merge-panel 合并 panel'
    )
    parser.add_argument('--codes', type=str, default=DEFAULT_CODES, help='股票代码，逗号分隔')
    parser.add_argument('--indicators', type=str, default=DEFAULT_INDICATORS, help='指标字段，逗号分隔')
    parser.add_argument('--refresh-token', type=str, default=REFRESH_TOKEN, help='iFinD refresh_token')
    parser.add_argument('--out', type=str, default=None,
                        help='股票 xlsx 输出路径；默认 data_daily/jq_daily/行情序列YYYYMMDD_YYYYMMDD.xlsx')
    parser.add_argument('--ifind-xlsx', action='store_true',
                        help='同时写旧 iFinD同花顺股票日行情/ 目录（兼容历史习惯）')
    parser.add_argument('--codes-index', type=str, default=CODES_INDEX, help='指数代码，默认中证800')
    parser.add_argument('--index-out', type=str, default=None,
                        help='指数 xlsx 输出路径（可选）；指定时才写 xlsx，否则只合并到 csi800_jq_index_daily.csv')
    parser.add_argument('--no-unit-normalize', action='store_true', help='不做成交量/金额/市值单位换算')
    parser.add_argument('--skip-index', action='store_true', help='不拉指数、不更新指数文件/panel')
    parser.add_argument('--merge-panel', action='store_true', default=False,
                        help='增量合并到 csi800_jq_stock_daily.csv（默认关闭；会污染日频 panel，慎用）')
    parser.add_argument('--no-merge-panel', action='store_false', dest='merge_panel',
                        help='不写入聚宽 panel csv（默认行为）')
    parser.add_argument('--panel-csv', type=str, default=None,
                        help='股票 panel 路径，默认 data/csi800_jq_stock_daily.csv')
    parser.add_argument('--index-csv', type=str, default=None,
                        help='指数 panel 路径，默认 data/csi800_jq_index_daily.csv')
    parser.add_argument('--no-xlsx', action='store_true', help='不输出股票/指数 xlsx')
    parser.add_argument('--no-fundamentals', action='store_true',
                        help='不跑 jq_stock_fundamentals，合并 panel 时也不附加基本面')
    parser.add_argument('--force-fundamentals', action='store_true',
                        help='即使当日基本面 csv 已存在也重新拉取')
    parser.add_argument('--fundamentals-dir', type=str, default=None,
                        help='基本面目录，默认 data_daily/jq_fundamentals')
    parser.add_argument('--jq-user', default=os.environ.get('JQ_USER'),
                        help='聚宽账号（基本面拉取用）')
    parser.add_argument('--jq-password', default=os.environ.get('JQ_PASSWORD'),
                        help='聚宽密码（基本面拉取用）')
    parser.add_argument('--trade-date', type=str, default=None,
                        help='交易日 YYYY-MM-DD，默认今天（若非交易日则取最近一个交易日）')
    args = parser.parse_args()

    base_dir = str(ROOT)
    trade_date = args.trade_date or date.today().strftime('%Y-%m-%d')
    all_days = load_trade_days('2014-01-01', trade_date, source='jq')
    if trade_date not in all_days and all_days:
        trade_date = all_days[-1]
        print(f'非交易日，使用最近交易日: {trade_date}', flush=True)
    trade_days = [trade_date]

    if args.merge_panel:
        print('警告: --merge-panel 会把同花顺实时快照直接覆盖聚宽 panel，可能污染日频数据。', flush=True)
        print('       收盘后请重跑 jqdata_daily.py + jq_stock_daily.py 恢复一致性。', flush=True)
        if not args.no_fundamentals:
            fund_dir = Path(args.fundamentals_dir) if args.fundamentals_dir else JQ_FUNDAMENTALS_DIR
            rc = prefetch_jq_fundamentals(
                trade_days,
                fundamentals_dir=fund_dir,
                jq_user=args.jq_user,
                jq_password=args.jq_password,
                force=args.force_fundamentals,
            )
            if rc != 0:
                print('错误: jq_stock_fundamentals 失败，中止（可用 --no-fundamentals 跳过）')
                raise SystemExit(rc)

    print('=' * 60)
    print('[2/3] 同花顺实时行情（ths_realtime_quotes）')
    print('=' * 60)
    print('获取股票实时行情...')
    df = fetch_realtime_quotes(args.codes, args.indicators, args.refresh_token)
    if df.empty:
        print('股票无数据返回')
    else:
        df = rename_realtime_columns(df)
        if not args.no_unit_normalize:
            df = normalize_units(df)
        df = df[[c for c in OUTPUT_COL_ORDER if c in df.columns]]
        print(df)

        if not args.no_xlsx:
            # 默认写到 data_daily/jq_daily/（与 jqdata_daily.py 同路径同文件名）
            # 盘后聚宽数据会覆盖实时快照，保证 panel 数据源单一
            out_path = args.out or str(jq_daily_xlsx_path(trade_date, JQ_DAILY_DIR))
            os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
            df.to_excel(out_path, index=False)
            print(f'\n股票行情已保存: {out_path}')

            # 兼容旧习惯：同时写 iFinD同花顺股票日行情/
            if args.ifind_xlsx:
                today_str = pd.Timestamp(trade_date).strftime('%Y%m%d')
                ifind_out = os.path.join(base_dir, 'iFinD同花顺股票日行情', f'行情序列{today_str}_{today_str}.xlsx')
                os.makedirs(os.path.dirname(ifind_out) or '.', exist_ok=True)
                df.to_excel(ifind_out, index=False)
                print(f'同时写入旧目录: {ifind_out}')

        if args.merge_panel:
            panel_csv = Path(args.panel_csv) if args.panel_csv else JQ_STOCK_DAILY_CSV
            print('\n' + '=' * 60)
            print('[3/3] 增量合并股票 panel')
            print('=' * 60)
            print(f'目标: {panel_csv}')
            out_panel, total_rows, max_dt = merge_stock_into_panel(
                df,
                panel_csv=panel_csv,
                merge_fundamentals=not args.no_fundamentals,
                fundamentals_dir=Path(args.fundamentals_dir) if args.fundamentals_dir else None,
            )
            print(
                f'  已写入 {out_panel}（共 {total_rows} 行，'
                f'末日 {pd.Timestamp(max_dt).date() if pd.notna(max_dt) else "N/A"}）'
            )

    if not args.skip_index:
        print('\n获取指数实时行情...')
        df_index_raw = fetch_realtime_quotes(args.codes_index, INDICATORS_INDEX, args.refresh_token)
        if df_index_raw.empty:
            print('指数无数据返回')
            return df

        df_index_named = rename_index_columns(df_index_raw)

        # 指数直接合并到 csi800_jq_index_daily.csv（按日期覆盖，盘后聚宽会再覆盖）
        # append_index_daily_csv 会覆盖同 trade_date 的行，不会产生重复
        df_index_panel = ths_index_to_jq_panel(df_index_named)
        if df_index_panel.empty:
            print('指数 panel 为空，跳过 csi800_jq_index_daily.csv')
        else:
            index_csv = Path(args.index_csv) if args.index_csv else JQ_INDEX_DAILY_CSV
            print(f'\n增量合并指数 panel → {index_csv}')
            print(df_index_panel.to_string(index=False))
            out_csv = append_index_daily_csv(df_index_panel, index_csv)
            print(f'  已写入 {out_csv}')

        # 可选：写 xlsx（--index-out 指定路径时才写）
        if not args.no_xlsx and args.index_out:
            df_index_xlsx = format_index_like_history(df_index_named)
            print(df_index_xlsx)
            prepend_index_history(df_index_xlsx, args.index_out)
            print(f'\n指数行情已更新: {args.index_out}')

    return df


if __name__ == '__main__':
    main()
