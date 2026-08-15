import pandas as pd
import numpy as np
import os
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor

import warnings
warnings.filterwarnings("ignore")

# 1. 数据读取
df_tol = pd.read_csv("../data/iFinD_stock_tol.csv")
df_tol = df_tol.dropna(subset=["代码"])
df_tol = df_tol.sort_values("时间")

# 统一“时间”口径为 YYYY-MM-DD，与“历史成分.xlsx”里的“日期”字符串口径一致
# 否则会出现 groupby("时间") 的 key 形如 "2023-12-11 00:00:00"，而 change_set 只有 "2023-12-11"，
# 导致纳入/剔除更新无法触发，从而成分校验失效。
df_tol["时间"] = df_tol["时间"].astype(str).str[:10]

df_stock_300 = pd.read_excel(r"../data/中证800(000906.SH)-最新成分-20140616.xlsx")
df_stock_300 = df_stock_300[df_stock_300["证券简称"] != ""].dropna(subset=["证券代码"])
keywords = set(df_stock_300["证券代码"].str[:6].unique())

df_stock_300_hist = pd.read_excel(r"../data/中证800(000906.SH)-历史成分.xlsx")
df_stock_300_hist = df_stock_300_hist[df_stock_300_hist["证券名称"] != ""]
df_stock_300_hist_by = df_stock_300_hist.groupby("日期")
change_set = set(df_stock_300_hist_by.groups.keys())  # set 查找 O(1)




# 逐日校对中证800的成分（优化：用 group 直接过滤，避免每次全表扫描 df_tol）
df_tol_tmp_list = []
for date, group in tqdm(df_tol.groupby("时间"), desc="校对成分"):
    if date in change_set:
        group_hist = df_stock_300_hist_by.get_group(date)
        codes = group_hist["证券代码"].str[:6]
        types = group_hist["调整类型"]
        for code, t in zip(codes, types):
            if t == "剔除":
                keywords.discard(code)
            elif t == "纳入":
                keywords.add(code)

    df_tol_tmp = group[group["代码"].str[:6].isin(keywords)]
    df_tol_tmp_list.append(df_tol_tmp)


df_tol = pd.concat(df_tol_tmp_list)



df_tol = df_tol[
    [
        "代码", "简称", "时间", "开盘价(元)", "最高价(元)", "最低价(元)", "收盘价(元)",
        "均价(元)", "前收盘价(元)", "涨跌(元)", "涨跌幅(%)", "成交量(万股)", "成交金额(万元)",
        "总市值(万元)", "PE市盈率", "换手率(%)",
    ]
]


def _read_basic_excel(args):
    """单文件读取基本面，供多进程调用。"""
    file_path, file_name = args
    date_tmp = file_name.partition("-")[2].partition(".")[0][:6]
    df = pd.read_excel(file_path, engine="openpyxl")

    df.rename(columns=lambda x: x[:5], inplace=True)
    df.columns = df.columns.str.replace('\n', '') 
    df['总市值'] =df['总市值[']
    df['净利润'] =df['净利润[']
    df['净资产'] =df['净资产（母']
    df['市净率'] =df['市净率(P']
    df = df.drop(columns=['总市值[', '净利润[', '净资产（母', '市净率(P'])
    df = df[df["证券名称"] != ""]
    df["date"] = date_tmp
    return df


folder_path = "../基本面资料/"
file_args = [
    (os.path.join(folder_path, fn), fn)
    for fn in os.listdir(folder_path)
    if fn.endswith(".xlsx")
]
n_workers = min(8, os.cpu_count() or 4)
with ProcessPoolExecutor(max_workers=n_workers) as executor:
    df_list = list(tqdm(
        executor.map(_read_basic_excel, file_args),
        total=len(file_args),
        desc="读取基本面",
    ))
df_tol_basic = pd.concat(df_list)

df_tol_basic = df_tol_basic.reset_index(drop=True)
df_tol_basic = df_tol_basic.fillna(0)
df_tol_basic = df_tol_basic[df_tol_basic["证券代码"].str[:6].isin(keywords)]

df_tol["month"] = df_tol["时间"].str[:4] + df_tol["时间"].str[5:7]
# 用 6 位代码 merge，兼容 代码/证券代码 格式差异
df_tol["_code6"] = df_tol["代码"].str[:6]
df_tol_basic["_code6"] = df_tol_basic["证券代码"].str[:6]
df_tol = pd.merge(
    df_tol, df_tol_basic,
    how="left",
    left_on=["month", "_code6"],
    right_on=["date", "_code6"],
)
df_tol = df_tol.drop(columns=["_code6", "date"], errors="ignore")
df_tol['dt'] = pd.to_datetime(df_tol['时间'].str[:10], format='%Y-%m-%d')

# 2. 筛选 2020-01-01 及之后的行
df_tol = df_tol[df_tol['dt'] >= '2014-06-16']

print(f"---------------共有 {df_tol['代码'].nunique()} 只股票-------------------")


df_tol.to_csv("../data/getMktEqud_iFinD_all.csv", encoding='utf-8-sig', index=False)