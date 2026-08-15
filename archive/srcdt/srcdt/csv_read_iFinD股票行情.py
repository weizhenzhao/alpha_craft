
import os
from tqdm import tqdm
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

import warnings
warnings.filterwarnings("ignore")

equd_folder = [
    "../iFinD同花顺股票日行情",
]


def _read_one_excel(file_path):
    """单文件读取，供多进程调用。"""
    df = pd.read_excel(file_path, engine="openpyxl")
    return df[df["代码"] != ""]


def main():
    file_paths = []
    for folditem in equd_folder:
        if not os.path.isdir(folditem):
            continue
        for file_name in os.listdir(folditem):
            if file_name.endswith(".xlsx"):
                file_paths.append(os.path.join(folditem, file_name))

    if not file_paths:
        print("未找到 .xlsx 文件")
        return

    n_workers = min(8, os.cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        df_list = list(tqdm(
            executor.map(_read_one_excel, file_paths),
            total=len(file_paths),
            desc="读取Excel",
        ))

    df_tol = pd.concat(df_list, ignore_index=True)
    df_tol = df_tol.reset_index(drop=True)
    out_path = "../data/iFinD_stock_tol.csv"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df_tol.to_csv(out_path, encoding="utf-8-sig")
    print(f"已保存 {len(df_tol)} 行到 {out_path}")


if __name__ == "__main__":
    main()