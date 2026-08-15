import pandas as pd

new_path= "../iFinD同花顺股票日行情/行情序列20260313_20260313.xlsx"
source_path="../data/iFinD_stock_tol.csv"

new_pd= pd.read_excel(new_path)
source_pd = pd.read_csv(source_path,encoding='utf-8-sig')

df_tol = pd.concat([source_pd,new_pd])

df_tol = df_tol.reset_index(drop=True)
df_tol.to_csv('../data/iFinD_stock_tol_new.csv',encoding='utf-8-sig') 