import os
from tqdm import tqdm
import pandas as pd


# 指定文件夹路径
folder_path = '基本面资料/'
df_list = []
for file_name in tqdm(os.listdir(folder_path)):
    # 检查文件是否是Excel文件（这里以.xlsx为例，也可以根据需要添加其他Excel文件格式如.xls等）
    if file_name.endswith('.xlsx'):
        # 构造文件的完整路径
        file_path = os.path.join(folder_path, file_name)
        print(file_name)
        date_tmp = file_name.partition('-')[2].partition('.')[0] 
        date_tmp = date_tmp[:6]
        # 使用pandas读取Excel文件
        df = pd.read_excel(file_path)
        df.rename(columns=lambda x: x[:5], inplace=True)
        df = df[df['证券名称']!='']
        df['date'] = date_tmp
        df_list.append(df)         
df_tol = pd.concat(df_list)

df_tol = df_tol.reset_index(drop=True)




df_stock_300 = pd.read_excel(r'iFinD_data/中证800(000906.SH)-最新成分-成分列表.xlsx') 
df_stock_300 = df_stock_300[df_stock_300['证券简称']!=''].dropna(subset=['证券代码'])

# 2. 生成关键词集合（关键优化：去重 + set） 
# 原代码用 list，查找复杂度 O(n)；set 查找复杂度 O(1)
keywords = set(df_stock_300['证券代码'].str[:6].unique())


df_tol = df_tol[df_tol['证券代码'].str[:6].isin(keywords)]

df_tol.to_csv('iFinD_data/iFinD_stock_basic_tol.csv',encoding='utf-8-sig') 