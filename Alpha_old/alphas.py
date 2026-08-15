
import pandas as pd
from multiprocessing import Pool
from datas import *
import os
import traceback
import time
from typing import List
from log_config import get_logger
logger = get_logger(__name__)   # 模块名当 logger 名，定位方便

class Alphas(object):
    def __init__(self, df_data):
        pass

    @classmethod
    def calc_alpha(cls, path, func, data):
        try:
            t1 = time.time()
            res = func(data)
            res.to_csv(path)
            t2 = time.time()
            logger.info(f"Factory {os.path.splitext(os.path.basename(path))[0]} time {t2-t1}")
            # print(f"Factory {os.path.splitext(os.path.basename(path))[0]} time {t2-t1}")
        except Exception as e:
            logger.info(f"generate {path} error!!!")
            # print(f"generate {path} error!!!")
            traceback.print_exc()

    @classmethod
    def get_stocks_data(cls, year, list_assets, benchmark):
        # list_assets,df_asserts = get_zz500_stocks(f'{year}-01-01')
        yer = int(year)
        start_time = f'{yer-1}-01-01'
        end_time = f'{yer+1}-01-01'

        index_path = 'index'
        df = pd.read_csv(f'{index_path}/{benchmark}.csv')
        bm_data =  df[(df['date'] >= start_time) & (df['date'] <= end_time)]

        # 修改列名
        bm_data = bm_data.rename(columns={
            "date": "benchmark_date", 
            "open": "benchmark_open", 
            "close": "benchmark_close", 
            "high": "benchmark_high", 
            "low": "benchmark_low", 
            "volume": "benchmark_vol"})

        data_path = 'data'

        # 从本地保存的数据中读出需要的股票日数据
        list_all = []
        for c in list_assets:
            df = pd.read_csv(f'{data_path}/{c}.csv')
            df['asset'] = c
            df = df[(df['日期'] >= start_time) & (df['日期'] <= end_time)]
            df = df.merge(bm_data, how='outer', left_on='日期', right_on='benchmark_date')
            list_all.append(df)
            
        print(len(list_all))

        # 所有股票日数据拼接成一张表
        df_all = pd.concat(list_all)
            
        # 修改列名
        df_all = df_all.rename(columns={
            "TRADE_DT": "date", 
            "S_DQ_OPEN": "open", 
            "S_DQ_CLOSE": "close", 
            "S_DQ_HIGH": "high", 
            "S_DQ_LOW": "low", 
            "S_DQ_VOLUME": "volume", 
            "S_DQ_AMOUNT": "amount",
            "S_DQ_PCTCHANGE": "pctChg"})
        # 计算平均成交价
        df_all['vwap'] =  df_all['S_DQ_AVGPRICE']
        # df_all['turnover']  = df_all['turnover']/100

        # 返回计算因子需要的列
        df_all = df_all.reset_index()
        df_all = df_all[['asset','date', "open", "close", "high", "low", "volume", "amount", 'vwap', "pctChg", 'turnover', 'benchmark_open', 'benchmark_close']]
        # ddu = df_all[df_all.duplicated()]
        df_all=df_all[df_all['asset'].notnull()]
        return df_all.pivot(index='date', columns='asset') 
    
    @classmethod
    def prepare_stock_panel_wd(cls,
        data_root: str = "./data",
        year: str = '2025'
    ) -> pd.DataFrame:
        """
        读取 Wind 日线 CSV，按指定基准股补全其余股票交易日历，
        整理成因子面板格式并保存到 CSV。

        Parameters
        ----------
        data_root : str
            根目录，其下应存在子目录 data_source/A50-44-data.csv
        target_stock_code : str
            作为基准的股票代码
        out_csv : str
            输出文件路径

        Returns
        -------
        pd.DataFrame
            整理好的面板数据（MultiIndex 列）
        """
        # 1. 读取数据
        source_csv_path = os.path.join(data_root, "data_source", "A50-44-data.csv")  # 万得
        target_csv_path = os.path.join(data_root, "data_source", "000300.SH.csv")
        stock_data = pd.read_csv(source_csv_path)# 其余股票
        target_df = pd.read_csv(target_csv_path) # 基准
        stock_data['TRADE_DT']  = pd.to_datetime(stock_data['TRADE_DT'],format='%Y%m%d')
        target_df['TRADE_DT']  = pd.to_datetime(target_df['TRADE_DT'],format='%Y%m%d')
        year = int(year)
        stock_data = stock_data[(stock_data['TRADE_DT'] >= f'{year-3}0101') & (stock_data['TRADE_DT'] <= f'{year+1}0101')]
        target_df = target_df[(target_df['TRADE_DT'] >= f'{year-3}0101') & (target_df['TRADE_DT'] <= f'{year+1}0101')]
        # 2. 拆分基准股 & 其余股票
        dfs = {code: grp for code, grp in stock_data.groupby("S_INFO_WINDCODE")}
        source_list = list(dfs.values())                

        # 3. 基准列重命名
        target_df = target_df.rename(columns={
            "TRADE_DT": "benchmark_date",
            "S_DQ_OPEN": "benchmark_open",
            "S_DQ_CLOSE": "benchmark_close",
            "S_DQ_HIGH": "benchmark_high",
            "S_DQ_LOW": "benchmark_low",
            "S_DQ_VOLUME": "benchmark_vol"
        })

        # 4. 其余股票与基准 outer-join
        joined_list = []
        for df in source_list:
            df = df.merge(
                target_df[[
                    "benchmark_date",
                    "benchmark_open",
                    "benchmark_close",
                    "benchmark_high",
                    "benchmark_low",
                    "benchmark_vol"
                ]],
                how="outer",
                left_on="TRADE_DT",
                right_on="benchmark_date"
            )
            joined_list.append(df)

        # 5. 合并所有股票
        panel = pd.concat(joined_list, ignore_index=True)

        # 6. 统一列名 & 计算 vwap
        panel = panel.rename(columns={
            "TRADE_DT": "date",
            "S_DQ_OPEN": "open",
            "S_DQ_CLOSE": "close",
            "S_DQ_HIGH": "high",
            "S_DQ_LOW": "low",
            "S_DQ_VOLUME": "volume",
            "S_DQ_AMOUNT": "amount",
            "S_DQ_PCTCHANGE": "pctChg"
        })
        panel["vwap"] = panel["S_DQ_AVGPRICE"]
        panel["asset"] = panel["S_INFO_WINDCODE"]

        # 7. 整理成面板格式
        panel = panel[["asset", "date", "open", "close", "high",
                    "low", "volume", "amount", "vwap", "pctChg",
                    "benchmark_open", "benchmark_close"]]
        panel = panel.pivot(index="date", columns="asset")

        return panel
    

    @classmethod
    def prepare_stock_panel_tl(cls,
        data_root: str = "./data",
        year: str = '2025'
    ) -> pd.DataFrame:
        """
        读取 Wind 日线 CSV，按指定基准股补全其余股票交易日历，
        整理成因子面板格式并保存到 CSV。

        Parameters
        ----------
        data_root : str
            根目录，其下应存在子目录 data_source/A50-44-data.csv
        target_stock_code : str
            作为基准的股票代码
        out_csv : str
            输出文件路径

        Returns
        -------
        pd.DataFrame
            整理好的面板数据（MultiIndex 列）
        """
        # 1. 读取数据
        source_csv_path = os.path.join(data_root, "data_source", "getMktEqud_a50_0919_new.csv")
        target_csv_path = os.path.join(data_root, "data_source", "getMktIdxd_沪深300_new.csv")
        stock_data = pd.read_csv(source_csv_path)# 其余股票
        target_df = pd.read_csv(target_csv_path) # 基准
        stock_data['tradeDate']  = pd.to_datetime(stock_data['tradeDate'],format='%Y-%m-%d')
        target_df['tradeDate']  = pd.to_datetime(target_df['tradeDate'],format='%Y-%m-%d')
        year = int(year)
        stock_data = stock_data[(stock_data['tradeDate'] >= f'{year-3}0101') & (stock_data['tradeDate'] <= f'{year+1}0101')]
        target_df = target_df[(target_df['tradeDate'] >= f'{year-3}0101') & (target_df['tradeDate'] <= f'{year+1}0101')]
        
        stock_data['openPrice'] = stock_data['openPrice'] * stock_data['accumAdjFactor']
        stock_data['closePrice'] = stock_data['closePrice'] * stock_data['accumAdjFactor']
        stock_data['highestPrice'] = stock_data['highestPrice'] * stock_data['accumAdjFactor']
        stock_data['lowestPrice'] = stock_data['lowestPrice'] * stock_data['accumAdjFactor']
        
        stock_data['openPrice'] = stock_data['openPrice'].round(2)
        stock_data['closePrice'] = stock_data['closePrice'].round(2)
        stock_data['highestPrice'] = stock_data['highestPrice'].round(2)
        stock_data['lowestPrice'] = stock_data['lowestPrice'].round(2)
        
                
        # 2. 拆分基准股 & 其余股票
        dfs = {code: grp for code, grp in stock_data.groupby("secID")}
        source_list = list(dfs.values())                

        # 3. 基准列重命名
        target_df = target_df.rename(columns={
            "tradeDate": "benchmark_date",
            "openIndex": "benchmark_open",
            "closeIndex": "benchmark_close",
            "highestIndex": "benchmark_high",
            "lowestIndex": "benchmark_low"
            # "turnoverVol": "benchmark_vol"
        })

        # 4. 其余股票与基准 outer-join
        joined_list = []
        for df in source_list:
            df = df.merge(
                target_df[[
                    "benchmark_date",
                    "benchmark_open",
                    "benchmark_close",
                    "benchmark_high",
                    "benchmark_low"
                    # "benchmark_vol"
                ]],
                how="outer",
                left_on="tradeDate",
                right_on="benchmark_date"
            )
            joined_list.append(df)

        # 5. 合并所有股票
        panel = pd.concat(joined_list, ignore_index=True)

        # 6. 统一列名 & 计算 vwap
        panel = panel.rename(columns={
            "tradeDate": "date",
            "openPrice": "open",
            "closePrice": "close",
            "highestPrice": "high",
            "lowestPrice": "low",
            "turnoverVol": "volume",
            "turnoverValue": "amount",
            "chgPct": "pctChg",
            "turnoverRate": "turnover"
        })
        panel["asset"] = panel["secID"]
        # 计算平均成交价
        panel['vwap'] =  panel.amount / panel.volume
        panel['turnover']  = panel['turnover']

        # 7. 整理成面板格式
        panel = panel[['asset','date', "open", "close", "high", "low", "volume", "amount", 'vwap', "pctChg", 'turnover', 'benchmark_open', 'benchmark_close','industryName1','industryName2','industryName3']]
        panel = panel[panel['asset'].notnull()]
        panel = panel.pivot(index="date", columns="asset")
        print(panel.head(100))

        return panel


    @classmethod
    def prepare_stock_panel_iFinD(cls,
        data_root: str = "./data",
        year: str = '2025'
    ) -> pd.DataFrame:
        """
        读取 Wind 日线 CSV，按指定基准股补全其余股票交易日历，
        整理成因子面板格式并保存到 CSV。

        Parameters
        ----------
        data_root : str
            根目录，其下应存在子目录 data_source/A50-44-data.csv
        target_stock_code : str
            作为基准的股票代码
        out_csv : str
            输出文件路径

        Returns
        -------
        pd.DataFrame
            整理好的面板数据（MultiIndex 列）
        """
        # 1. 读取数据
        source_csv_path = os.path.join(data_root, "data_source", "getMktEqud_iFinD_all.csv")
        target_csv_path = os.path.join(data_root, "data_source", "中证800(000906.SH)-历史价格.xlsx")
        stock_data = pd.read_csv(source_csv_path)# 其余股票
        del stock_data['date']
        target_df = pd.read_excel(target_csv_path) # 基准
        target_df = target_df[target_df['开盘点位']!=""]
        target_df = target_df.dropna(subset=['开盘点位'])
        stock_data['时间'] = stock_data['时间'].str[:10]
        stock_data['时间']  = pd.to_datetime(stock_data['时间'],format='%Y-%m-%d')
        target_df['交易日期']  = pd.to_datetime(target_df['交易日期'],format='%Y-%m-%d')
        year = int(year)
        stock_data = stock_data[(stock_data['时间'] >= f'20140101') & (stock_data['时间'] <= f'{year+3}0101')]
        target_df = target_df[(target_df['交易日期'] >= f'20140101') & (target_df['交易日期'] <= f'{year+3}0101')]
        
        
        stock_data = stock_data[stock_data['开盘价(元)']!='--']
        stock_data = stock_data[stock_data['成交量(万股)']!='--']
        stock_data = stock_data[stock_data['换手率(%)']!='--']
        stock_data['openPrice'] = stock_data['开盘价(元)'].astype(float)
        stock_data['closePrice'] = stock_data['收盘价(元)'].astype(float) 
        stock_data['highestPrice'] = stock_data['最高价(元)'].astype(float) 
        stock_data['lowestPrice'] = stock_data['最低价(元)'].astype(float)
        stock_data['volume'] = stock_data['成交量(万股)'].astype(float)
        stock_data['amount'] = stock_data["成交金额(万元)"].astype(float)        
        stock_data['pctChg'] = stock_data["涨跌幅(%)"].astype(float)   
        stock_data['turnover'] = stock_data["换手率(%)"].astype(float)     
        
        print(stock_data.head(10))      
        # stock_data['openPrice'] = stock_data['openPrice'].round(2)
        # stock_data['closePrice'] = stock_data['closePrice'].round(2)
        # stock_data['highestPrice'] = stock_data['highestPrice'].round(2)
        # stock_data['lowestPrice'] = stock_data['lowestPrice'].round(2)
        
                
        # 2. 拆分基准股 & 其余股票
        dfs = {code: grp for code, grp in stock_data.groupby("代码")}
        source_list = list(dfs.values())                

        # 3. 基准列重命名
        
        target_df['开盘点位'] = target_df["开盘点位"].str.replace(',', '').astype(float)   
        target_df['收盘价'] = target_df["收盘价"].str.replace(',', '').astype(float)   
        target_df['最高点位'] = target_df["最高点位"].str.replace(',', '').astype(float)  
        target_df['最低点位'] = target_df["最低点位"].str.replace(',', '').astype(float)  
        
        target_df = target_df.rename(columns={
            "交易日期": "benchmark_date",
            "开盘点位": "benchmark_open",
            "收盘价": "benchmark_close",
            "最高点位": "benchmark_high",
            "最低点位": "benchmark_low"
            # "turnoverVol": "benchmark_vol"
        })
        print(target_df.head(10))
        


        # 4. 其余股票与基准 outer-join
        joined_list = []
        for df in source_list:
            df = df.merge(
                target_df[[
                    "benchmark_date",
                    "benchmark_open",
                    "benchmark_close",
                    "benchmark_high",
                    "benchmark_low"
                    # "benchmark_vol"
                ]],
                how="outer",
                left_on="时间",
                right_on="benchmark_date"
            )
            joined_list.append(df)

        # 5. 合并所有股票
        panel = pd.concat(joined_list, ignore_index=True)

        # 6. 统一列名 & 计算 vwap
        panel = panel.rename(columns={
            "时间": "date",
            "openPrice": "open",
            "closePrice": "close",
            "highestPrice": "high",
            "lowestPrice": "low",
            "volume": "volume",
            "amount": "amount",
            "pctChg": "pctChg",
            "turnover": "turnover"
        })
        panel["asset"] = panel["代码"]
        # 计算平均成交价
        panel['vwap'] =  panel.amount / panel.volume
        panel['turnover']  = panel['turnover']

        # 7. 整理成面板格式
        panel = panel[['asset','date', "open", "close", "high", "low", "volume", "amount", 'vwap', "pctChg", 'turnover', 'benchmark_open', 'benchmark_close']]
        # print(panel.head(50))
        # 查看有多少重复
        duplicates = panel.duplicated(subset=['date', 'asset']).sum()
        print(f"重复行数: {duplicates}")

        # 查看具体的重复数据（如果数量不多）
        if duplicates > 0:
            print(panel[panel.duplicated(subset=['date', 'asset'], keep=False)].head(10))
                # 只保留第一次出现的记录
        panel = panel.drop_duplicates(subset=['date', 'asset'])
        panel = panel[panel['asset'].notnull()]
        panel = panel.pivot(index="date", columns="asset")
        print(panel.head(100))

        return panel



    @classmethod
    def get_benchmark(cls, year, code):
        yer = int(year)
        start_time = f'{yer-1}-01-01'
        end_time = f'{yer+1}-01-01'

        data_path = 'index'
        df = pd.read_csv(f'{data_path}/{code}.csv')
        return df[(df['date'] >= start_time) & (df['date'] <= end_time)]

    @classmethod
    def get_alpha_methods(cls, self):
        return (list(filter(lambda m: m.startswith("alpha") and callable(getattr(self, m)),
                            dir(self))))
    
    @classmethod
    def generate_alpha_single(cls, alpha_name, year, list_assets, benchmark, need_save=False):
        # 获取计算因子所需股票数据
        stock_data = cls.get_stocks_data(year, list_assets, benchmark)

        # 实例化因子计算的对象
        stock = cls(stock_data)

        factor = getattr(cls, alpha_name)
        if factor is None:
            print('alpha name is error!!!')
            return None
        
        alpha_data = factor(stock)

        if need_save:
            path = f'alphas/{cls.__name__}/{year}'
            if not os.path.isdir(path):
                os.makedirs(path)
            alpha_data.to_csv(f'{path}/{alpha_name}.csv')

        return alpha_data
            

    @classmethod
    def generate_alphas(cls, year):
        t1 = time.time()
        # 获取计算因子所需股票数据
        # stock_data = cls.prepare_stock_panel_wd("./data",year)  # 万得数据预处理代码
        # stock_data = cls.prepare_stock_panel_tl("./data",year)    # 通联数据预处理代码
        stock_data = cls.prepare_stock_panel_iFinD("./data",year)    # 同花顺数据预处理代码
        

        # 实例化因子计算的对象
        stock = cls(stock_data)
        
        # 因子计算结果的保存路径
        path = f'alphas/{cls.__name__}/{year}'

        # 创建保存路径
        if not os.path.isdir(path):
            os.makedirs(path)

        # 创建线程池
        count = os.cpu_count()
        pool = Pool(count)

        # 获取所有因子计算的方法
        methods = cls.get_alpha_methods(cls)

        # 在线程池中计算所有alpha
        for m in methods:
            factor = getattr(cls, m)
            try:
                pool.apply_async(cls.calc_alpha, (f'{path}/{m}.csv', factor, stock))
            except Exception as e:
                traceback.print_exc()

        pool.close()
        pool.join()
        t2 = time.time()
        print(f"Total time {t2-t1}")