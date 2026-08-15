import pandas as pd
from sklearn import preprocessing
from sklearn.linear_model import LinearRegression
import numpy as np
import warnings
warnings.filterwarnings('ignore')
from pymongo import MongoClient


class MONGO_DATA:
    def __init__(self):
        self.__client = MongoClient(host=['192.168.100.3:27017'], username='ghost', password='ghost20240520')
    def insert_db_table(self,username,passcord,table_name,value):
        if username == 'gx' and passcord =='gx20240521034':
            self.__client['gx'][table_name].delete_one({'_id':value['_id']})
            self.__client['gx'][table_name].insert_one(value)
        elif username == 'th' and passcord =='th20240521035':
            self.__client['th'][table_name].delete_one({'_id':value['_id']})
            self.__client['th'][table_name].insert_one(value)
        elif username == 'gk' and passcord =='gk20240521036':
            self.__client['gk'][table_name].delete_one({'_id':value['_id']})
            self.__client['gk'][table_name].insert_one(value)
        elif username == 'ym' and passcord == 'ym20240521037':
            self.__client['ym'][table_name].delete_one({'_id': value['_id']})
            self.__client['ym'][table_name].insert_one(value)
        elif username == 'zt' and passcord == 'zt20240521038':
            self.__client['zt'][table_name].delete_one({'_id': value['_id']})
            self.__client['zt'][table_name].insert_one(value)
        elif username == 'ky' and passcord == 'ky20240521039':
            self.__client['ky'][table_name].delete_one({'_id': value['_id']})
            self.__client['ky'][table_name].insert_one(value)
        elif username == 'xjs' and passcord == 'xjs20240521040':
            self.__client['xjs'][table_name].delete_one({'_id': value['_id']})
            self.__client['xjs'][table_name].insert_one(value)
        elif username == 'zj' and passcord == 'zj20240521041':
            self.__client['zj'][table_name].delete_one({'_id': value['_id']})
            self.__client['zj'][table_name].insert_one(value)
        elif username == 'lq' and passcord == 'lq20240521042':
            self.__client['lq'][table_name].delete_one({'_id': value['_id']})
            self.__client['lq'][table_name].insert_one(value)
        else:
            print('the passcord is wrong')
    def query_all_db_table(self,username,passcord,table_name):
        if username == 'gx' and passcord == 'gx20240521034':
            cur=self.__client['gx'][table_name].find()
            return [x for x in cur]
        elif username == 'th' and passcord == 'th20240521035':
            cur=self.__client['th'][table_name].find()
            return [x for x in cur]
        elif username == 'gk' and passcord == 'gk20240521036':
            cur=self.__client['gk'][table_name].find()
            return [x for x in cur]
        elif username == 'ym' and passcord == 'ym20240521037':
            cur=self.__client['ym'][table_name].find()
            return [x for x in cur]
        elif username == 'zt' and passcord == 'zt20240521038':
            cur=self.__client['zt'][table_name].find()
            return [x for x in cur]
        elif username == 'ky' and passcord == 'ky20240521039':
            cur = self.__client['ky'][table_name].find()
            return [x for x in cur]
        elif username == 'xjs' and passcord == 'xjs20240521040':
            cur=self.__client['xjs'][table_name].find()
            return [x for x in cur]
        elif username == 'zj' and passcord == 'zj20240521041':
            cur=self.__client['zj'][table_name].find()
            return [x for x in cur]
        elif username == 'lq' and passcord == 'lq20240521042':
            cur=self.__client['lq'][table_name].find()
            return [x for x in cur]
        else:
            print('the passcord is wrong')
    def query_db_table_id(self, username, passcord, table_name,id):
        if username == 'gx' and passcord == 'gx20240521034':
            cur = self.__client['gx'][table_name].find({'_id': id})
            return [x for x in cur]
        elif username == 'th' and passcord == 'th20240521035':
            cur = self.__client['th'][table_name].find({'_id': id})
            return [x for x in cur]
        elif username == 'gk' and passcord == 'gk20240521036':
            cur = self.__client['gk'][table_name].find({'_id': id})
            return [x for x in cur]
        elif username == 'ym' and passcord == 'ym20240521037':
            cur = self.__client['ym'][table_name].find({'_id': id})
            return [x for x in cur]
        elif username == 'zt' and passcord == 'zt20240521038':
            cur = self.__client['zt'][table_name].find({'_id': id})
            return [x for x in cur]
        elif username == 'ky' and passcord == 'ky20240521039':
            cur = self.__client['ky'][table_name].find({'_id': id})
            return [x for x in cur]
        elif username == 'xjs' and passcord == 'xjs20240521040':
            cur = self.__client['xjs'][table_name].find({'_id': id})
            return [x for x in cur]
        elif username == 'zj' and passcord == 'zj20240521041':
            cur = self.__client['zj'][table_name].find({'_id': id})
            return [x for x in cur]
        elif username == 'lq' and passcord == 'lq20240521042':
            cur = self.__client['lq'][table_name].find({'_id': id})
            return [x for x in cur]
        else:
            print('the passcord is wrong')

    def get_barra_calendar(self,min_date='2005-01-01'):
        curs = self.__client.plsmg.barra.find({"_id": {"$gte": min_date}}, {'_id': 1})
        barra_cdar = pd.DatetimeIndex(pd.DataFrame(list(curs))['_id'].sort_values())
        return barra_cdar

    def data_prepro(self,factor_df, barra_df, is_ind=False):
        factor_df = factor_df.T
        adj_factor_dict = {}
        for dt in list(factor_df.columns):

            factor_series = factor_df[dt]
            legal_cols = [x for x in factor_series.index if len(x) == 6 and x[0] in ('0', '3', '6')]
            factor_series = factor_series.reindex(index=legal_cols).dropna().rank()
            barra_series = pd.Series(barra_df.loc[dt]['INDNAME'])

            index_intersection = barra_series.index.union(factor_series.index)
            barra_series = barra_series.reindex(index=index_intersection).fillna('UNKNOWN')
            factor_series = factor_series.reindex(index=index_intersection)

            # 空值填入行业均值
            #factor_fillna = self.cal_fillna(factor_series, method='ind_avg' if is_ind == True else None, ind=barra_series)
            # 因子标准化
            factor_z = self.cal_zscore(factor_series, method='ind' if is_ind == True else 'all', ind=barra_series)
            if is_ind == False:
                factor_z = factor_z.fillna(0)
            adj_factor_dict[dt] = factor_z
        return pd.DataFrame(adj_factor_dict).T

    def cal_zscore(self,fac, method, ind=None):
        if fac.abs().sum() == 0:
            return fac
        if method == 'all':
            fac_z = (fac - fac.mean()) / fac.std()
        elif method == 'ind':
            fac_z = fac.groupby(ind).apply(
                lambda ser: pd.Series(0, index=ser.index) if ser.std() == 0 else (ser - ser.mean()) / ser.std())

        return fac_z

    def cal_fillna(self,fac, method=None, ind=None):
        if method is None:
            fac_fillna = fac

        elif method == 'ind_avg':
            fac_fillna = fac.copy()
            fac_fillna[ind == 'UNKNOWN'] = fac_fillna.mean()
            fac_fillna = fac_fillna.groupby(ind).apply(lambda ser: ser.fillna(ser.mean()))
            fac_fillna = fac_fillna.fillna(0)

        else:
            raise Exception('fillna method error!')

        return fac_fillna

    def calc_combo_factor(self,weight, candidates_list,barra_df,update_dates):

        factor_dict = {}
        for dt in update_dates:
            dtstr = dt.strftime('%Y-%m-%d')

            # 底层因子值
            factor_list = []
            na_cols = []
            for p in range(len(candidates_list)):
                style = list(candidates_list[p].keys())[0]
                fac_name= list(candidates_list[p].values())[0]
                curs = self.__client['cnafl_daily'][style].find({"_id": dtstr}, {fac_name: 1})
                data = list(curs)
                if data[0].__contains__(fac_name):
                    fac_ser = pd.Series(data[0][fac_name])
                    # 调整因子方向 1:小2:大
                    curs = self.__client['finlab']['sp_factor_setting'].find({'_id': 'SP'})
                    order = curs.next()[style][fac_name]['order']
                    if order == 1:
                        fac_ser = -fac_ser
                    fac_ser.name = fac_name
                    factor_list.append(fac_ser)
                else:
                    na_cols.append(fac_name)

            factor_df = pd.concat(factor_list, axis=1)
            factor_df[na_cols] = 0

            legal_cols = [x for x in factor_df.index if len(x) == 6 and x[0] in ('0', '3', '6')]
            factor_df = factor_df.reindex(index=legal_cols)

            # 因子排序
            factor_rank = factor_df.rank()

            # 行业
            indname = pd.Series(barra_df.loc[dtstr]['INDNAME'])
            indname = indname.reindex(factor_df.index)
            indname = indname.fillna('UNKNOWN')

            # 因子填充空值
            factor_fillna = factor_rank.apply(self.cal_fillna, method='ind_avg', ind=indname)

            # 因子标准化
            factor_z = factor_fillna.apply(self.cal_zscore, method='ind', ind=indname)

            # 因子合成权重
            fac_com = factor_z.dot(weight)
            fac_com = fac_com.sort_index()
            factor_dict[dtstr] = fac_com
        return pd.DataFrame(factor_dict).T

    def get_legal_code(self,code_list):
        legal_code_list=[x for x in code_list if len(x)==6 and x[0] in ('0','3','6')]
        return legal_code_list

    def get_benchmark_pool_weight(self,score_date, index_code):
        curs = self.__client['finlab']['index_daily'].find({'_id': score_date},
                                                    {'indexComponentsWeight.%s' % (index_code): 1})
        data_dict = curs.next()
        weight_ser = pd.Series(data_dict['indexComponentsWeight'][index_code]).sort_index()
        weight_ser = weight_ser[self.get_legal_code(weight_ser.index.tolist())]
        weight_ser = weight_ser / 100
        return weight_ser

    def get_stock_pool_code(self, score_date, stock_pool):
        if stock_pool == '888888':
            curs = self.__client.finlab.stock_daily.find({'_id': score_date}, {'dailyTradeStatus': 1})
            data_dict = curs.next()
            stock_pool_code = list(data_dict['dailyTradeStatus'].keys())
            stock_pool_code = pd.Index(self.get_legal_code(stock_pool_code)).sort_values()
        else:
            curs = self.__client['finlab']['index_daily'].find({'_id': score_date},
                                                        {'indexComponentsWeight.%s' % (stock_pool): 1})
            data_dict = curs.next()
            stock_pool_code = list(data_dict['indexComponentsWeight'][stock_pool].keys())
            stock_pool_code = pd.Index(self.get_legal_code(stock_pool_code)).sort_values()
        return stock_pool_code

    def get_stock_data(self, trade_date, column_name):
        curs = self.__client['finlab']['stock_daily'].find({'_id': trade_date}, {column_name: 1})
        data_dict = curs.next()
        stock_ser = pd.Series(data_dict['dailyTradeStatus']).sort_index()
        stock_ser = stock_ser[self.get_legal_code(stock_ser.index.tolist())]
        return stock_ser

    def get_ud_data(self, score_date):
        curs = self.__client.finlab.stock_daily.find({'_id': score_date}, {'limit.limit': 1})
        data_dict = curs.next()
        stock_ser = pd.Series(data_dict['limit']['limit']).apply(lambda x: 1 if x == 'U' else -1 if x == 'D' else 0)
        stock_ser = stock_ser[self.get_legal_code(stock_ser.index.tolist())]
        return stock_ser

    def get_factor_data(self, score_date, db, style, factor, is_sp=None, order=None):
        curs = self.__client[db][style].find({"_id": score_date}, {factor: 1})
        data_dict = curs.next()
        factor_ser = pd.Series(data_dict['pred']).sort_index()
        factor_ser = factor_ser[self.get_legal_code(factor_ser.index)]
        if is_sp:
            curs = self.__client.finlab.sp_factor_setting.find({"_id": 'SP'}, {'%s.%s' % (style, factor): 1})
            order = curs.next()[style][factor]['order']
        if order == 1:
            factor_ser = -factor_ser
        return factor_ser

    def get_barra_d_data(self,score_date):
        barra_col = ['BETA', 'MOMENTUM', 'SIZE', 'EARNYILD', 'RESVOL', 'GROWTH', 'BTOP', 'LEVERAGE', 'LIQUIDTY',
                     'SIZENL']
        curs = self.__client.cne5d.barra.find({"_id": score_date}, barra_col + ['INDNAME', 'SRISK%'])
        data_dict = curs.next()
        barra_df = pd.DataFrame(data_dict)[barra_col + ['INDNAME', 'SRISK%']].sort_index()
        barra_df = barra_df.loc[self.get_legal_code(barra_df.index)]
        barra_df['SRISK%'] = barra_df['SRISK%'] / 100

        curs = self.__client.cne5d.barra_cov.find({"_id": score_date}, barra_col)
        data_dict = curs.next()
        barra_cov_df = pd.DataFrame(data_dict).reindex(index=barra_col, columns=barra_col)
        barra_cov_df = barra_cov_df / 10000
        return (barra_df, barra_cov_df)

    def get_barra_m_data(self,score_date):
        barra_col = ['BETA', 'MOMENTUM', 'SIZE', 'EARNYILD', 'RESVOL', 'GROWTH', 'BTOP', 'LEVERAGE', 'LIQUIDTY',
                     'SIZENL']
        curs = self.__client.plsmg.barra.find({"_id": score_date}, barra_col + ['INDNAME', 'SRISK%'])
        data_dict = curs.next()
        barra_df = pd.DataFrame(data_dict)[barra_col + ['INDNAME', 'SRISK%']].sort_index()
        barra_df = barra_df.loc[self.get_legal_code(barra_df.index)]
        barra_df['SRISK%'] = barra_df['SRISK%'] / 100

        curs = self.__client.plsmg.barra_cov.find({"_id": score_date}, barra_col)
        data_dict = curs.next()
        barra_cov_df = pd.DataFrame(data_dict).reindex(index=barra_col, columns=barra_col)
        barra_cov_df = barra_cov_df / 10000
        return (barra_df, barra_cov_df)

    def get_gics_data(self, score_date):
        curs = self.__client.finlab.gics_daily.find({"_id": score_date})
        data_dict = curs.next()
        gics_ser = pd.Series(data_dict).drop('_id').astype(str).sort_index()
        gics_ser = gics_ser[self.get_legal_code(gics_ser.index)]
        return gics_ser
    def get_order(self, table, feature):
        return self.__client.finlab.sp_factor_setting.find({"_id": "SP"}).next()[table][feature]['order']

    def getIntraReturnDB(self, code, startDate, endDate):
        """ Fetches returns of a single index during the given dates

            Original data is percentage
            This function divides that by 100

            Returns:
                list of float:
                    returns
                list of string:
                    dates
        """
        res = self.__client.finlab.index_daily.find({"_id": {"$gte": "%s" % (startDate), "$lte": "%s" % (endDate)}}).sort(
            "_id")

        data = [x for x in res]
        date = [str(x['_id']) for x in data]
        stockR = [float(x['indexReturn']['%s' % (code)] / 100.00) for x in data]
        return stockR[:], date[:]

        # 根据涨跌停标志去涨跌停

    def tradeStatusDelete(self, codeList, date,bt_start_date, adjust):
        """ Sift out stocks with abnormal trading status

            Returns:
                list of string:
                    [code of normal stock_0, code of normal stock_1, ...]
        """
        res = pd.Series(self.__client.finlab.stock_daily.find({"_id": date}).next()['return']).dropna().reindex(codeList)

        # res=res[res!=0]
        if adjust == False:
            limit_list = list(self.__client.finlab.stock_daily.find({"_id": date}).next()['limit']['name'].keys())
        else:
            limit_list = list(self.__client.finlab.stock_daily.find({"_id": bt_start_date}, {"limit.last_time"}))
            limit_list = [i for i in limit_list[0]["limit"]['last_time'].keys() if
                          limit_list[0]["limit"]['last_time'][i] <= '09:35:00']
        return [x for x in res.index if x not in limit_list]

    # 简单的去涨跌停
    def tradeStatusDelete2(self, codeList, date, zdt):
        res = pd.Series(self.__client.finlab.stock_daily.find({"_id": date}).next()['return']).dropna().reindex(codeList)
        if zdt == True:
            res = res[(res < 9.99) & (res > -9.99)]
        return list(res.index)

    def prepare_stock(self, start, end):

        dates = sorted(list(
            pd.DataFrame(self.__client.finlab.stock_daily.find({"_id": {"$gte": start, "$lte": end}}, {"_id": 1}))[
                '_id']))
        years = sorted(list(set([x[0:4] for x in dates])))
        stock_df_list = []
        for year in years:
            start_date = '%s-01-01' % (year)
            end_date = '%s-12-31' % (year)
            stock_df = self.year_r_retrieve(start_date, end_date)
            stock_df_list.append(stock_df)
        # stock_df=pd.concat(stock_df_list)
        # stock_df=stock_df.T.sort_index()
        stock_df = pd.concat(stock_df_list).loc[start:end]
        stock_df['b1'] = self.getDailyReturnDB('000300', start, end)[0]
        stock_df['b2'] = self.getDailyReturnDB('000905', start, end)[0]
        return stock_df

    def get_dates_till_end(self,date):
        return sorted(list(pd.DataFrame(self.__client.finlab.index_daily.find({"_id": {"$lte": date}}, {"_id": 1}))['_id']))

    def get_all_dates(self,start,end):
        return sorted(list(pd.DataFrame(self.__client.finlab.index_daily.find({"_id": {"$lte": end, '$gte': start}}, {"_id": 1}))['_id']))

    def prepare_d_factor(self, start, end, factor, style, TR=True, db_name=None):
        if TR:
            factor_res = pd.DataFrame(
                self.__client[db_name][style].find({"_id": {"$gte": start, "$lte": end}}, {factor: 1}))
        else:
            factor_res = pd.DataFrame(
                self.__client[db_name][style].find({"_id": {"$gte": start, "$lte": end}}, {factor: 1}))
        dates = sorted(list(factor_res['_id']))
        num_split = [[x, min(x + int(len(dates) / 50), len(dates))] for x in range(0, len(dates), int(len(dates) / 50))]

        factor_df_list = []
        for num_range in num_split:
            factor_res_temp = factor_res[num_range[0]:num_range[-1]]
            factor_df_temp = pd.DataFrame()
            for index, row in factor_res_temp.iterrows():
                temp = pd.DataFrame(pd.Series(row[factor]), columns=[row['_id']])
                if len(factor_df_temp) == 0:
                    factor_df_temp = temp
                else:
                    factor_df_temp = pd.merge(factor_df_temp, temp, left_index=True, right_index=True, how='outer')
            factor_df_list.append(factor_df_temp.T.sort_index())
        return pd.concat(factor_df_list, axis=0)

    def prepare_m_factor(self,start,end,factor,style,TR=False):
        factor_df=pd.DataFrame()
        if TR==True:
            factor_res=pd.DataFrame(self.client.TSL_cnafl_monthly[style].find({"_id":{"$gte":start,"$lte":end}},{factor:1}))
        else:
            factor_res=pd.DataFrame(self.client.cnafl_monthly[style].find({"_id":{"$gte":start,"$lte":end}},{factor:1}))
        for index,row in factor_res.iterrows():
            temp=pd.DataFrame(pd.Series(row[factor]).dropna(),columns=[row['_id']])
            factor_df=pd.merge(factor_df,temp,left_index=True,right_index=True,how='outer')
        return factor_df.T.sort_index()

    def year_columns_retrieve(self, start, end, column_name):
        dates = sorted(list(
            pd.DataFrame(self.__client.finlab.stock_daily.find({"_id": {"$gte": start, "$lte": end}}, {"_id": 1}))[
                '_id']))
        dates_span_split = [dates[x:min(x + int(len(dates) / 50), len(dates))] for x in
                            range(0, len(dates), int(len(dates) / 50))]

        stock_df_list = []
        for dates_span in dates_span_split:
            stock_df = pd.DataFrame()
            start = dates_span[0]
            end = dates_span[-1]
            stock_res = pd.DataFrame(
                self.__client.finlab.stock_daily.find({"_id": {"$gte": start, "$lte": end}}, {column_name: 1}))

            for index, row in stock_res.iterrows():
                # print(row['_id'])
                temp = pd.DataFrame(pd.Series(row[column_name]), columns=[row['_id']])
                if len(stock_df) == 0:
                    stock_df = temp
                else:
                    stock_df = pd.merge(stock_df, temp, left_index=True, right_index=True, how='outer')
            stock_df = stock_df.T.sort_index()
            stock_df_list.append(stock_df)

        return pd.concat(stock_df_list)

    def prepare_index(self, start, end):
        index_df = pd.DataFrame(
            self.__client.finlab.index_daily.find({"_id": {"$gte": start, "$lte": end}}, {'indexComponentsWeight': 1}))
        # index_df.set_index("_id", inplace=True)
        index_df['_id'] = pd.to_datetime(index_df['_id'])

        df_dict = {}
        col_temp = ["indexComponentsWeight"]
        for name in col_temp:
            df_temp = pd.Series(index_df[name].values, index=index_df['_id']).dropna()
            df_dict[name] = pd.DataFrame(list(df_temp), index=df_temp.index)
            df_dict[name].sort_index(ascending=True, inplace=True)
        df_dict = pd.concat(df_dict)
        temp_all = df_dict.loc['indexComponentsWeight']
        all_index = dict()
        for index_code in temp_all.columns:
            temp = temp_all[index_code]
            weight_df_list = []
            for date in temp.index:
                weight_ser = pd.Series(temp[date])
                weight_ser.name = date
                weight_df_list.append(weight_ser)
            weight_df = pd.DataFrame(weight_df_list)
            all_index[index_code] = weight_df / 100

        return all_index

    def prepare_barra(self, start, end):
        if start == end:
            barra = pd.Series(self.__client.cne5d.barra.find({"_id": {"$lte": start}})).iloc[-1]
        else:
            barra = pd.Series(self.__client.cne5d.barra.find({"_id": {"$gte": start, '$lte': end}}))
            dates = pd.DataFrame(self.__client.cne5d.barra.find({"_id": {"$gte": start, '$lte': end}}, {"_id": 1}))
            dates = list(dates['_id'])
            barra.index = dates
        return barra

    def get_market_holding(self, start, end, column_name):

        # print('start')
        dates = sorted(
            list(pd.DataFrame(self.__client.finlab.hk_holding.find({"_id": {"$gte": start, "$lte": end}}, {"_id": 1}))[
                     '_id']))
        years = sorted(list(set([x[0:4] for x in dates])))
        stock_df_list = []
        for year in years:
            start_date = '%s-01-01' % (year)
            end_date = '%s-12-31' % (year)
            stock_df = self.hk_year_columns_retrieve(start_date, end_date, column_name)
            stock_df_list.append(stock_df)
        # stock_df=pd.concat(stock_df_list)
        # stock_df=stock_df.T.sort_index()
        #############new
        stock_df = pd.concat(stock_df_list).loc[start:end]

        return stock_df

    def getDailyReturnDB(self, code, startDate, endDate):
        """ Fetches returns of a single index during the given dates

            Original data is percentage
            This function divides that by 100

            Returns:
                list of float:
                    returns
                list of string:
                    dates
        """
        res = self.__client.finlab.index_daily.find({"_id": {"$gte": "%s" % (startDate), "$lte": "%s" % (endDate)}}).sort(
            "_id")
        data = [x for x in res]
        date = [str(x['_id']) for x in data]
        stockR = [float(x['indexReturn']['%s' % (code)] / 100.00) for x in data]
        return stockR[:], date[:]

    def year_r_retrieve(self, start, end):
        dates = sorted(list(
            pd.DataFrame(self.__client.finlab.stock_daily.find({"_id": {"$gte": start, "$lte": end}}, {"_id": 1}))[
                '_id']))
        if len(dates) > 100:
            dates_span_split = [dates[x:min(x + int(len(dates) / 50), len(dates))] for x in
                                range(0, len(dates), int(len(dates) / 50))]
        else:
            dates_span_split = [dates]

        stock_df_list = []
        for dates_span in dates_span_split:
            stock_df = pd.DataFrame()
            start = dates_span[0]
            end = dates_span[-1]
            stock_res = pd.DataFrame(
                self.__client.finlab.stock_daily.find({"_id": {"$gte": start, "$lte": end}}, {"return": 1}))

            for index, row in stock_res.iterrows():
                # print(row['_id'])
                temp = pd.DataFrame(pd.Series(row['return']), columns=[row['_id']])
                if len(stock_df) == 0:
                    stock_df = temp
                else:
                    stock_df = pd.merge(stock_df, temp, left_index=True, right_index=True, how='outer')
            stock_df = stock_df.T.sort_index()
            stock_df_list.append(stock_df)

        return pd.concat(stock_df_list)

    def prepare_stock_col(self, start, end, column_name):

        # print('start')
        dates = sorted(list(
            pd.DataFrame(self.__client.finlab.stock_daily.find({"_id": {"$gte": start, "$lte": end}}, {"_id": 1}))[
                '_id']))
        years = sorted(list(set([x[0:4] for x in dates])))
        stock_df_list = []
        for year in years:
            start_date = '%s-01-01' % (year)
            end_date = '%s-12-31' % (year)
            stock_df = self.year_columns_retrieve(start_date, end_date, column_name)
            stock_df_list.append(stock_df)
        # stock_df=pd.concat(stock_df_list)
        # stock_df=stock_df.T.sort_index()
        #############new
        stock_df = pd.concat(stock_df_list).loc[start:end]
        if column_name in ['open', 'close']:
            index_b = pd.DataFrame(
                self.__client.finlab.index_daily.find({"_id": {"$gte": start, "$lte": end}}, {column_name: 1}))
            index_b_temp = pd.DataFrame(index_b[column_name].to_dict()).loc[['000300', '000905']].T
            index_b_temp.index = index_b['_id']
            index_b_temp.columns = ['b1', 'b2']
            stock_df = pd.merge(stock_df, index_b_temp, how='left', left_index=True, right_index=True)
        ################
        return stock_df

    def prepare_daily_col(self, start, end, db, table, column_name):
        start = pd.to_datetime(start).strftime('%Y-%m-%d')
        end = pd.to_datetime(end).strftime('%Y-%m-%d')

        curs = self.__client[db][table].find({"_id": {"$gte": start, "$lte": end}}, {column_name: 1})

        data_list = list(curs)
        index_df_list = []
        for d in data_list:
            index_ser = pd.Series(d[column_name])
            index_ser.name = str(d['_id'])
            index_df_list.append(index_ser)
        stock_df = pd.DataFrame(index_df_list, dtype="float32")
        legal_cols = [x for x in stock_df.columns if len(x) == 6 and x[0] in ('0', '3', '6')]
        stock_df = stock_df.reindex(columns=legal_cols)

        return stock_df

    def prepare_fundFactor_daily_col(self, start, end, db, table, column_name, gics_ind):
        start = pd.to_datetime(start).strftime('%Y-%m-%d')
        end = pd.to_datetime(end).strftime('%Y-%m-%d')
        with MongoClient(host=self.host, username=self.username, password=self.password) as client:
            curs = client[db][table].find({"_id": {"$gte": start, "$lte": end}}, {column_name: 1})
            order = client.finlab.sp_factor_setting.find({"_id": "SP"}).next()[table][column_name]['order']
        data_list = list(curs)
        index_df_list = []
        for d in data_list:
            index_ser = pd.Series(d[column_name])
            index_ser.name = str(d['_id'])
            index_df_list.append(index_ser)
        stock_df = pd.DataFrame(index_df_list, dtype="float32")
        legal_cols = [x for x in stock_df.columns if len(x) == 6 and x[0] in ('0', '3', '6')]
        stock_df = stock_df.reindex(columns=legal_cols)

        if order == 2:
            stock_df = stock_df * -1.0
        return stock_df, column_name

