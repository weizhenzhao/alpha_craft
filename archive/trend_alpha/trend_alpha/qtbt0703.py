"""
量化回测与组合优化（依赖 qs101.data.qtdata 的 MONGO_DATA）。

模块结构概览：
- Performance：绩效指标（回撤、夏普、信息比率、Calmar、月度表、YTD 等）。
- PortMgt：单因子分层回测（日频/月频）、多头约束优化回测（long_only_*）。
- Trade：按因子日生成交易权重（封装 PortOpt）。
- PortOpt：CVXPY 线性组合优化（最大化行业中性 z-score 后的因子暴露，带 Barra/行业/换手等约束）。

数据流：Mongo 取日历与行情 → 因子截面处理与可选中性化 → 分层或优化权重 → 收益序列 → Performance 汇总。
"""
import time
import pandas as pd
from sklearn import preprocessing
from sklearn.linear_model import LinearRegression
import numpy as np
import warnings
warnings.filterwarnings('ignore')
from qs101.data.qtdata import MONGO_DATA as MONGO_DATA
import cvxpy as cp
import matplotlib.pyplot as plt


class Performance(object):
    """组合收益序列的绩效分析工具基类（供 PortMgt 继承）。"""

    def __init__(self):
        pass

    def get_max_drawdown(self, return_list):
        """计算净值序列的最大回撤（列方向可多维，返回第一个序列的回撤）。"""
        nv = np.array(return_list)
        if not isinstance(nv, np.ndarray):
            nv = nv.values
        if nv.ndim == 1:
            nv = nv.reshape(len(nv), 1)
        return [((np.maximum.accumulate(nv[:, x]) - nv[:, x]) / np.maximum.accumulate(nv[:, x])).max() for x in
                range(nv.shape[1])][0]

    def class_analysis(self, port, benchmark=None):
        """
        组合相对基准的分析：拼接 b1/b2 基准列，计算 spread、年化收益（按样本长度 242 日缩放）、
        年化波动、夏普、相对基准的信息比率与跟踪误差、最大回撤、Calmar。
        """
        if 'b1' not in list(port.columns):
            port.loc[:, 'b1'] = benchmark
        else:
            port.loc[:, 'b2'] = benchmark
        if port.iloc[:, 0:list(port.columns).index('b1')].shape[1] == 1:
            port['spread'] = port[0] - benchmark
        else:
            port['spread'] = port[0] - port.iloc[:, 0:list(port.columns).index('b1')].mean(axis=1)
        cum_r = ((port + 1).cumprod() - 1).iloc[-1]
        # print(f'cum_r  {cum_r}')
        ann_r = (1 + cum_r) ** (242 / port.shape[0]) - 1
        # print(f'cum_r  {ann_r}')
        # print(pow((1 + cum_r),242/port.shape[0])-1)
        sigma = np.sqrt(252) * np.std(port)
        sharpe_ratio = ann_r / sigma
        if 'b1' in list(port.columns):

            relative_df = port.apply(lambda x: x - port['b1']).iloc[:, 0:-2]
        else:
            relative_df = port.apply(lambda x: x - port['b2']).iloc[:, 0:-2]
        information_ratio = (((relative_df + 1).cumprod() - 1).iloc[-1]) / (np.sqrt(252) * np.std(relative_df))

        te = relative_df.std() * np.sqrt(252)
        # if 'b1' in list(port.columns):
        #
        #     correlation = port[[0, 1, 2, 3, 4, 'b1']].corr()['b1'].iloc[0:-1]
        # else:
        #     correlation = port[[0, 1, 2, 3, 4, 'b2']].corr()['b2'].iloc[0:-1]

        max_draw_down = (port + 1).cumprod().apply(lambda x: self.get_max_drawdown(x))
        calmar_ratio = ann_r / max_draw_down

        return {"max_drawdown": max_draw_down, "ann_r": ann_r, "sigma": sigma, "track_error": te, "sharpe_ratio":
            sharpe_ratio, "information_ratio": information_ratio,
                'calmar_ratio': calmar_ratio}

    def cal_success_ratio(self, ret, period):
        """按日/周/月聚合收益后，计算正收益期数占比。"""
        if period == 'D':
            ret_period = ret
        elif period == 'W':
            ret_period = ret.resample('W').apply(lambda ser: (1 + ser).prod() - 1)
        elif period == 'M':
            ret_period = ret.resample('M').apply(lambda ser: (1 + ser).prod() - 1)
        else:
            pass
        success_ratio = (ret_period > 0).sum() / ret_period.size
        return success_ratio

    def cal_pnl_ratio(self, ret, period):
        """按日/周/月聚合后，涨跌幅绝对均值比（盈利期均值 / 亏损期绝对均值）。"""
        if period == 'D':
            ret_period = ret
        elif period == 'W':
            ret_period = ret.resample('W').apply(lambda ser: (1 + ser).prod() - 1)
        elif period == 'M':
            ret_period = ret.resample('M').apply(lambda ser: (1 + ser).prod() - 1)
        else:
            pass
        return ret_period[ret_period >= 0].mean() / ret_period[ret_period <= 0].abs().mean() if ret_period[ret_period <= 0].abs().mean() != 0 else np.inf

    def month_ret_table(self, ret, year_er):
        """构建年度×月度收益表，并附每年成功率、盈亏比及全样本 history 行。"""
        ret.index = pd.to_datetime(ret.index)
        month_ret = ret.groupby([ret.index.year, ret.index.month]).apply(lambda ser: (1 + ser).prod() - 1).unstack(-1)
        month_ret.index.name = 'year'
        month_ret.columns.name = 'month'
        year_er.index = [int(x) if x != 'history' else x for x in year_er.index]
        month_ret['year'] = year_er[month_ret.index]
        month_ret['success'] = ret.groupby(ret.index.year).apply(self.cal_success_ratio, period='M')
        month_ret['pnl'] = ret.groupby(ret.index.year).apply(self.cal_pnl_ratio, period='M')
        month_ret.loc['history'] = month_ret.iloc[:, 0:list(month_ret.columns).index('year')].mean()
        month_ret.loc['history', 'year'] = year_er['history']
        month_ret.loc['history', 'success'] = self.cal_success_ratio(ret, period='M')
        month_ret.loc['history', 'pnl'] = self.cal_pnl_ratio(ret, period='M')
        return month_ret

    def YTD_analysis(self, ret, end):
        """截至 end 的短期窗口统计：最近 1 日/4 日、MTD、YTD、年化波动、IR、回撤、Calmar。"""
        perf_df = pd.DataFrame()
        annual_trading_days = 252
        er_df = pd.DataFrame(ret)
        perf_df['1D'] = er_df.iloc[-1, :]
        perf_df['4D'] = er_df.iloc[-4:, :].apply(lambda ser: (1 + ser).prod() - 1)
        perf_df['MTD'] = er_df.loc[end[:7], :].apply(lambda ser: (1 + ser).prod() - 1)
        perf_df['YTD'] = er_df.loc[end[:4], :].apply(lambda ser: (1 + ser).prod() - 1)
        perf_df['tr'] = er_df.loc[end[:4], :].apply(lambda ser: ser.std() * np.sqrt(annual_trading_days))
        perf_df['ir'] = er_df.loc[end[:4], :].apply(
            lambda ser: (ser.mean() * annual_trading_days) / (ser.std() * np.sqrt(annual_trading_days)))
        perf_df['mdd'] = er_df.loc[end[:4], :].apply(self.get_max_drawdown)
        perf_df['cr'] = perf_df['YTD'] / abs(perf_df['mdd'])
        return perf_df


class PortMgt(Performance):
    """
    投资组合管理回测：在 Performance 之上实现单因子分层 IC 回测（日/月调仓）与
    long_only 约束下 CVX 优化权重的多头回测。
    """

    def __init__(self):
        pass

    def single_factor_d_test(
            self, adjust, start, end, tc, class_num, days, factor_df, barra_df, stock_df, stock_close, stock_open,
            index_dict, stock_pool, barra_neutral, size_neutral, indus_neutral, style='NO'):
        """
        单因子日频分层回测（每段 holding 长度为 days 个交易日）。

        流程摘要：按年切分 → 每段取因子日 factor_date 与交易日 trade_date → 因子 z-score →
        可选 Barra/行业中性 → 与区间累计收益 merge → 指数股票池过滤与可交易过滤 →
        计算 IC、class_num 层收益、多头/空头组持仓与换手 → 扣 tc 后汇总绩效与 IC 统计表。

        参数简述：
            adjust: 是否用开收价修正首日收益；tc: 单边换手费率；class_num: 分层档位数；
            barra_neutral/size_neutral/indus_neutral: 是否对因子做风险/市值/行业中性；
            style=='Size' 时 Barra 回归去掉 SIZE 类因子。
        """
        # ---------- 初始化：Mongo 客户端与回测过程容器 ----------
        mongodata = MONGO_DATA()
        ic_dict = {}
        c5_m_df = pd.DataFrame()
        codes5_m_df = pd.DataFrame()
        spread_dict = {}
        class5_list = []
        fiscal_performance1 = {}
        fiscal_performance2 = {}
        ic_mean = {}
        holding = []
        holding_s = []

        # ---------- 交易日历：截至 end 的可用交易日 + 回测区间内每个日历日字符串 ----------
        all_dates = mongodata.get_dates_till_end(end)

        full_daily_date_str = mongodata.get_all_dates(start, end)

        backtestYear = list(np.sort(list(set([x[0:4] for x in full_daily_date_str]))))
        style_dates = list(factor_df.index)

        # ---------- 外层：按自然年；内层：将该年交易日按每段 days 天切块 ----------
        for j in range(len(backtestYear)):
            holding_year = []
            holding_s_year = []

            date_list = [x for x in full_daily_date_str if str(backtestYear[j]) in x]
            test_days = [date_list[x * days:min(x * days + days, len(date_list))] for x in
                         range(int(len(date_list) / days) + 1)]
            test_days = [x for x in test_days if x != []]

            fiscal_class5_list = []
            ic_list = []
            for i in range(len(test_days)):
                bt_end_date = test_days[i][-1]
                bt_start_date = test_days[i][0]

                # 信号日：区间开始前最近一期因子；成交/对齐日：开始前最近交易日
                factor_date = [x for x in style_dates if x < bt_start_date][-1]
                trade_date = [x for x in all_dates if x < bt_start_date][-1]

                # ---------- 因子截面：sklearn 标准化为列向量，索引为股票代码 ----------
                cross_df = 1 * pd.DataFrame(preprocessing.scale(factor_df.loc[factor_date]))

                cross_df.index = factor_df.columns
                # ---------- 区间股票累计收益 r_df：可选 adjust 用首日开收修正 ----------
                if adjust == True:
                    day1_r = stock_close.loc[bt_start_date] / stock_open.loc[bt_start_date] - 1
                    temp = (stock_df.loc[bt_start_date:bt_end_date] / 100.0).T
                    temp[bt_start_date] = day1_r
                    temp = temp.T
                    r_df = ((1 + temp).cumprod() - 1).iloc[-1]

                else:
                    r_df = ((1 + stock_df.loc[bt_start_date:bt_end_date] / 100.0).cumprod() - 1).iloc[-1]

                # ---------- 可选：将因子对 Barra（及行业哑变量）回归，残差作为新因子 ----------
                if barra_neutral == True:
                    barra_date = [x for x in barra_df.index if x <= trade_date][-1]
                    barra = pd.DataFrame(barra_df.loc[barra_date])

                    if style == 'Size':
                        risk_list = ['BETA', 'MOMENTUM', 'EARNYILD', 'RESVOL', 'GROWTH', 'BTOP', 'LEVERAGE', 'LIQUIDTY']
                    else:
                        risk_list = ['BETA', 'MOMENTUM', 'SIZE', 'EARNYILD', 'RESVOL', 'GROWTH', 'BTOP', 'LEVERAGE',
                                     'LIQUIDTY', 'SIZENL']

                    if size_neutral == True:
                        risk_list = ['SIZENL', 'SIZE']

                    if size_neutral == False:
                        risk_list = []

                    barra_risk = barra[risk_list]

                    df = pd.merge(cross_df, barra_risk, left_index=True, right_index=True)
                    if indus_neutral == True:
                        df = pd.merge(df, pd.get_dummies(barra['INDNAME']), left_index=True, right_index=True)
                    df[0] = df[0].fillna(df[0].mean())
                    liner = LinearRegression()
                    if df[0].dropna().shape[0] == 0:
                        continue
                    model = liner.fit(df.iloc[:, 1:].values, df.iloc[:, 0].values)
                    pred = model.predict(df.iloc[:, 1:].values)
                    resid = df.iloc[:, 0].values - pred
                    df[0] = list(resid)
                    cross_df = pd.merge(df[0], r_df, left_index=True, right_index=True, how='outer')
                else:
                    barra_date = [x for x in barra_df.index if x <= trade_date][-1]
                    barra = pd.DataFrame(barra_df.loc[barra_date])
                    cross_df = cross_df.reindex(barra.index)
                    cross_df = pd.merge(cross_df, r_df, left_index=True, right_index=True, how='outer')

                # ---------- 股票池：指数成分 / 1800 / 全市场 rest / 默认用因子股票；再剔除停牌等 ----------
                if stock_pool == '000300' or stock_pool == '000905' or stock_pool == '000906' or stock_pool == '000852' or stock_pool =='H00922' or stock_pool =='998122':
                    stock_list = list(index_dict[stock_pool][index_dict[stock_pool].index == trade_date].iloc[0,
                                      :].dropna().keys())
                elif stock_pool == "1800":
                    opt_pool1 = list(index_dict['000906'][index_dict['000906'].index == trade_date].iloc[0,
                                    :].dropna().keys())
                    opt_pool2 =list(index_dict['000852'][index_dict['000852'].index == trade_date].iloc[0,
                                    :].dropna().keys())
                    stock_list = opt_pool1 + opt_pool2
                elif stock_pool == "rest":
                    stock_full_list = cross_df.index
                    opt_pool1 = list(index_dict['000906'][index_dict['000906'].index == trade_date].iloc[0,
                                    :].dropna().keys())
                    opt_pool2 =list(index_dict['000852'][index_dict['000852'].index == trade_date].iloc[0,
                                    :].dropna().keys())
                    stock_list = opt_pool1 + opt_pool2
                    stock_list=[x for x in stock_full_list if x not in stock_list]
                else:
                    stock_list = cross_df.index
                stock_list = mongodata.tradeStatusDelete(stock_list, trade_date,bt_start_date, adjust)
                if stock_pool == '998122':
                    stock_list = mongodata.delete_mini_weight(stock_list,trade_date, stock_pool)

                cross_df = cross_df.reindex(stock_list)

                # ---------- IC：因子列与收益列 Spearman 相关 ----------
                ic_dict[bt_start_date] = cross_df.dropna().corr(method='spearman').iloc[-1][0]
                ic_list.append(ic_dict[bt_start_date])

                # ---------- 分层：按因子从高到低排序，均分为 class_num 组，记各组区间收益与成分股 ----------
                class5_df = cross_df.sort_values(by=0, ascending=False).dropna()
                if list(class5_df[0]) == [] or class5_df[0].shape[0] < 50:
                    continue
                c5_m_df[bt_start_date] = [class5_df.iloc[x:min(x + int(class5_df.shape[0] / class_num), class5_df.shape[0])][
                                              bt_end_date].mean() for x in
                                          range(0, class5_df.shape[0], int(class5_df.shape[0] / class_num))][0:class_num]
                codes5_m_df[bt_start_date] = [class5_df.iloc[x:min(x + int(class5_df.shape[0] / class_num), class5_df.shape[0])][
                                                  bt_end_date].index for x in
                                              range(0, class5_df.shape[0], int(class5_df.shape[0] / class_num))][0:class_num]
                w_s = pd.Series([1 / codes5_m_df[bt_start_date][0].shape[0]] * codes5_m_df[bt_start_date][0].shape[0],
                                codes5_m_df[bt_start_date][0])
                holding.append(pd.DataFrame(w_s, columns=[bt_start_date]))
                holding_year.append(pd.DataFrame(w_s, columns=[bt_start_date]))

                w_s = pd.Series(
                    [1 / codes5_m_df[bt_start_date][class_num - 1].shape[0]] * codes5_m_df[bt_start_date][class_num - 1].shape[0],
                    codes5_m_df[bt_start_date][class_num - 1])
                holding_s.append(pd.DataFrame(w_s, columns=[bt_start_date]))
                holding_s_year.append(pd.DataFrame(w_s, columns=[bt_start_date]))

                spread_dict[bt_start_date] = c5_m_df[bt_start_date].iloc[0] - c5_m_df[bt_start_date].iloc[-1]
                class5_stock = [class5_df.iloc[x:min(x + int(class5_df.shape[0] / class_num), class5_df.shape[0])][
                                    0].index.to_list() for x in range(0, class5_df.shape[0], int(class5_df.shape[0] / class_num))][
                               0:class_num]
                # ---------- 各层在日频 stock_df 上的平均收益序列（用于后续拼接全样本） ----------
                current_class5 = pd.DataFrame(
                    [(stock_df.loc[bt_start_date:bt_end_date] / 100.0)[x].mean(axis=1) for x in class5_stock]).T

                if adjust == True:
                    day1_r = stock_close.loc[bt_start_date] / stock_open.loc[bt_start_date] - 1
                    temp = (stock_df.loc[bt_start_date:bt_end_date] / 100.0).T
                    temp[bt_start_date] = day1_r
                    temp = temp.T
                    current_class5 = pd.DataFrame([(temp)[x].mean(axis=1) for x in class5_stock]).T

                class5_list.append(current_class5)
                fiscal_class5_list.append(current_class5)

            # ---------- 本会计年度：由持仓序列算换手，扣费后做 fiscal 绩效 ----------
            if ic_list == []:
                continue
            ic_mean[backtestYear[j]] = np.mean(ic_list)
            if fiscal_class5_list == []:
                continue
            c1_to = pd.concat(holding_year, axis=1).T.fillna(0)
            c1_to = c1_to.reset_index(level=None, drop=False, inplace=False, col_level=0, col_fill='').drop_duplicates(
                'index').set_index('index')
            c1_to_df = abs(c1_to - c1_to.shift(1)).sum(axis=1) / 2.0
            s_to = pd.concat(holding_s_year, axis=1).T.fillna(0)
            s_to = s_to.reset_index(level=None, drop=False, inplace=False, col_level=0, col_fill='').drop_duplicates(
                'index').set_index('index')
            s_to_df = abs(s_to - s_to.shift(1)).sum(axis=1) / 2.0

            fiscal_df = pd.concat(fiscal_class5_list)
            fiscal_df['c1_to'] = c1_to_df * tc
            fiscal_df['s_to'] = s_to_df * tc
            fiscal_df.fillna(0, inplace=True)
            fiscal_df[0] = fiscal_df[0] - fiscal_df['c1_to']
            fiscal_df.iloc[:, -3] = fiscal_df.iloc[:, -3] + fiscal_df['s_to']

            fiscal_performance1[backtestYear[j]] = self.class_analysis(fiscal_df.iloc[:, 0:-2],
                                                                              stock_df['b1'].reindex(
                                                                                  pd.concat(fiscal_class5_list).index))
            fiscal_performance2[backtestYear[j]] = self.class_analysis(fiscal_df.iloc[:, 0:-2],
                                                                              stock_df['b2'].reindex(
                                                                                  pd.concat(fiscal_class5_list).index))

        if class5_list == []:
            return

        # ---------- 全样本：拼接所有 holding 计算换手，对顶层组合扣费、底层空头组加回换手项 ----------
        c1_to = pd.concat(holding, axis=1).T.fillna(0)
        c1_to = c1_to.reset_index(level=None, drop=False, inplace=False, col_level=0, col_fill='').drop_duplicates(
            'index').set_index('index')
        c1_to_df = abs(c1_to - c1_to.shift(1)).sum(axis=1) / 2.0
        s_to = pd.concat(holding_s, axis=1).T.fillna(0)
        s_to = s_to.reset_index(level=None, drop=False, inplace=False, col_level=0, col_fill='').drop_duplicates(
            'index').set_index('index')
        s_to_df = abs(s_to - s_to.shift(1)).sum(axis=1) / 2.0

        class5_df = pd.concat(class5_list)
        class5_df['c1_to'] = c1_to_df * tc
        class5_df['s_to'] = s_to_df * tc
        class5_df.fillna(0, inplace=True)
        class5_df[0] = class5_df[0] - class5_df['c1_to']
        class5_df.iloc[:, -3] = class5_df.iloc[:, -3] + class5_df['s_to']

        ic_df = pd.Series(ic_dict)
        c5_m_r = c5_m_df.T.mean()
        spread_m_df = pd.Series(spread_dict)
        class5_df = class5_df.iloc[:, 0:-2]

        # ---------- 全样本相对双基准的绩效与按年汇总表（含 IC、ICIR、分层收益等） ----------
        class_performance1 = self.class_analysis(class5_df, stock_df['b1'])
        class_performance2 = self.class_analysis(class5_df, stock_df['b2'])

        class5_df.index = pd.DatetimeIndex(class5_df.index)
        ic_df.index = pd.DatetimeIndex(ic_df.index)
        c5_m_df = c5_m_df.T
        c5_m_df.index = pd.DatetimeIndex(c5_m_df.index)

        final_df = pd.DataFrame()
        ic_df.index = pd.DatetimeIndex(ic_df.index)

        c1_to_df.index = pd.DatetimeIndex(c1_to_df.index)
        s_to_df.index = pd.DatetimeIndex(s_to_df.index)

        # ---------- 按年填充 final_df：换手、夏普、IC、分层超额等 ----------
        for year in fiscal_performance1.keys():
            normal_res = [fiscal_performance1[year]['sharpe_ratio']['spread'], fiscal_performance1[year]['ann_r']['spread'],
                          fiscal_performance1[year]['sigma']['spread'], fiscal_performance1[year]['calmar_ratio']['spread'],
                          fiscal_performance1[year]['max_drawdown']['spread']]
            ic = ic_df.loc[str(year)].mean()

            if ic > 0:

                ic_suc = 1.0 * ic_df.loc[str(year)][ic_df.loc[str(year)] > 0].shape[0] / ic_df.loc[str(year)].shape[0]
                ic_pnl_ratio = abs(ic_df.loc[str(year)][ic_df.loc[str(year)] > 0].mean() / ic_df.loc[str(year)][
                    ic_df.loc[str(year)] < 0].mean())
            else:
                ic_suc = 1.0 * ic_df.loc[str(year)][ic_df.loc[str(year)] < 0].shape[0] / ic_df.loc[str(year)].shape[0]
                ic_pnl_ratio = abs(ic_df.loc[str(year)][ic_df.loc[str(year)] < 0].mean() / ic_df.loc[str(year)][
                    ic_df.loc[str(year)] > 0].mean())

            ir = (ic_df.loc[str(year)].mean() / ic_df.loc[str(year)].std()) * np.sqrt(ic_df.loc[str(year)].shape[0])
            c1_rr = (((class5_df.loc[str(year)][0] - class5_df.loc[str(year)]['b1']) + 1).cumprod() - 1).iloc[-1]
            c2_rr = (((class5_df.loc[str(year)][0] - class5_df.loc[str(year)]['b2']) + 1).cumprod() - 1).iloc[-1]
            c3_rr = (((class5_df.loc[str(year)][0] - class5_df.loc[str(year)].iloc[:, 0:class_num].mean(
                axis=1)) + 1).cumprod() - 1).iloc[-1]

            c5 = list(c5_m_df.loc[str(year)].mean())
            c1_to_year = c1_to_df.loc[str(year)].mean()
            s_to_year = s_to_df.loc[str(year)].mean()
            final_df[year] = (
                        [c1_to_year, s_to_year] + normal_res + [ic, ir, c1_rr, c2_rr, c3_rr, ic_suc, ic_pnl_ratio] + c5)

        if ic_df.mean() > 0:
            ic_suc = 1.0 * ic_df[ic_df > 0].shape[0] / ic_df.shape[0]
            ic_pnl_ratio = abs(ic_df[ic_df > 0].mean() / ic_df[ic_df < 0].mean())
        else:
            ic_suc = 1.0 * ic_df[ic_df < 0].shape[0] / ic_df.shape[0]
            ic_pnl_ratio = abs(ic_df[ic_df < 0].mean() / ic_df[ic_df > 0].mean())



        final_df['history'] = [c1_to_df.mean(), s_to_df.mean()
                                  , class_performance1['sharpe_ratio']['spread']
                                  , class_performance1['ann_r']['spread']
                                  , class_performance1['sigma']['spread']
                                  , class_performance1['calmar_ratio']['spread']
                                  , class_performance1['max_drawdown']['spread']
                                  , ic_df.mean()
                                  , np.sqrt(ic_df.shape[0]) * (ic_df.mean() / ic_df.std())
                                  , (1 + (((class5_df[0] - class5_df['b1']) + 1).cumprod() - 1).iloc[-1]) ** (
                                           1.0 * 252 / class5_df.shape[0]) - 1
                                  , (1 + (((class5_df[0] - class5_df['b2']) + 1).cumprod() - 1).iloc[-1]) ** (
                                           1.0 * 252 / class5_df.shape[0]) - 1
                                  , (1 + (
                        ((class5_df[0] - class5_df.iloc[:, 0:class_num].mean(axis=1)) + 1).cumprod() - 1).iloc[-1]) ** (
                                           252 / class5_df.shape[0]) - 1
                                  , ic_suc, ic_pnl_ratio] + list(c5_m_r)

        final_df = final_df.T

        final_df.columns = ['c1_to', 's_to', 'sharpe', 'ann_r', 'vol', 'calmar', 'max_drawdown', 'ic', 'icir', 'c1_rr',
                            'c2_rr', 'c3_rr', 'ic_suc', 'ic_pnl_ratio'] + ['c%s' % (str(x + 1)) for x in range(class_num)]
        r1 = class5_df[0] - class5_df['b1']
        r2 = class5_df[0] - class5_df['b2']
        final_df.iloc[:, 14:] = final_df.iloc[:, 14:].apply(lambda x: x - final_df.iloc[:, 14:].mean(axis=1))
        r = class5_df[0]

        daily_er = pd.Series(class5_df[0]-class5_df['b1'])
        # ---------- 月度超额表与 YTD 切片（相对基准与相对分层均值） ----------
        excess_benchmark_month_df = self.month_ret_table(daily_er, final_df['c1_rr'])
        excess_mean_month_df = self.month_ret_table(class5_df['spread'], final_df['c3_rr'])
        YTD_excess_benchmark_perf = self.YTD_analysis(daily_er, end)
        YTD_excess_mean_perf = self.YTD_analysis(class5_df['spread'], end)

        return {'codes': codes5_m_df,'r': r, 'r1': r1, 'r2': r2, 'spread': class5_df['spread'], 'performance1': class_performance1,
                'performance2': class_performance2, 'fiscal_performance1': fiscal_performance1,
                'fiscal_performance2': fiscal_performance2, 'ic_df': ic_df, 'c5_m_r': c5_m_r, 'spread_m_df': spread_m_df,
                'class5_df': class5_df,'ls_perf': final_df,'excess_benchmark_month_df':excess_benchmark_month_df,'excess_mean_month_df':excess_mean_month_df,
                'YTD_excess_benchmark_perf': YTD_excess_benchmark_perf, 'YTD_excess_mean_perf': YTD_excess_mean_perf}

    def new_single_factor_bt(self, predict_days, factor_df, stock_pool, index_dict, class_num, stock_close_df, stock_adj_df):
        """
        简化单因子回测：用复权收盘价算 predict_days 远期收益，按因子分层为 class_num 档，
        输出各调仓日分层平均超额（并 plot 累计曲线）。不做 Barra 中性与换手细拆。
        """
        stock_adj_close_df = stock_adj_df * stock_close_df
        F5D_return_df = stock_adj_close_df.shift(-predict_days) / stock_adj_close_df - 1
        class5_dict = {}
        # ---------- 对每个因子观测日 column_name：股票池 → 分层标签 → 组内远期收益均值 ----------
        for column_name, column_data in factor_df.T.iteritems():
            if stock_pool == '000300' or stock_pool == '000905' or stock_pool == '000906' or stock_pool == '000852' or stock_pool == 'H00922' or stock_pool == '998122' or stock_pool == '000985':
                opt_pool = list(index_dict[stock_pool][index_dict[stock_pool].index == column_name].iloc[0,
                                :].dropna().keys())
            elif stock_pool == "1800":
                opt_pool1 = list(index_dict['000906'][index_dict['000906'].index == column_name].iloc[0,
                                 :].dropna().keys())
                opt_pool2 = list(index_dict['000852'][index_dict['000852'].index == column_name].iloc[0,
                                 :].dropna().keys())
                opt_pool = opt_pool1 + opt_pool2
            elif stock_pool == "rest":
                stock_full_list = list(index_dict['000985'][index_dict['000985'].index == column_name].iloc[0,
                                       :].dropna().keys())
                opt_pool1 = list(index_dict['000906'][index_dict['000906'].index == column_name].iloc[0,
                                 :].dropna().keys())
                opt_pool2 = list(index_dict['000852'][index_dict['000852'].index == column_name].iloc[0,
                                 :].dropna().keys())
                stock_list = opt_pool1 + opt_pool2
                opt_pool = [x for x in stock_full_list if x not in stock_list]
            else:
                opt_pool = column_data.index

            column_data = column_data.reindex(opt_pool).sort_values(ascending=False)
            F5D_return_series = F5D_return_df.loc[column_name].reindex(opt_pool)
            F5D_return_series.name = 'F5D_return'
            group_num = column_data.shape[0] / class_num
            factor_ser = pd.Series([class_num - int(i / group_num) for i in range(column_data.shape[0])],
                                   index=column_data.index, name=column_name)
            cross_df = pd.DataFrame([F5D_return_series, factor_ser]).T
            cross_df.groupby(cross_df[column_name]).mean()
            class5_series = (cross_df.groupby(cross_df[column_name]).mean()['F5D_return']) / predict_days
            class5_series -= class5_series.mean()
            class5_dict[column_name] = class5_series
        class5_df = pd.DataFrame(class5_dict).dropna(axis=1)
        class5_df.sort_index(ascending=False, inplace=True)
        cum_df = (1 + class5_df.T).cumprod() - 1
        cum_df.plot()
        plt.title(stock_pool)
        plt.show()
        cum_df.iloc[-1, :].plot(kind='bar')
        plt.title(stock_pool)
        plt.show()
        return class5_df

    def single_factor_m_test(
            self, adjust, start, end, tc, class_num, factor_df, barra_df, stock_df,
            index_dict, stock_pool, barra_neutral, size_neutral, indus_neutral, style='NO'):
        """
        单因子月频分层回测：逻辑与 single_factor_d_test 类似，但调仓按自然月首尾日切段（m_date_str），
        IC 键用 factor_date。返回字典结构与 d_test 相近（含 ls_perf、月度/YTD 表等）。
        """

        mongodata = MONGO_DATA()
        all_dates = mongodata.get_dates_till_end(end)
        full_daily_date_str = mongodata.get_all_dates(start, end)
        backtestYear = list(np.sort(list(set([x[0:4] for x in full_daily_date_str]))))
        style_dates = list(factor_df.index)
        ic_dict = {}
        c5_m_df = pd.DataFrame()
        codes5_m_df = pd.DataFrame()
        spread_dict = {}
        class5_list = []
        fiscal_performance1 = {}
        fiscal_performance2 = {}
        ic_mean = {}
        holding = []
        holding_s = []

        # ---------- 按年 → 按每月最后交易日为 bt_end_date，月初为 bt_start_date ----------
        for j in range(len(backtestYear)):
            holding_year = []
            holding_s_year = []
            # print(backtestYear[j])
            month_list = list(np.sort(list(set([x[5:7] for x in full_daily_date_str if backtestYear[j] in x]))))
            date_list = [x for x in full_daily_date_str if str(backtestYear[j]) in x]
            m_date_str = [[y for y in date_list if x == y[5:7]][-1] for x in month_list]
            fiscal_class5_list = []
            ic_list = []
            for i in range(len(m_date_str)):
                bt_end_date = m_date_str[i]
                m_name = bt_end_date[5:7]
                bt_start_date = [x for x in date_list if x[5:7] == m_name][0]
                # print(bt_start_date)
                factor_date = [x for x in style_dates if x < bt_start_date][-1]
                trade_date = [x for x in all_dates if x < bt_start_date][-1]

                cross_df = pd.DataFrame(preprocessing.scale(factor_df.loc[factor_date]))

                cross_df.index = factor_df.columns
                r_df = ((1 + stock_df.loc[bt_start_date:bt_end_date] / 100.0).cumprod() - 1).iloc[-1]

                if barra_neutral == True:
                    barra_date = [x for x in barra_df.index if x <= trade_date][-1]
                    barra = pd.DataFrame(barra_df.loc[barra_date])

                    if style == 'Size':
                        risk_list = ['BETA', 'MOMENTUM', 'EARNYILD', 'RESVOL', 'GROWTH', 'BTOP', 'LEVERAGE', 'LIQUIDTY']
                    else:
                        risk_list = ['BETA', 'MOMENTUM', 'SIZE', 'EARNYILD', 'RESVOL', 'GROWTH', 'BTOP', 'LEVERAGE',
                                     'LIQUIDTY', 'SIZENL']

                    if size_neutral == True:
                        risk_list = ['SIZENL', 'SIZE']

                    if size_neutral == False:
                        risk_list = []

                    barra_risk = barra[risk_list]

                    df = pd.merge(cross_df, barra_risk, left_index=True, right_index=True)
                    if indus_neutral == True:
                        df = pd.merge(df, pd.get_dummies(barra['INDNAME']), left_index=True, right_index=True)
                    df[0] = df[0].fillna(df[0].mean())
                    liner = LinearRegression()
                    if df[0].dropna().shape[0] == 0:
                        continue
                    model = liner.fit(df.iloc[:, 1:].values, df.iloc[:, 0].values)
                    pred = model.predict(df.iloc[:, 1:].values)
                    resid = df.iloc[:, 0].values - pred
                    df[0] = list(resid)
                    cross_df = pd.merge(df[0], r_df, left_index=True, right_index=True, how='outer')
                else:
                    barra_date = [x for x in barra_df.index if x <= trade_date][-1]
                    barra = pd.DataFrame(barra_df.loc[barra_date])
                    cross_df = cross_df.reindex(barra.index)
                    cross_df = pd.merge(cross_df, r_df, left_index=True, right_index=True, how='outer')


                # stock_pool
                if stock_pool == '000300' or stock_pool == '000905' or stock_pool == '000906' or stock_pool == '000852' or stock_pool =='H00922' or stock_pool =='998122':
                    stock_list = list(index_dict[stock_pool][index_dict[stock_pool].index == trade_date].iloc[0,
                                      :].dropna().keys())
                elif stock_pool == "1800":
                    opt_pool1 = list(index_dict['000906'][index_dict['000906'].index == trade_date].iloc[0,
                                    :].dropna().keys())
                    opt_pool2 =list(index_dict['000852'][index_dict['000852'].index == trade_date].iloc[0,
                                    :].dropna().keys())
                    stock_list = opt_pool1 + opt_pool2
                elif stock_pool == "rest":
                    stock_full_list = cross_df.index
                    opt_pool1 = list(index_dict['000906'][index_dict['000906'].index == trade_date].iloc[0,
                                    :].dropna().keys())
                    opt_pool2 =list(index_dict['000852'][index_dict['000852'].index == trade_date].iloc[0,
                                    :].dropna().keys())
                    stock_list = opt_pool1 + opt_pool2
                    stock_list=[x for x in stock_full_list if x not in stock_list]

                else:
                    stock_list = cross_df.index
                stock_list = mongodata.tradeStatusDelete(stock_list, trade_date,bt_start_date, adjust)
                if stock_pool == '998122':
                    stock_list = mongodata.delete_mini_weight(stock_list,trade_date, stock_pool)

                cross_df = cross_df.reindex(stock_list)

                ic_dict[factor_date] = cross_df.dropna().corr(method='spearman').iloc[-1][0]
                ic_list.append(ic_dict[factor_date])


                class5_df = cross_df.sort_values(by=0, ascending=False).dropna()
                if list(class5_df[0]) == [] or class5_df[0].shape[0] < 50:
                    continue
                c5_m_df[factor_date] = [class5_df.iloc[x:min(x + int(class5_df.shape[0] / class_num), class5_df.shape[0])][
                                            bt_end_date].mean() for x in
                                        range(0, class5_df.shape[0], int(class5_df.shape[0] / class_num))][0:class_num]
                codes5_m_df[factor_date] = [class5_df.iloc[x:min(x + int(class5_df.shape[0] / class_num), class5_df.shape[0])][
                                                bt_end_date].index for x in
                                            range(0, class5_df.shape[0], int(class5_df.shape[0] / class_num))][0:class_num]
                w_s = pd.Series([1 / codes5_m_df[factor_date][0].shape[0]] * codes5_m_df[factor_date][0].shape[0],
                                codes5_m_df[factor_date][0])
                holding.append(pd.DataFrame(w_s, columns=[factor_date]))
                holding_year.append(pd.DataFrame(w_s, columns=[factor_date]))

                w_s = pd.Series(
                    [1 / codes5_m_df[factor_date][class_num - 1].shape[0]] * codes5_m_df[factor_date][class_num - 1].shape[0],
                    codes5_m_df[factor_date][class_num - 1])
                holding_s.append(pd.DataFrame(w_s, columns=[factor_date]))
                holding_s_year.append(pd.DataFrame(w_s, columns=[factor_date]))

                spread_dict[factor_date] = c5_m_df[factor_date].iloc[0] - c5_m_df[factor_date].iloc[-1]
                class5_stock = [class5_df.iloc[x:min(x + int(class5_df.shape[0] / class_num), class5_df.shape[0])][
                                    0].index.to_list() for x in
                                range(0, class5_df.shape[0], int(class5_df.shape[0] / class_num))][0:class_num]
                current_class5 = pd.DataFrame(
                    [(stock_df.loc[bt_start_date:bt_end_date] / 100.0)[x].mean(axis=1) for x in class5_stock]).T

                # class5_list.append(pd.DataFrame([(stock_df.loc[bt_start_date:bt_end_date]/100.0)[x].mean(axis=1) for x in class5_stock]).T)
                class5_list.append(current_class5)
                fiscal_class5_list.append(current_class5)
            if ic_list == []:
                continue
            ic_mean[backtestYear[j]] = np.mean(ic_list)
            if fiscal_class5_list == []:
                continue
            c1_to = pd.concat(holding_year, axis=1).T.fillna(0)
            c1_to = c1_to.reset_index(level=None, drop=False, inplace=False, col_level=0, col_fill='').drop_duplicates(
                'index').set_index('index')
            c1_to_df = abs(c1_to - c1_to.shift(1)).sum(axis=1) / 2
            s_to = pd.concat(holding_s_year, axis=1).T.fillna(0)
            s_to = s_to.reset_index(level=None, drop=False, inplace=False, col_level=0, col_fill='').drop_duplicates(
                'index').set_index('index')
            s_to_df = abs(s_to - s_to.shift(1)).sum(axis=1) / 2

            fiscal_df = pd.concat(fiscal_class5_list)
            fiscal_df['c1_to'] = c1_to_df * tc
            fiscal_df['s_to'] = s_to_df * tc
            fiscal_df.fillna(0, inplace=True)
            fiscal_df[0] = fiscal_df[0] - fiscal_df['c1_to']
            fiscal_df.iloc[:, -3] = fiscal_df.iloc[:, -3] + fiscal_df['s_to']

            fiscal_performance1[backtestYear[j]] = self.class_analysis(pd.concat(fiscal_class5_list), stock_df['b1'].reindex(
                pd.concat(fiscal_class5_list).index))
            fiscal_performance2[backtestYear[j]] = self.class_analysis(pd.concat(fiscal_class5_list), stock_df['b2'].reindex(
                pd.concat(fiscal_class5_list).index))

        if class5_list == []:
            return

        # ---------- 全样本换手扣费与绩效汇总（月频版，计算路径同 d_test） ----------
        c1_to = pd.concat(holding, axis=1).T.fillna(0)
        c1_to = c1_to.reset_index(level=None, drop=False, inplace=False, col_level=0, col_fill='').drop_duplicates(
            'index').set_index('index')
        c1_to_df = abs(c1_to - c1_to.shift(1)).sum(axis=1) / 2
        s_to = pd.concat(holding_s, axis=1).T.fillna(0)
        s_to = s_to.reset_index(level=None, drop=False, inplace=False, col_level=0, col_fill='').drop_duplicates(
            'index').set_index('index')
        s_to_df = abs(s_to - s_to.shift(1)).sum(axis=1) / 2

        class5_df = pd.concat(class5_list)
        class5_df['c1_to'] = c1_to_df * tc
        class5_df['s_to'] = s_to_df * tc
        class5_df.fillna(0, inplace=True)
        class5_df[0] = class5_df[0] - class5_df['c1_to']
        class5_df.iloc[:, -3] = class5_df.iloc[:, -3] + class5_df['s_to']

        ic_df = pd.Series(ic_dict)
        c5_m_r = c5_m_df.T.mean()
        spread_m_df = pd.Series(spread_dict)
        class5_df = class5_df.iloc[:, 0:-2]

        class_performance1 = self.class_analysis(class5_df, stock_df['b1'])
        class_performance2 = self.class_analysis(class5_df, stock_df['b2'])

        class5_df.index = pd.DatetimeIndex(class5_df.index)
        ic_df.index = pd.DatetimeIndex(ic_df.index)
        c5_m_df = c5_m_df.T
        c5_m_df.index = pd.DatetimeIndex(c5_m_df.index)

        final_df = pd.DataFrame()
        ic_df.index = pd.DatetimeIndex(ic_df.index)

        c1_to_df.index = pd.DatetimeIndex(c1_to_df.index)
        s_to_df.index = pd.DatetimeIndex(s_to_df.index)

        c5_m_df = class5_df.iloc[:, :class_num].apply(lambda x: x - class5_df.iloc[:, :class_num].mean(axis=1))
        c5_m_r = c5_m_df.mean(axis=0)

        for year in fiscal_performance1.keys():
            normal_res = [fiscal_performance1[year]['sharpe_ratio']['spread'],
                          fiscal_performance1[year]['ann_r']['spread'], fiscal_performance1[year]['sigma']['spread'],
                          fiscal_performance1[year]['calmar_ratio']['spread'],
                          fiscal_performance1[year]['max_drawdown']['spread']]

            if year not in [str(x)[0:4] for x in ic_df.index]:
                ic = 0
            else:
                ic = ic_df.loc[str(year)].mean()

            if ic > 0:

                ic_suc = ic_df.loc[str(year)][ic_df.loc[str(year)] > 0].shape[0] / ic_df.loc[str(year)].shape[0]
                ic_pnl_ratio = abs(ic_df.loc[str(year)][ic_df.loc[str(year)] > 0].mean() / ic_df.loc[str(year)][
                    ic_df.loc[str(year)] < 0].mean())
            elif ic < 0:
                ic_suc = ic_df.loc[str(year)][ic_df.loc[str(year)] < 0].shape[0] / ic_df.loc[str(year)].shape[0]
                ic_pnl_ratio = abs(ic_df.loc[str(year)][ic_df.loc[str(year)] < 0].mean() / ic_df.loc[str(year)][
                    ic_df.loc[str(year)] > 0].mean())
            else:
                ic_suc = 0
                ic_pnl_ratio = 0
                ir = 0
            if year in [str(x)[0:4] for x in ic_df.index]:
                ir = (ic_df.loc[str(year)].mean() / ic_df.loc[str(year)].std()) * np.sqrt(ic_df.loc[str(year)].shape[0])
            c1_rr = (((class5_df.loc[str(year)][0] - class5_df.loc[str(year)]['b1']) + 1).cumprod() - 1).iloc[-1]
            c2_rr = (((class5_df.loc[str(year)][0] - class5_df.loc[str(year)]['b2']) + 1).cumprod() - 1).iloc[-1]
            c3_rr = (((class5_df.loc[str(year)][0] - class5_df.loc[str(year)].iloc[:, 0:class_num].mean(
                axis=1)) + 1).cumprod() - 1).iloc[-1]

            c5 = list(c5_m_df.loc[str(year)].mean())

            if year in [str(x)[0:4] for x in ic_df.index]:
                c1_to_year = c1_to_df.loc[str(year)].mean()
                s_to_year = s_to_df.loc[str(year)].mean()

            else:
                c1_to_year = 0
                s_to_year = 0

            final_df[year] = (
                        [c1_to_year, s_to_year] + normal_res + [ic, ir, c1_rr, c2_rr, c3_rr, ic_suc, ic_pnl_ratio] + c5)

        if ic_df.mean() > 0:

            ic_suc = ic_df[ic_df > 0].shape[0] / ic_df.shape[0]
            ic_pnl_ratio = abs(ic_df[ic_df > 0].mean() / ic_df[ic_df < 0].mean())
        else:
            ic_suc = ic_df[ic_df < 0].shape[0] / ic_df.shape[0]
            ic_pnl_ratio = abs(ic_df[ic_df < 0].mean() / ic_df[ic_df > 0].mean())

        final_df['history'] = [c1_to_df.mean(), s_to_df.mean()
                                  , class_performance1['sharpe_ratio']['spread']
                                  , class_performance1['ann_r']['spread']
                                  , class_performance1['sigma']['spread']
                                  , class_performance1['calmar_ratio']['spread']
                                  , class_performance1['max_drawdown']['spread']
                                  , ic_df.mean()
                                  , np.sqrt(ic_df.shape[0]) * (ic_df.mean() / ic_df.std())
                                  , (1 + (((class5_df[0] - class5_df['b1']) + 1).cumprod() - 1).iloc[-1]) ** (
                                           252 / class5_df.shape[0]) - 1
                                  , (1 + (((class5_df[0] - class5_df['b2']) + 1).cumprod() - 1).iloc[-1]) ** (
                                           252 / class5_df.shape[0]) - 1
                                  , (1 + (
                        ((class5_df[0] - class5_df.iloc[:, 0:class_num].mean(axis=1)) + 1).cumprod() - 1).iloc[-1]) ** (
                                           252 / class5_df.shape[0]) - 1
                                  , ic_suc, ic_pnl_ratio] + list(c5_m_r)

        final_df = final_df.T

        final_df.columns = ['c1_to', 's_to', 'sharpe', 'ann_r', 'vol', 'calmar', 'max_drawdown', 'ic', 'icir', 'c1_rr',
                            'c2_rr', 'c3_rr', 'ic_suc', 'ic_pnl_ratio'] + ['c%s' % (str(x + 1)) for x in
                                                                           range(class_num)]
        r1 = class5_df[0] - class5_df['b1']
        r2 = class5_df[0] - class5_df['b2']
        r = class5_df[0]

        daily_er = pd.Series(class5_df[0]-class5_df['b1'])
        excess_benchmark_month_df = self.month_ret_table(daily_er, final_df['c1_rr'])
        excess_mean_month_df = self.month_ret_table(class5_df['spread'], final_df['c3_rr'])
        YTD_excess_benchmark_perf = self.YTD_analysis(daily_er, end)
        YTD_excess_mean_perf = self.YTD_analysis(class5_df['spread'], end)

        return {'codes': codes5_m_df, 'r': r, 'r1': r1, 'r2': r2, 'spread': class5_df['spread'],
                'performance1': class_performance1, 'performance2': class_performance2,
                'fiscal_performance1': fiscal_performance1, 'fiscal_performance2': fiscal_performance2, 'ic_df': ic_df,
                'c5_m_r': c5_m_r, 'spread_m_df': spread_m_df, 'class5_df': class5_df,'ls_perf': final_df,
                'excess_benchmark_month_df':excess_benchmark_month_df,'excess_mean_month_df':excess_mean_month_df,
                'YTD_excess_benchmark_perf': YTD_excess_benchmark_perf, 'YTD_excess_mean_perf': YTD_excess_mean_perf}

    def long_only_d_bt(
            self, adjust, tc, benchmark, factor_df, stock_df, index_dict, stock_pool, start, end,
            days, cons_dict, class_num, adjust_mono, opt_algo=None, opt_type='MOSEK'):
        """
        多头 + 组合优化日频回测：按每段 days 调仓，用 PortOpt.optimize_daily_weight 在约束下最大化因子暴露；
        权重乘以区间内股票收益得组合收益，减基准、扣换手 tc；输出按年绩效、持仓、月度/YTD 超额。
        adjust_mono: True 时将因子转为分层单调得分；opt_algo 可注入自定义优化器，默认 PortOpt。
        """

        mongodata = MONGO_DATA()
        opt = PortOpt() if opt_algo is None else opt_algo

        # ---------- 基准日收益序列 ----------
        benchmark_return = mongodata.getDailyReturnDB(benchmark, start, end)
        benchmark_return = pd.Series(benchmark_return[0],index=benchmark_return[1])

        all_dates = mongodata.get_dates_till_end(end)
        full_daily_date_str = mongodata.get_all_dates(start,end)
        backtestYear = list(np.sort(list(set([x[0:4] for x in full_daily_date_str]))))
        style_dates = list(factor_df.index)
        r_list = []
        performance,turnover = {},{}
        holding = []

        # ---------- 按年、按段 days：定池 → 因子 → CVX 权重 → 区间组合收益 vs 基准 ----------
        for j in range(len(backtestYear)):

            date_list = [x for x in full_daily_date_str if str(backtestYear[j]) in x]
            test_days = [date_list[x * days:min(x * days + days, len(date_list))] for x in
                         range(int(len(date_list) / days) + 1)]
            test_days = [x for x in test_days if x != []]

            relative_list = []
            holding_y = []
            for i in range(len(test_days)):
                bt_end_date = test_days[i][-1]

                bt_start_date = test_days[i][0]

                factor_date = [x for x in style_dates if x < bt_start_date][-1]
                trade_date = [x for x in all_dates if x < bt_start_date][-1]

                # ---------- 股票池（指数/1800/因子全截面）与可交易过滤 ----------
                if stock_pool == '000300' or stock_pool == '000905' or stock_pool == '000906' or stock_pool == '000852' or stock_pool =='H00922' or stock_pool =='998122':
                    opt_pool = list(index_dict[stock_pool][index_dict[stock_pool].index == trade_date].iloc[0,
                                      :].dropna().keys())
                elif stock_pool == "1800":
                    opt_pool1 = list(index_dict['000906'][index_dict['000906'].index == trade_date].iloc[0,
                                    :].dropna().keys())
                    opt_pool2 =list(index_dict['000852'][index_dict['000852'].index == trade_date].iloc[0,
                                    :].dropna().keys())
                    opt_pool = opt_pool1 + opt_pool2
                else:
                    opt_pool = factor_df.loc[factor_date].index

                permit_pool = mongodata.tradeStatusDelete(opt_pool, trade_date,bt_start_date, adjust)
                if stock_pool == '998122':
                    permit_pool = mongodata.delete_mini_weight(permit_pool,trade_date, stock_pool)

                restrict_pool = [x for x in opt_pool if x not in permit_pool]

                # restrict_pool = opt_pool.difference(permit_pool)
                factor_ser = factor_df.loc[factor_date].reindex(opt_pool).sort_values(ascending=False)
                if adjust_mono == True:
                    group_num =factor_ser.shape[0]/class_num
                    factor_ser = pd.Series([class_num-int(i/group_num) for i in range(factor_ser.shape[0])],index = factor_ser.index,name = factor_date)

                # ---------- CVXPY：在 cons_dict 约束下求解最优权重 ----------
                stock_w = opt.optimize_daily_weight(opt_pool, permit_pool, restrict_pool, factor_ser, factor_date,
                                                  benchmark, cons_dict,opt_type)

                month_holding = pd.DataFrame(stock_w)
                # month_holding.columns = ['w']
                month_holding.columns = [bt_start_date]

                if len(holding_y) >0:
                    a_turnover =  (month_holding-holding_y[-1]).abs().sum(axis=0).iloc[0]/2
                else:
                    a_turnover = 0

                holding.append(month_holding)
                holding_y.append(month_holding)

                # port_m_ts = ((stock_df.loc[bt_start_date:bt_end_date][list(stock_w.index)] / 100.0).fillna(0)).dot(stock_w)
                # ---------- 加权组合累计收益 → 日收益序列，首日扣单边换手费率 ----------
                temp_port = ((1 + (
                            stock_df.loc[bt_start_date:bt_end_date].reindex(columns=stock_w.index) / 100.0).fillna(
                    0)).cumprod() - 1).dot(stock_w)
                port_m_ts = (1 + temp_port).pct_change()
                port_m_ts.iloc[0] = temp_port.iloc[0]

                port_m_ts.loc[bt_start_date] -= a_turnover*tc
                b_m_ts = benchmark_return[bt_start_date:bt_end_date]

                relative_list.append(port_m_ts - b_m_ts)
                r_list.append(port_m_ts - b_m_ts)
            exce_r = pd.DataFrame(pd.concat(relative_list))
            performance[backtestYear[j]] = self.class_analysis(exce_r,pd.Series(0, index=exce_r.index))
            turnover[backtestYear[j]] = pd.Series((pd.concat(holding_y, axis=1).T - pd.concat(holding_y, axis=1).T.shift(1)).abs().sum(axis=1) / 2).mean()

        all_exce_r = pd.DataFrame(pd.concat(r_list))
        class_performance1 = self.class_analysis(all_exce_r,pd.Series(0, index=all_exce_r.index))

        final_df = pd.DataFrame()
        for year in performance.keys():
            final_df[year] = [performance[year]['sharpe_ratio']['spread'], performance[year]['ann_r']['spread'],
                          performance[year]['sigma']['spread'], performance[year]['calmar_ratio']['spread'],
                          performance[year]['max_drawdown']['spread'],turnover[year]]


        final_df['history'] = [class_performance1['sharpe_ratio']['spread']
                                  , class_performance1['ann_r']['spread']
                                  , class_performance1['sigma']['spread']
                                  , class_performance1['calmar_ratio']['spread']
                                  , class_performance1['max_drawdown']['spread']
                                  , pd.Series((pd.concat(holding, axis=1).T - pd.concat(holding, axis=1).T.shift(1)).abs().sum(axis=1) / 2).mean()
                               ]
        final_df = final_df.T
        final_df.columns = ['sharpe_ratio', 'ann_r', 'sigma', 'calmar_ratio', 'max_drawdown', 'turnover']

        excess_benchmark_month_df = self.month_ret_table(all_exce_r['spread'], final_df['ann_r'])
        YTD_excess_perf = self.YTD_analysis(all_exce_r['spread'], end)

        return {'final_df':final_df, 'excess_series':all_exce_r['spread'], 'holding':pd.concat(holding,axis=1),
                'excess_benchmark_month_df':excess_benchmark_month_df,'YTD_excess_perf':YTD_excess_perf}

    def long_only_m_bt(self, adjust, tc, benchmark, factor_df, stock_df, index_dict, stock_pool, start, end, cons_dict, opt_type):
        """
        多头月频优化回测：按自然月切分，每月初至月末持有优化权重；optimize_daily_weight 传入 is_daily=False 用月频 Barra。
        返回结构与 long_only_d_bt 相同（final_df、持仓、月度/YTD 超额）。
        """
        mongodata = MONGO_DATA()
        opt = PortOpt()
        benchmark_return = mongodata.getDailyReturnDB(benchmark, start, end)
        benchmark_return = pd.Series(benchmark_return[0], index=benchmark_return[1])
        all_dates = mongodata.get_dates_till_end(end)
        full_daily_date_str = mongodata.get_all_dates(start, end)
        backtestYear = list(np.sort(list(set([x[0:4] for x in full_daily_date_str]))))
        style_dates = list(factor_df.index)
        r_list = []
        performance, turnover = {}, {}
        holding = []
        mean_return_list = []
        for j in range(len(backtestYear)):
            month_list = list(np.sort(list(set([x[5:7] for x in full_daily_date_str if backtestYear[j] in x]))))
            date_list = [x for x in full_daily_date_str if str(backtestYear[j]) in x]
            m_date_str = [[y for y in date_list if x == y[5:7]][-1] for x in month_list]
            relative_list = []
            holding_y = []

            for i in range(len(m_date_str)):
                bt_end_date = m_date_str[i]
                m_name = bt_end_date[5:7]
                bt_start_date = [x for x in date_list if x[5:7] == m_name][0]


                factor_date = [x for x in style_dates if x < bt_start_date][-1]
                trade_date = [x for x in all_dates if x < bt_start_date][-1]

                if stock_pool == '000300' or stock_pool == '000905' or stock_pool == '000906' or stock_pool == '000852' or stock_pool =='H00922' or stock_pool =='998122':
                    opt_pool = list(index_dict[stock_pool][index_dict[stock_pool].index == trade_date].iloc[0,
                                    :].dropna().keys())
                elif stock_pool == "1800":
                    opt_pool1 = list(index_dict['000906'][index_dict['000906'].index == trade_date].iloc[0,
                                    :].dropna().keys())
                    opt_pool2 =list(index_dict['000852'][index_dict['000852'].index == trade_date].iloc[0,
                                    :].dropna().keys())
                    opt_pool = opt_pool1 + opt_pool2
                else:
                    opt_pool = factor_df.loc[factor_date].index
                permit_pool = mongodata.tradeStatusDelete(opt_pool, trade_date, bt_start_date, adjust)
                if stock_pool == '998122':
                    permit_pool = mongodata.delete_mini_weight(permit_pool,trade_date, stock_pool)

                restrict_pool = [x for x in opt_pool if x not in permit_pool]

                factor_ser = factor_df.loc[factor_date].reindex(opt_pool)
                # len(restrict_pool)/len(opt_pool)
                stock_w = opt.optimize_daily_weight(opt_pool, permit_pool, restrict_pool, factor_ser, factor_date,
                                                    benchmark, cons_dict,opt_type,False)

                month_holding = pd.DataFrame(stock_w)
                month_holding.columns = [bt_start_date]

                if len(holding_y) >0:
                    a_turnover =  (month_holding-holding_y[-1]).abs().sum(axis=0).iloc[0]/2
                else:
                    a_turnover = 0

                holding.append(month_holding)
                holding_y.append(month_holding)

                # port_m_ts = (
                #     (stock_df.loc[bt_start_date:bt_end_date].reindex(columns=stock_w.index) / 100.0).fillna(0)).dot(
                #     stock_w)
                temp_port = ((1+(stock_df.loc[bt_start_date:bt_end_date].reindex(columns=stock_w.index) / 100.0).fillna(0)).cumprod()-1).dot(stock_w)
                port_m_ts = (1+temp_port).pct_change()
                port_m_ts.iloc[0] = temp_port.iloc[0]
                mean_return_list.append(stock_df.loc[bt_start_date:bt_end_date].reindex(columns=stock_w.index).mean(axis=1))
                port_m_ts.loc[bt_start_date] -= a_turnover*tc
                b_m_ts = benchmark_return[bt_start_date:bt_end_date]

                relative_list.append(port_m_ts - b_m_ts)
                r_list.append(port_m_ts - b_m_ts)
            exce_r = pd.DataFrame(pd.concat(relative_list))
            performance[backtestYear[j]] = self.class_analysis(exce_r, pd.Series(0, index=exce_r.index))
            turnover[backtestYear[j]] = pd.Series(
                (pd.concat(holding_y, axis=1).T - pd.concat(holding_y, axis=1).T.shift(1)).abs().sum(axis=1) / 2).mean()

        all_exce_r = pd.DataFrame(pd.concat(r_list))
        class_performance1 = self.class_analysis(all_exce_r, pd.Series(0, index=all_exce_r.index))
        final_df = pd.DataFrame()
        for year in performance.keys():
            final_df[year] = [performance[year]['sharpe_ratio']['spread'], performance[year]['ann_r']['spread'],
                              performance[year]['sigma']['spread'], performance[year]['calmar_ratio']['spread'],
                              performance[year]['max_drawdown']['spread'], turnover[year]]

        final_df['history'] = [class_performance1['sharpe_ratio']['spread']
            , class_performance1['ann_r']['spread']
            , class_performance1['sigma']['spread']
            , class_performance1['calmar_ratio']['spread']
            , class_performance1['max_drawdown']['spread']
            , pd.Series(
                (pd.concat(holding, axis=1).T - pd.concat(holding, axis=1).T.shift(1)).abs().sum(axis=1) / 2).mean()
                               ]
        final_df = final_df.T
        final_df.columns = ['sharpe_ratio', 'ann_r', 'sigma', 'calmar_ratio', 'max_drawdown', 'turnover']

        excess_benchmark_month_df = self.month_ret_table(all_exce_r['spread'], final_df['ann_r'])
        YTD_excess_perf= self.YTD_analysis(all_exce_r['spread'],end)

        return {'final_df': final_df, 'excess_series': all_exce_r['spread'], 'holding':pd.concat(holding,axis=1),
                'excess_benchmark_month_df':excess_benchmark_month_df,'YTD_excess_perf':YTD_excess_perf}


class Trade(object):
    """按给定因子日与交易日，拉取股票池并调用组合优化得到当期权重。"""

    def get_trade_weight(self, factor_date, trade_date, factor_ser, benchmark, stock_pool, cons_dict, is_daily):
        mongodata = MONGO_DATA()
        index_dict = mongodata.prepare_index(factor_date, trade_date)
        if stock_pool == '000300' or stock_pool == '000905' or stock_pool == '000906' or stock_pool == '000852' or stock_pool == 'H00922' or stock_pool == '998122':
            opt_pool = list(index_dict[stock_pool][index_dict[stock_pool].index == trade_date].iloc[0,
                            :].dropna().keys())
        else:
            opt_pool = factor_ser.index
        adjust = False if factor_date == trade_date else True
        permit_pool = mongodata.tradeStatusDelete(opt_pool, factor_date, trade_date, adjust)
        restrict_pool = [x for x in opt_pool if x not in permit_pool]

        adj_factor_ser = factor_ser.reindex(opt_pool)
        opt = PortOpt()
        stock_w = opt.optimize_daily_weight(opt_pool, permit_pool, restrict_pool, adj_factor_ser, factor_date,
                                            benchmark, cons_dict, is_daily)
        return stock_w

    def cal_porf(self, factor_date, trade_date, end_date, benchmark):
        """占位：未实现组合收益计算。"""
        pass


class PortOpt(object):
    """凸优化组合构建：在权重和为 1、非负等约束下最大化行业中性 z-score 后的因子暴露；可选相对基准的个股权重/行业/Barra/跟踪误差约束。"""

    def __init__(self):
        pass

    def optimize_daily_weight(self, opt_pool, permit_pool, restrict_pool, factor_ser, score_date, benchmark_code, cons, opt, is_daily=True):
        """
        求解 w* = argmax w'·factor_z，s.t. sum(w)=1, w>=0，及 cons 中的 stock_limit/ind_limit/barra_limit/tr_limit；
        restrict_pool 对应权重强制为 0。opt 为求解器名 'MOSEK' 或默认 ECOS，失败则回退 CVXOPT。
        """
        data = MONGO_DATA()

        # ---------- 基准成分权重（用于偏离约束） ----------
        benchmark_pool_weight = data.get_benchmark_pool_weight(score_date, benchmark_code)
        # ---------- Barra 暴露矩阵与因子协方差（日频或月频） ----------
        if is_daily == True:
            barra_df, barra_cov_df = data.get_barra_d_data(score_date)
        else:
            barra_df, barra_cov_df = data.get_barra_m_data(score_date)
        # ---------- GICS 行业标签（行业偏离约束用） ----------
        gics_ser = data.get_gics_data(score_date)

        barra_col = ['BETA', 'MOMENTUM', 'SIZE', 'EARNYILD', 'RESVOL', 'GROWTH', 'BTOP', 'LEVERAGE', 'LIQUIDTY', 'SIZENL']

        benchmark_pool_weight_opt = benchmark_pool_weight.reindex(index=opt_pool).fillna(0)
        gics_opt = gics_ser.reindex(index=opt_pool).fillna('-1')
        gics_dummy = pd.get_dummies(gics_opt)
        barra_df_nna = barra_df.reindex(index=opt_pool)
        barra_df_nna['INDNAME'] = barra_df_nna['INDNAME'].fillna('UNKNOWN')
        barra_df_nna[barra_col + ['SRISK%']] = barra_df_nna[barra_col + ['SRISK%']].apply(
            data.cal_fillna, method='ind_avg', ind=barra_df_nna['INDNAME'])
        barra_opt = barra_df_nna[barra_col]
        srisk_cov_opt = pd.DataFrame(
            np.diag(barra_df_nna['SRISK%'] ** 2), index=barra_df_nna.index, columns=barra_df_nna.index)
        barra_cov_opt = barra_cov_df
        factor_opt = factor_ser.reindex(index=opt_pool)
        factor_z_opt = data.cal_zscore(fac=factor_opt, method='ind', ind=gics_opt).fillna(0)

        restrict_id = list(map(lambda x: np.where(pd.Index(opt_pool) == x)[0][0], pd.Index(restrict_pool)))
        permit_id = list(map(lambda x: np.where(pd.Index(opt_pool) == x)[0][0], pd.Index(permit_pool)))
        curr_bw = benchmark_pool_weight_opt.values
        curr_w = cp.Variable(len(opt_pool))
        objective = cp.Maximize(factor_z_opt.values @ curr_w)
        constraints = [curr_w >= 0,
                       curr_w <= 1,
                       cp.sum(curr_w) == 1]

        if 'stock_limit' in cons.keys():
            constraints.append((curr_w[permit_id]-curr_bw[permit_id])<=cons['stock_limit'])
            constraints.append((curr_w[permit_id]-curr_bw[permit_id])>=-cons['stock_limit'])
        if 'ind_limit' in cons.keys():
            constraints.append((curr_w-curr_bw)@(gics_dummy)<=cons['ind_limit'])
            constraints.append((curr_w-curr_bw)@(gics_dummy)>=-cons['ind_limit'])
        if 'barra_limit' in cons.keys():
            cols=list(cons['barra_limit'].keys())
            lower_limit=pd.Series(cons['barra_limit']).str[0]
            upper_limit=pd.Series(cons['barra_limit']).str[1]
            constraints.append((curr_w-curr_bw)@(barra_opt[cols].values)<=upper_limit.values)
            constraints.append((curr_w-curr_bw)@(barra_opt[cols].values)>=lower_limit.values)
        if 'tr_limit' in cons.keys():
            tr=cp.quad_form((curr_w-curr_bw)@(barra_opt.values),barra_cov_opt.values)+\
                cp.quad_form(curr_w-curr_bw,srisk_cov_opt.values)
            constraints.append(tr<=cons['tr_limit']**2)
        if len(restrict_id)>0:
            constraints.append(curr_w[restrict_id]<=0)

        prob=cp.Problem(objective,constraints)
        # result=prob.solve(solver=cp.ECOS,verbose=False)
        t0 = time.time()
        if opt == 'MOSEK':
            prob.solve(solver='MOSEK', verbose=False)
        else:
            prob.solve(solver=cp.ECOS, verbose=False)
        if prob.status=='optimal':
            print(f' {score_date} 组合优化已完成，优化器：{opt} 用时：{time.time()-t0}')
        else:
            prob.solve(solver=cp.CVXOPT, verbose=False)
            if prob.status == 'optimal':
                print(f' {score_date} 组合优化已完成，优化器：CVXOPT, 用时：{time.time()-t0}')
            else:
                raise Exception('%s未找到最优解'%(score_date))

        opt_w=pd.Series(curr_w.value,index=opt_pool)
        opt_w[restrict_pool]=0
        opt_w[opt_w<0]=0

        return opt_w

    def optimize_daily_weight_cie(self, opt_pool, permit_pool, restrict_pool, factor_ser, score_date, benchmark_code, cons, opt, is_daily=True):
        """
        与 optimize_daily_weight 同构的另一入口（约束与求解流程一致），便于业务侧区分调用；
        实现为相同的 Barra + GICS + CVXPY 最大化因子暴露。
        """
        data = MONGO_DATA()

        # 基准权重、Barra、GICS、因子 z-score、CVX 求解（逻辑同 optimize_daily_weight）
        benchmark_pool_weight = data.get_benchmark_pool_weight(score_date, benchmark_code)
        #barra因子
        if is_daily == True:
            barra_df,barra_cov_df=data.get_barra_d_data(score_date)
        else:
            barra_df,barra_cov_df=data.get_barra_m_data(score_date)
        #gics行业
        gics_ser=data.get_gics_data(score_date)

        barra_col=['BETA', 'MOMENTUM', 'SIZE', 'EARNYILD', 'RESVOL', 'GROWTH','BTOP', 'LEVERAGE', 'LIQUIDTY', 'SIZENL']

        #填充空值
        benchmark_pool_weight_opt=benchmark_pool_weight.reindex(index=opt_pool).fillna(0)
        gics_opt=gics_ser.reindex(index=opt_pool).fillna('-1')
        gics_dummy=pd.get_dummies(gics_opt)
        barra_df_nna=barra_df.reindex(index=opt_pool)
        barra_df_nna['INDNAME']=barra_df_nna['INDNAME'].fillna('UNKNOWN')
        barra_df_nna[barra_col+['SRISK%']]=barra_df_nna[barra_col+['SRISK%']].apply(data.cal_fillna,method='ind_avg',ind=barra_df_nna['INDNAME'])
        barra_opt=barra_df_nna[barra_col]
        srisk_cov_opt=pd.DataFrame(np.diag(barra_df_nna['SRISK%']**2),index=barra_df_nna.index,columns=barra_df_nna.index)
        barra_cov_opt=barra_cov_df
        factor_opt=factor_ser.reindex(index=opt_pool)
        factor_z_opt=data.cal_zscore(fac=factor_opt,method='ind',ind=gics_opt).fillna(0)

        #组合优化
        restrict_id=list(map(lambda x:np.where(pd.Index(opt_pool)==x)[0][0],pd.Index(restrict_pool)))
        permit_id=list(map(lambda x:np.where(pd.Index(opt_pool)==x)[0][0],pd.Index(permit_pool)))
        curr_bw=benchmark_pool_weight_opt.values
        curr_w=cp.Variable(len(opt_pool))
        objective=cp.Maximize(factor_z_opt.values@curr_w)
        constraints=[curr_w>=0,
                      curr_w<=1,
                      cp.sum(curr_w)==1]
        if 'stock_limit' in cons.keys():
            constraints.append((curr_w[permit_id]-curr_bw[permit_id])<=cons['stock_limit'])
            constraints.append((curr_w[permit_id]-curr_bw[permit_id])>=-cons['stock_limit'])
        if 'ind_limit' in cons.keys():
            constraints.append((curr_w-curr_bw)@(gics_dummy)<=cons['ind_limit'])
            constraints.append((curr_w-curr_bw)@(gics_dummy)>=-cons['ind_limit'])
        if 'barra_limit' in cons.keys():
            cols=list(cons['barra_limit'].keys())
            lower_limit=pd.Series(cons['barra_limit']).str[0]
            upper_limit=pd.Series(cons['barra_limit']).str[1]
            constraints.append((curr_w-curr_bw)@(barra_opt[cols].values)<=upper_limit.values)
            constraints.append((curr_w-curr_bw)@(barra_opt[cols].values)>=lower_limit.values)
        if 'tr_limit' in cons.keys():
            tr=cp.quad_form((curr_w-curr_bw)@(barra_opt.values),barra_cov_opt.values)+\
                cp.quad_form(curr_w-curr_bw,srisk_cov_opt.values)
            constraints.append(tr<=cons['tr_limit']**2)
        if len(restrict_id)>0:
            constraints.append(curr_w[restrict_id]<=0)

        prob=cp.Problem(objective,constraints)
        # result=prob.solve(solver=cp.ECOS,verbose=False)
        t0 = time.time()
        if opt == 'MOSEK':
            prob.solve(solver='MOSEK', verbose=False)
        else:
            prob.solve(solver=cp.ECOS, verbose=False)
        if prob.status=='optimal':
            print(f' {score_date} 组合优化已完成，优化器：{opt} 用时：{time.time()-t0}')
        else:
            prob.solve(solver=cp.CVXOPT, verbose=False)
            if prob.status == 'optimal':
                print(f' {score_date} 组合优化已完成，优化器：CVXOPT, 用时：{time.time()-t0}')
            else:
                raise Exception('%s未找到最优解'%(score_date))

        opt_w=pd.Series(curr_w.value,index=opt_pool)
        opt_w[restrict_pool]=0
        opt_w[opt_w<0]=0

        return opt_w
