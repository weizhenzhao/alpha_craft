import pandas as pd
from sklearn import preprocessing
from sklearn.linear_model import LinearRegression
import numpy as np
import warnings
warnings.filterwarnings('ignore')

class Performance(object):
    def __init__(self):
        pass

    def get_max_drawdown(self, return_list):
        nv = np.array(return_list)
        if not isinstance(nv, np.ndarray):
            nv = nv.values
        if nv.ndim == 1:
            nv = nv.reshape(len(nv), 1)
        return [((np.maximum.accumulate(nv[:, x]) - nv[:, x]) / np.maximum.accumulate(nv[:, x])).max() for x in
                range(nv.shape[1])][0]

    def class_analysis(self, port, benchmark):
        """
        :param port_list:
        :param benchmark_list:
        :return:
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

        ann_r = (1 + cum_r) ** (252 / len(port)) - 1

        sigma = np.sqrt(252) * np.std(port)
        sharpe_ratio = ann_r / sigma
        if 'b1' in list(port.columns):

            relative_df = port.apply(lambda x: x - port['b1']).iloc[:, 0:-2]
        else:
            relative_df = port.apply(lambda x: x - port['b2']).iloc[:, 0:-2]
        information_ratio = (((relative_df + 1).cumprod() - 1).iloc[-1]) / (np.sqrt(252) * np.std(relative_df))

        te = relative_df.std() * np.sqrt(252)
        if 'b1' in list(port.columns):

            correlation = port[[0, 1, 2, 3, 4, 'b1']].corr()['b1'].iloc[0:-1]
        else:
            correlation = port[[0, 1, 2, 3, 4, 'b2']].corr()['b2'].iloc[0:-1]

        max_draw_down = (port + 1).cumprod().apply(lambda x: self.get_max_drawdown(x))
        calmar_ratio = ann_r / max_draw_down

        return {"max_drawdown": max_draw_down, "ann_r": ann_r, "sigma": sigma, "track_error": te, "sharpe_ratio":
            sharpe_ratio, "information_ratio": information_ratio, "correlation": correlation,
                'calmar_ratio': calmar_ratio}