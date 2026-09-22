#!/usr/bin/env python3
"""
根据 alpha 表达式计算因子值，并筛选出指定日期因子排序最靠前的股票
"""

import pandas as pd
import numpy as np
import os
import warnings
from scipy.stats import rankdata
warnings.filterwarnings('ignore')

# 兼容「直接运行脚本」与「作为包运行」
try:
    from .alphas_func import (
        Log, Delta, Delay, Corr, Cov, Sum, Prod, Mean, Std,
        Tsrank, Tsmax, Tsmin, Sign, Max, Min, Rowmax, Rowmin, Sma,
        Abs, Sequence, Regbeta, Decaylinear, Lowday, Highday, Wma,
        Count, Sumif, Returns
    )
except ImportError:
    from alphas_func import (
        Log, Delta, Delay, Corr, Cov, Sum, Prod, Mean, Std,
        Tsrank, Tsmax, Tsmin, Sign, Max, Min, Rowmax, Rowmin, Sma,
        Abs, Sequence, Regbeta, Decaylinear, Lowday, Highday, Wma,
        Count, Sumif, Returns
    )

# 创建一个全局变量来存储当前处理的 DataFrame（用于 Rank 函数获取日期信息）
_current_df = None

def set_current_df(df):
    """设置当前处理的 DataFrame"""
    global _current_df
    _current_df = df

def _ternary(cond, true_val, false_val):
    """逐元素三元运算，返回与 cond 同索引/同形状的 Series 或 DataFrame（供 alpha 表达式中 ? : 使用）"""
    arr = np.where(cond, true_val, false_val)
    if isinstance(cond, pd.DataFrame):
        return pd.DataFrame(arr, index=cond.index, columns=cond.columns)
    if isinstance(true_val, pd.DataFrame):
        return pd.DataFrame(arr, index=true_val.index, columns=true_val.columns)
    if isinstance(false_val, pd.DataFrame):
        return pd.DataFrame(arr, index=false_val.index, columns=false_val.columns)
    if isinstance(cond, pd.Series):
        return pd.Series(arr, index=cond.index)
    if isinstance(true_val, pd.Series):
        return pd.Series(arr, index=true_val.index)
    if isinstance(false_val, pd.Series):
        return pd.Series(arr, index=false_val.index)
    return arr


def debug_trace_stock(csv_file: str, alpha_expr: str, stock_code: str, target_date_str: str,
                     month: int = 3, day: int = 19):
    """
    诊断某只股票在目标日期的因子值为何为 NaN。
    逐步计算表达式的中间结果，定位 NaN 产生环节。
    """
    df = load_and_prepare_data(csv_file)
    df['future_return'] = compute_future_return(df)
    target_date = pd.to_datetime(target_date_str) if target_date_str else find_target_date(df, month, day)
    if target_date is None:
        print("错误: 无法确定目标日期")
        return
    date_range = df[df['dt'] <= target_date].copy()
    panel = long_to_panel(date_range)
    if stock_code not in panel['close'].columns:
        print(f"错误: 股票 {stock_code} 不在数据中")
        return
    
    # 提取该股票的时间序列（与 RL 算子窗口上限 20 日一致，略留余量）
    lookback = 40
    dates = panel['close'].index
    idx = dates.get_loc(target_date) if target_date in dates else len(dates) - 1
    start_idx = max(0, idx - lookback)
    slice_dates = dates[start_idx:idx + 1]
    
    vwap = panel['vwap'].loc[slice_dates, stock_code]
    close = panel['close'].loc[slice_dates, stock_code]
    volume = panel['volume'].loc[slice_dates, stock_code]
    amount = panel['amount'].loc[slice_dates, stock_code] if 'amount' in panel else volume * vwap
    returns = panel['returns'].loc[slice_dates, stock_code] if 'returns' in panel else close.pct_change()
    
    print(f"\n=== 诊断 {stock_code} @ {target_date.date()} ===\n")
    print("原始数据（最近若干天）:")
    tail_df = pd.DataFrame({
        'vwap': vwap.tail(12), 'close': close.tail(12), 'volume': volume.tail(12),
        'amount': amount.tail(12), 'returns': returns.tail(12)
    })
    print(tail_df.to_string())
    
    # 逐步计算（针对当前表达式结构）
    s1 = Tsrank(vwap, 8)
    s2 = returns
    s3 = np.maximum(s1, s2)
    s4 = s3 + amount
    s5 = np.maximum(s4, volume)
    s6 = s5.diff(10)
    s7 = np.log(s6)
    s8 = -1 * s7
    
    vals = {
        'TSRANK(VWAP,8)': s1.loc[target_date] if target_date in s1.index else np.nan,
        'RETURNS': s2.loc[target_date] if target_date in s2.index else np.nan,
        'MAX(tsrank,returns)': s3.loc[target_date] if target_date in s3.index else np.nan,
        'ADD(...,AMOUNT)': s4.loc[target_date] if target_date in s4.index else np.nan,
        'MAX(...,VOLUME)': s5.loc[target_date] if target_date in s5.index else np.nan,
        'DELTA(...,10)': s6.loc[target_date] if target_date in s6.index else np.nan,
        'LOG(...)': s7.loc[target_date] if target_date in s7.index else np.nan,
        '最终因子值': s8.loc[target_date] if target_date in s8.index else np.nan,
    }
    print("\n目标日各中间结果:")
    for name, v in vals.items():
        status = "→ NaN 来源" if (np.isnan(v) if isinstance(v, (int, float)) else (pd.isna(v))) else ""
        print(f"  {name}: {v} {status}")
    
    # 特别检查 LOG 输入
    delta_val = s6.loc[target_date] if target_date in s6.index else np.nan
    if pd.isna(delta_val):
        print("\n原因: DELTA(...,10) 为 NaN（可能前 10 天数据不足或有缺失）")
    elif delta_val <= 0:
        print(f"\n原因: LOG 输入 {delta_val} ≤ 0，导致 NaN")
    return vals


def _diagnose_log_div(parser, expr: str, panel: dict) -> dict:
    """诊断 LOG(≤0) 和 DIV(除数为0/NaN) 是否导致 NaN。返回统计 dict。"""
    stats = {'log_bad_count': 0, 'log_total': 0, 'div_bad_count': 0, 'div_total': 0}

    def _log_wrap(x):
        stats['log_total'] += 1
        if isinstance(x, (pd.DataFrame, pd.Series)):
            bad = (x <= 0) | np.isnan(x)
            n_bad = bad.sum()
            if n_bad > 0:
                stats['log_bad_count'] += int(n_bad)
        return np.log(x)

    def _div_wrap(x, y):
        stats['div_total'] += 1
        if isinstance(y, (pd.DataFrame, pd.Series)):
            bad = (y == 0) | np.isnan(y)
            n_bad = bad.sum()
            if n_bad > 0:
                stats['div_bad_count'] += int(n_bad)
        return x / y

    diag_func_map = {**parser.func_map, 'Log': _log_wrap, 'LOG': _log_wrap,
                     'DIV': _div_wrap}
    namespace = {'_ternary': _ternary, 'where': _where_panel, **diag_func_map, **panel}
    parsed = parser.parse_expression(expr)
    try:
        eval(parsed, {"__builtins__": {}}, namespace)
    except Exception:
        pass
    return stats


def _where_panel(condition, true_value, false_value):
    """面板下逐元素条件选择，与 _ternary 语义一致；供 ExtendedAlphaExpressionParser 解析出的 where(...) 在 create_alpha_function_panel 中使用。"""
    arr = np.where(condition, true_value, false_value)
    if isinstance(condition, pd.DataFrame):
        return pd.DataFrame(arr, index=condition.index, columns=condition.columns)
    if isinstance(true_value, pd.DataFrame):
        return pd.DataFrame(arr, index=true_value.index, columns=true_value.columns)
    if isinstance(false_value, pd.DataFrame):
        return pd.DataFrame(arr, index=false_value.index, columns=false_value.columns)
    if isinstance(condition, pd.Series):
        return pd.Series(arr, index=condition.index)
    if isinstance(true_value, pd.Series):
        return pd.Series(arr, index=true_value.index)
    if isinstance(false_value, pd.Series):
        return pd.Series(arr, index=false_value.index)
    return arr


def Rank(sr):
    """跨股票排序（按日期分组）
    
    对于 Series，按日期分组后，在每个日期内对所有股票进行排序
    """
    if isinstance(sr, pd.Series):
        global _current_df
        # 尝试从当前 DataFrame 获取日期信息
        if _current_df is not None and 'dt' in _current_df.columns:
            # 使用当前 DataFrame 的日期列
            dates = _current_df.loc[sr.index, 'dt'] if hasattr(sr, 'index') else _current_df['dt']
            # 按日期分组排序
            result = sr.groupby(dates).transform(lambda x: x.rank(method='min', pct=True))
            return result
        else:
            # 如果没有日期信息，直接排序（不推荐，但作为后备方案）
            return sr.rank(method='min', pct=True)
    else:
        # DataFrame 情况，使用原始函数
        try:
            from .alphas_func import Rank as OriginalRank
        except ImportError:
            from alphas_func import Rank as OriginalRank
        return OriginalRank(sr)


class AlphaExpressionParser:
    """解析 alpha 因子表达式并转换为可执行函数"""
    
    def __init__(self):
        # 映射函数名到实际函数
        self.func_map = {
            'Abs': Abs, 'Log': Log, 'Rank': Rank, 'Delta': Delta, 'Delay': Delay,
            'Corr': Corr, 'Cov': Cov, 'Sum': Sum, 'Prod': Prod, 'Mean': Mean,
            'Std': Std, 'Tsrank': Tsrank, 'Tsmax': Tsmax, 'Tsmin': Tsmin,
            'Sign': Sign, 'Max': Max, 'Min': Min, 'Rowmax': Rowmax, 'Rowmin': Rowmin,
            'Sma': Sma, 'Regbeta': Regbeta, 'Decaylinear': Decaylinear,
            'Lowday': Lowday, 'Highday': Highday, 'Wma': Wma, 'Count': Count,
            'Sumif': Sumif, 'Returns': Returns, 'Sequence': Sequence,
            # 基础二元运算符（支持 pandas DataFrame 逐元素运算）
            'ADD': lambda x, y: x + y, 'SUB': lambda x, y: x - y,
            'MUL': lambda x, y: x * y, 'DIV': lambda x, y: x / y
        }
        
        # 特征映射（支持大小写，以及扩展字段）
        self.feature_map = {
            'open': 'open', 'OPEN': 'open',
            'close': 'close', 'CLOSE': 'close',
            'high': 'high', 'HIGH': 'high',
            'low': 'low', 'LOW': 'low',
            'volume': 'volume', 'VOLUME': 'volume',
            'vwap': 'vwap', 'VWAP': 'vwap',
            'amount': 'amount', 'AMOUNT': 'amount',
            'returns': 'returns', 'RETURNS': 'returns'
        }
    
    def _convert_ternary_to_python(self, expr: str) -> str:
        """将 C 风格三元表达式 cond ? true_val : false_val 转为 Python 的 (true_val if cond else false_val)"""
        import re
        result = expr
        while '?' in result:
            # 从最右侧的 ? 开始处理（先处理最内层三元，避免已替换的 if/else 干扰条件边界）
            i = result.rfind('?')
            if i < 0:
                break
            # 找到与该 ? 配对的 :
            depth = 1
            j = i + 1
            while j < len(result) and depth > 0:
                if result[j] == '?':
                    depth += 1
                elif result[j] == ':':
                    depth -= 1
                j += 1
            if depth != 0:
                break
            end_colon = j - 1
            # 条件起始：从 i-1 向前扫描，找到与当前 ? 配对的 :（使 ternary_depth 从 0 变为 1 的 :）
            ternary_start = 0
            td = 0
            for k in range(i - 1, -1, -1):
                if result[k] == '?':
                    td -= 1
                elif result[k] == ':':
                    td += 1
                    if td == 1:
                        ternary_start = k + 1
                        break
            # 括号边界：从 0 到 i 的括号栈，条件不能早于当前括号组
            stack = [0]
            for k in range(i):
                if result[k] == '(':
                    stack.append(k + 1)
                elif result[k] == ')':
                    if len(stack) > 1:
                        stack.pop()
            paren_start = stack[-1] if stack else 0
            start_cond = max(ternary_start, paren_start)
            # false_val 的结束位置：从 end_colon+1 起，直到遇到同层级的 ) 或 ,
            initial_depth = result[: end_colon + 1].count('(') - result[: end_colon + 1].count(')')
            depth = initial_depth
            end_false = len(result)
            for k in range(end_colon + 1, len(result)):
                c = result[k]
                if c == '(':
                    depth += 1
                elif c == ')':
                    depth -= 1
                    if depth < initial_depth:
                        end_false = k
                        break
                elif c == ',' and depth == initial_depth:
                    end_false = k
                    break
            condition = result[start_cond:i].strip()
            true_val = result[i + 1:end_colon].strip()
            false_val = result[end_colon + 1:end_false].strip()
            # alpha 表达式中单等号 = 表示相等比较，转为 ==，避免被当作 Python 关键字参数
            condition = re.sub(r'(?<!=)=(?!=)', '==', condition)
            true_val = re.sub(r'(?<!=)=(?!=)', '==', true_val)
            false_val = re.sub(r'(?<!=)=(?!=)', '==', false_val)
            # 使用 _ternary 以支持 Series 的逐元素三元运算并保留索引（供 Sum 等 rolling 使用）
            python_ternary = f"_ternary({condition}, {true_val}, {false_val})"
            result = result[:start_cond] + python_ternary + result[end_false:]
        return result

    def parse_expression(self, expr: str) -> str:
        """解析表达式，标准化函数名、特征名，并将 C 风格三元 ? : 转为 Python if/else"""
        import re
        # 移除多余空格
        expr = expr.strip()
        
        # 移除可能的引号
        if expr.startswith('"') or expr.startswith("'"):
            expr = expr[1:]
        if expr.endswith('"') or expr.endswith("'"):
            expr = expr[:-1]
        
        # 标准化函数名（处理大小写）
        for func_name in sorted(self.func_map.keys(), key=len, reverse=True):
            pattern = r'\b' + re.escape(func_name) + r'\b'
            expr = re.sub(pattern, func_name, expr, flags=re.IGNORECASE)
        
        # 标准化特征名（处理大小写）
        for feature_key, feature_value in self.feature_map.items():
            pattern = r'\b' + re.escape(feature_key) + r'\b'
            expr = re.sub(pattern, feature_value, expr, flags=re.IGNORECASE)
        
        # alpha 表达式中 ^ 表示乘方，转为 Python 的 **（避免被当作按位异或）
        expr = re.sub(r'\^', '**', expr)
        
        # 将 C 风格三元 cond ? true_val : false_val 转为 Python (true_val if cond else false_val)
        expr = self._convert_ternary_to_python(expr)
        
        return expr
    
    def create_alpha_function_panel(self, expr: str, panel: dict) -> pd.DataFrame:
        """基于面板（三维）DataFrame 计算 alpha 因子，与 alphas.py 一致。
        
        panel: dict，键为 'open','close','high','low','volume','vwap'，
              值为 DataFrame，形状 (T, N)，index=日期，columns=股票代码。
        使用 alphas_func 的 Rank(axis=1)、Tsrank(沿时间 rolling) 等，无需分组。
        返回: DataFrame 形状 (T, N)，index=日期，columns=股票代码。
        """
        parsed_expr = self.parse_expression(expr)
        # 面板下直接使用 alphas_func 的 Rank/Tsrank，无需 Tsrank_grouped；_ternary / where 用于三元表达式 ? :
        namespace = {'_ternary': _ternary, 'where': _where_panel, **self.func_map, **panel}
        try:
            result = eval(parsed_expr, {"__builtins__": {}}, namespace)
            if isinstance(result, pd.DataFrame):
                return result
            if isinstance(result, pd.Series):
                # 若某步返回了 Series（如单列），转成 DataFrame 以保持 (T,N) 形式
                return result.to_frame() if result.name is None else pd.DataFrame(result)
            return None
        except Exception as e:
            print(f"执行表达式时出错: {expr}")
            print(f"错误类型: {type(e).__name__}, 错误信息: {str(e)}")
            import traceback
            traceback.print_exc()
            return None
    
    def create_alpha_function(self, expr: str, df: pd.DataFrame) -> pd.Series:
        """创建 alpha 因子函数并返回计算结果"""
        # 重要：对于时间序列函数（如 Tsrank, Delta, Delay 等），
        # 数据必须按股票代码和日期排序，确保每个股票的时间序列是连续的
        # 保存原始索引，以便最后将结果映射回去
        original_index = df.index.copy()
        
        if '代码' in df.columns and 'dt' in df.columns:
            # 创建排序后的副本，按股票代码和日期排序
            # 这样每个股票的时间序列是连续的，Tsrank 等函数才能正确计算
            df_sorted = df.sort_values(['代码', 'dt']).copy()
            sorted_index = df_sorted.index
        else:
            df_sorted = df
            sorted_index = df.index
        
        # 设置全局 DataFrame 以便 Rank 函数使用（使用排序后的数据）
        set_current_df(df_sorted)
        
        # 解析表达式
        parsed_expr = self.parse_expression(expr)
        
        # 准备数据字典（使用排序后的数据）
        data_dict = {
            'open': df_sorted['开盘价(元)'],
            'close': df_sorted['收盘价(元)'],
            'high': df_sorted['最高价(元)'],
            'low': df_sorted['最低价(元)'],
            'volume': df_sorted['成交量(万股)'],
            'vwap': df_sorted['均价(元)']
        }
        
        # 创建按股票分组的 Tsrank 函数（确保在每个股票的时间序列上计算）
        def Tsrank_grouped(sr, window):
            """按股票分组计算 Tsrank，确保不会跨股票计算"""
            if '代码' in df_sorted.columns and len(sr) == len(df_sorted):
                # 确保 sr 的索引与 df_sorted 一致
                if not sr.index.equals(df_sorted.index):
                    sr = sr.reindex(df_sorted.index)
                
                # 处理 inf 值：将 inf 替换为 NaN，避免 rankdata 出错
                sr = sr.replace([np.inf, -np.inf], np.nan)
                
                # 按股票分组计算
                def calc_tsrank(group):
                    """对单个股票的时间序列计算 Tsrank"""
                    # 处理 inf 值：将 inf 替换为 NaN，避免 rankdata 出错
                    group_clean = group.replace([np.inf, -np.inf], np.nan)
                    
                    result = group_clean.rolling(window, min_periods=1).apply(
                        lambda x: rankdata(x)[-1] if len(x) > 0 and not np.all(np.isnan(x)) else np.nan,
                        raw=False
                    )
                    return result
                
                result = sr.groupby(df_sorted['代码'], group_keys=False).apply(calc_tsrank)
                
                # 确保结果索引与输入一致
                if not result.index.equals(sr.index):
                    result = result.reindex(sr.index)
                return result
            else:
                # 如果没有股票代码或索引不匹配，使用原始函数
                try:
                    from .alphas_func import Tsrank as OriginalTsrank
                except ImportError:
                    from alphas_func import Tsrank as OriginalTsrank
                return OriginalTsrank(sr, window)
        
        # 添加所有函数到命名空间；_ternary 用于三元表达式 ? :
        namespace = {'_ternary': _ternary, **self.func_map, **data_dict}
        # namespace['Rank'] = Rank  # 使用包装后的 Rank 函数
        # namespace['Tsrank'] = Tsrank_grouped  # 使用按股票分组的 Tsrank 函数
        
        # 安全地执行表达式
        try:
            result = eval(parsed_expr, {"__builtins__": {}}, namespace)
            
            # 确保结果是 Series 类型
            if isinstance(result, pd.Series):
                # 结果现在有排序后的索引，需要映射回原始索引
                if '代码' in df.columns and 'dt' in df.columns and len(result) == len(df_sorted):
                    # 关键：result 的索引是 sorted_index（排序后的索引）
                    # 我们需要创建一个映射，将排序后的值映射回原始索引
                    # 方法：使用 sorted_index 作为索引，result.values 作为值
                    # 然后通过 reindex 映射回 original_index
                    result_with_sorted_index = pd.Series(result.values, index=sorted_index)
                    # 现在映射回原始索引顺序
                    result = result_with_sorted_index.reindex(original_index)
                else:
                    result = result.reindex(original_index)
                return result
            elif isinstance(result, (np.ndarray, list)):
                if len(result) == len(df):
                    return pd.Series(result, index=df.index)
                else:
                    print(f"警告: 结果长度 {len(result)} 与数据长度 {len(df)} 不匹配")
                    return None
            else:
                return pd.Series([result] * len(df), index=df.index)
        
        except Exception as e:
            print(f"执行表达式时出错: {expr}")
            print(f"错误类型: {type(e).__name__}")
            print(f"错误信息: {str(e)}")
            import traceback
            traceback.print_exc()
            return None


def load_and_prepare_data(csv_file: str):
    """读 CSV，数值列转 float，按 (dt,代码) 去重（保留完整性最高），按 dt、代码排序。"""
    print(f"加载数据文件: {csv_file}")
    # ① 读 CSV、数值列转 float、dropna
    df = pd.read_csv(csv_file, encoding='utf-8')
    print(f"数据加载完成: {len(df)} 条记录")
    
    # 清理和转换数据类型
    print("清理数据...")
    numeric_columns = ['开盘价(元)', '收盘价(元)', '最高价(元)', '最低价(元)', '成交量(万股)', '均价(元)']
    
    for col in numeric_columns:
        if col in df.columns:
            df[col] = df[col].replace(['--', '-', '', 'nan', 'NaN', None], np.nan)
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # 移除所有关键列为 NaN 的行
    df = df.dropna(subset=numeric_columns, how='all')
    df = df[df[numeric_columns].notna().any(axis=1)]
    
    # 处理日期列
    if 'dt' in df.columns:
        df['dt'] = pd.to_datetime(df['dt'])
    elif '时间' in df.columns:
        df['dt'] = pd.to_datetime(df['时间'])
    else:
        raise ValueError("找不到日期列（'dt' 或 '时间'）")
    
    # ② 若有 (dt,代码) 重复，按完整性排序后 keep first
    print("\n去重处理（根据日期和股票代码）...")
    before_dedup_count = len(df)
    
    if '代码' in df.columns and 'dt' in df.columns:
        # 检查重复情况（快速检查）
        is_duplicated = df.duplicated(subset=['dt', '代码'], keep=False)
        duplicate_count = is_duplicated.sum()
        
        if duplicate_count > 0:
            print(f"  发现 {duplicate_count} 条重复记录，正在去重...")
            
            # 优化的去重策略：使用向量化操作，避免 apply
            # 先计算每条记录的数据完整性分数
            numeric_cols = ['开盘价(元)', '收盘价(元)', '最高价(元)', '最低价(元)', '成交量(万股)', '均价(元)']
            available_cols = [col for col in numeric_cols if col in df.columns]
            
            if available_cols:
                # 计算每条记录的非NaN值数量（向量化操作，很快）
                completeness = df[available_cols].notna().sum(axis=1)
                df['_completeness'] = completeness
                
                # 按日期和代码分组，保留完整性最高的记录，如果相同则保留第一条
                # 使用 sort_values + drop_duplicates 比 groupby().apply() 快得多
                df = df.sort_values(['dt', '代码', '_completeness'], ascending=[True, True, False])
                df = df.drop_duplicates(subset=['dt', '代码'], keep='first')
                
                # 删除临时列
                df = df.drop(columns=['_completeness'])
            else:
                # 如果没有数值列，直接去重保留第一条
                df = df.drop_duplicates(subset=['dt', '代码'], keep='first')
            
            after_dedup_count = len(df)
            removed_count = before_dedup_count - after_dedup_count
            print(f"  去重完成: 移除 {removed_count} 条重复记录")
            print(f"  去重前: {before_dedup_count} 条记录")
            print(f"  去重后: {after_dedup_count} 条记录")
        else:
            print(f"  无重复记录（每个日期每个股票只有1条记录）")
    else:
        print(f"  警告: 缺少日期列或代码列，无法进行去重")
    
    # ③ 按 dt、代码排序
    df = df.sort_values(['dt', '代码'])
    
    print(f"清理后数据: {len(df)} 条记录")
    return df


def compute_future_return(df: pd.DataFrame, max_gap_days: int = 3) -> pd.Series:
    """计算次日收益率：当日收盘到次日收盘的涨跌幅。
    若某股票数据缺失导致下一行日期跨度过大（>max_gap_days），则置 NaN，避免将多日收益误算为次日收益。"""
    df = df.sort_values(['代码', 'dt'])
    grouped = df.groupby('代码')
    pct = grouped['收盘价(元)'].transform(lambda x: x.pct_change().shift(-1))
    if 'dt' not in df.columns:
        return pct
    next_dt = grouped['dt'].transform(lambda x: x.shift(-1))
    gap_days = (next_dt - df['dt']).dt.days
    invalid = gap_days > max_gap_days
    return pct.where(~invalid)


def compute_forward_returns_panel(close_panel: pd.DataFrame, horizons=(1, 5, 10, 20, 60),
                                  max_gap_factor: float = 2.5, max_gap_buffer: int = 5) -> dict:
    """基于收盘价面板计算未来 n 日收益率面板：close_{t+n} / close_t - 1。

    面板行是全市场交易日列：个股停牌日其收盘价为 NaN，对应收益率自然为 NaN 被剔除；
    另加日历日跨度粗保护（阈值 = n*max_gap_factor + max_gap_buffer），过滤数据断层。
    注意：n=1 的口径与 compute_future_return(max_gap_days=3) 略有差异（长假次日会被保留），
    本函数优先保证各视野间口径一致，供 IC 衰减横向对比。
    返回 {n: DataFrame(T×N)}，与 close_panel 同形状。
    """
    fwd = {}
    date_s = pd.Series(close_panel.index)
    for n in horizons:
        fut = close_panel.shift(-n)
        ret = fut / close_panel - 1
        gap_days = (date_s.shift(-n) - date_s).dt.days
        valid = gap_days <= (n * max_gap_factor + max_gap_buffer)
        # where 要求条件与 DataFrame 同形状，将 (T,) 布尔沿列扩展为 (T,N)
        valid_df = pd.DataFrame(
            np.broadcast_to(valid.values[:, None], ret.shape),
            index=ret.index, columns=ret.columns,
        )
        fwd[n] = ret.where(valid_df, np.nan)
    return fwd


def _daily_spearman_ic(aligned: pd.DataFrame, min_stocks: int = 2):
    """对 MultiIndex(dt,代码) 的两列 DataFrame 按日期算横截面 Spearman IC。

    先做日内秩变换再做 Pearson（等价于 Spearman，含并列平均处理），
    避免逐日调用 corr(method='spearman') 的重复排序开销。
    返回 [(dt, ic), ...]。
    """
    a_rank = aligned.iloc[:, 0].groupby(level=0).rank()
    b_rank = aligned.iloc[:, 1].groupby(level=0).rank()
    ranked = pd.DataFrame({'a': a_rank, 'b': b_rank})
    out = []
    for dt, g in ranked.groupby(level=0):
        if len(g) < min_stocks:
            continue
        x = g['a'].values
        y = g['b'].values
        if np.std(x) == 0 or np.std(y) == 0:
            continue
        out.append((dt, float(np.corrcoef(x, y)[0, 1])))
    return out


def compute_ic_decay_table(alpha_full: pd.DataFrame, close_panel: pd.DataFrame,
                           horizons=(1, 5, 10, 20, 60), min_days: int = 20):
    """计算多视野 IC 衰减：t 日因子值 vs t→t+n 日收益的日频 Spearman IC。

    返回 dict:
      rows: [(n, ic均值, ic标准差, icir, 年化icir, 天数), ...]
      daily: {n: {dt: ic}}（供外部做差分检验或画图）
      diff_test: {dt: ic(n_long)-ic(1)}（n_long=horizons 里最大的不超过 20 的视野）
    """
    fwd_panels = compute_forward_returns_panel(close_panel, horizons=horizons)
    rows = []
    daily = {}
    for n in horizons:
        fwd_n = fwd_panels[n].reindex(index=alpha_full.index, columns=alpha_full.columns)
        aligned_n = pd.DataFrame(
            {'alpha': alpha_full.stack(), 'fwd': fwd_n.stack()}
        ).dropna(how='any')
        daily_n = _daily_spearman_ic(aligned_n)
        daily[n] = dict(daily_n)
        if daily_n:
            ics_n = [v for _, v in daily_n]
            m = float(np.mean(ics_n))
            s = float(np.std(ics_n))
            ir = m / s if s > 0 else 0.0
            rows.append((n, m, s, ir, ir * np.sqrt(252), len(ics_n)))
    diff_test = None
    n_long = max([h for h in horizons if h <= 20], default=None)
    if n_long and n_long in daily and 1 in daily:
        common_dts = sorted(set(daily[1]) & set(daily[n_long]))
        if len(common_dts) >= min_days:
            diff_test = {d: daily[n_long][d] - daily[1][d] for d in common_dts}
    return {'rows': rows, 'daily': daily, 'diff_test': diff_test}


def format_ic_decay_table(decay: dict, n_one_label: str = '短视野锚点') -> str:
    """把 compute_ic_decay_table 的结果渲染为多行文本表（与 calculate_alpha_ranking 输出风格一致）。"""
    lines = []
    rows = decay.get('rows') or []
    if not rows:
        return ''
    lines.append("  多视野 IC 衰减（当日因子值 vs 未来 n 日收益, Spearman）:")
    lines.append(f"    {'n(日)':>6} {'IC均值':>10} {'IC标准差':>10} {'ICIR':>8} {'年化ICIR':>9} {'样本天数':>8}  判读")
    for n, m, s, ir, ir_ann, days in rows:
        if n == 1:
            hint = n_one_label
        elif m < 0:
            hint = "长视野反转 → 追涨型形态"
        elif abs(ir) < 0.3:
            hint = "衰减明显 → 信号偏短命"
        else:
            hint = "衰减缓慢 → 信号较持久"
        lines.append(f"    {n:>6} {m:>10.4f} {s:>10.4f} {ir:>8.2f} {ir_ann:>9.2f} {days:>8}  {hint}")
    diff = decay.get('diff_test')
    if diff:
        diffs = list(diff.values())
        mean_diff = float(np.mean(diffs))
        se = float(np.std(diffs)) / np.sqrt(len(diffs))
        verdict = '；显著为负 → 存在短多长空的出货形态' if (mean_diff < 0 and abs(mean_diff) > 2 * se) else ''
        lines.append(f"    [诊断] 日频 IC(20日) − IC(1日) 均值 = {mean_diff:+.4f}（t≈{mean_diff/se:+.1f}, n={len(diffs)} 天）{verdict}")
    return '\n'.join(lines)


def long_to_panel(df: pd.DataFrame):
    """将长表转为面板格式，与 alphas.py 构造方式一致。
    
    alphas.py 做法：长表一次 pivot(index='date', columns='asset')，
    得到一张大表，列为 MultiIndex(字段, 股票)，再通过 df_data['open'] 等按字段取 (T,N)。
    此处：长表一次 pivot_table(index='dt', columns='代码', values=[...])，
    得到同样结构，再按字段取出 (T,N) 放入 dict。
    
    返回 dict: {'open': DataFrame(T×N), 'close': ..., 'high', 'low', 'volume', 'vwap'}
    每个 DataFrame 形状 (T, N)，index=日期，columns=股票代码。
    """
    if '代码' not in df.columns or 'dt' not in df.columns:
        raise ValueError("长表需包含列: 代码, dt")
    # 与 alphas.py 一致：一次 pivot，列为 MultiIndex(字段, 股票)
    value_cols = ['开盘价(元)', '收盘价(元)', '最高价(元)', '最低价(元)', '成交量(万股)', '均价(元)']
    value_cols = [c for c in value_cols if c in df.columns]
    if not value_cols:
        raise ValueError("长表需包含至少一列: " + ", ".join(value_cols))
    # 一次 pivot_table，等价于 alphas 里 panel.pivot(index="date", columns="asset")
    panel_df = df.pivot_table(index='dt', columns='代码', values=value_cols, aggfunc='first')
    # panel_df 列 MultiIndex: 第一层=字段名(开盘价(元)等)，第二层=代码；按字段取出 (T,N)
    field_to_std = {
        '开盘价(元)': 'open',
        '收盘价(元)': 'close',
        '最高价(元)': 'high',
        '最低价(元)': 'low',
        '成交量(万股)': 'volume',
        '均价(元)': 'vwap',
    }
    panel = {}
    for col in value_cols:
        std_name = field_to_std.get(col, col)
        # 与 alphas191 里 self.open = df_data['open'] 一致：按“字段”取出一块 (T,N)
        panel[std_name] = panel_df[col].copy()
    # 添加派生字段：returns（收益率）和 amount（成交额）
    if 'close' in panel:
        # 收益率 = 今日收盘价 / 昨日收盘价 - 1
        panel['returns'] = panel['close'].pct_change()
    if 'volume' in panel and 'vwap' in panel:
        # 成交额 = 成交量 * 均价
        panel['amount'] = panel['volume'] * panel['vwap']
    elif 'volume' in panel and 'close' in panel:
        # 备选：用收盘价估算
        panel['amount'] = panel['volume'] * panel['close']
    
    return panel


def find_target_date(df: pd.DataFrame, month: int = 1, day: int = 16):
    """查找数据中指定月日的日期（返回最新的日期）"""
    # 提取月日
    df['month'] = df['dt'].dt.month
    df['day'] = df['dt'].dt.day
    
    # 筛选匹配的日期
    matching_dates = df[(df['month'] == month) & (df['day'] == day)]['dt'].unique()
    
    if len(matching_dates) == 0:
        return None
    
    # 返回最新的日期
    target_date = pd.to_datetime(max(matching_dates))
    return target_date


def calculate_alpha_ranking(alpha_expr: str, csv_file: str, target_date: pd.Timestamp = None, 
                           top_n: int = 100, month: int = 1, day: int = 16, use_panel: bool = True):
    """计算 alpha 表达式并返回排序结果
    
    Args:
        alpha_expr: alpha 因子表达式
        csv_file: CSV 数据文件路径
        target_date: 目标日期（如果为 None，则自动查找最新的指定月日）
        top_n: 返回前 N 只股票
        month: 月份（当 target_date 为 None 时使用）
        day: 日期（当 target_date 为 None 时使用）
        use_panel: 若 True，将长表转为面板（与 alphas.py 一致）再算因子，Tsrank 等按股票沿时间正确计算；若 False 使用长表+分组 Tsrank。
    """
    # 1. 加载数据，并计算次日收益率（用于 IC/ICIR）
    df = load_and_prepare_data(csv_file)
    df = df.sort_values(['代码', 'dt'])
    df['future_return'] = compute_future_return(df)
    
    # 2. 确定目标日期
    if target_date is None:
        target_date = find_target_date(df, month, day)
        if target_date is None:
            print(f"错误: 数据中没有找到 {month}月{day}日的数据")
            return None
    else:
        target_date = pd.to_datetime(target_date)
    
    print(f"\n目标日期: {target_date.strftime('%Y-%m-%d')}")
    
    # 3. 获取目标日期及之前的数据（用于计算 alpha 值）
    date_range = df[df['dt'] <= target_date].copy()
    
    target_date_data = date_range[date_range['dt'] == target_date]
    if len(target_date_data) == 0:
        print(f"错误: 目标日期 {target_date.strftime('%Y-%m-%d')} 没有数据")
        return None
    
    print(f"数据准备:")
    print(f"  历史数据范围: {date_range['dt'].min()} 到 {date_range['dt'].max()}")
    print(f"  总记录数: {len(date_range)}")
    print(f"  目标日期记录数: {len(target_date_data)}")
    print(f"  计算模式: {'面板（与 alphas.py 一致）' if use_panel else '长表'}")
    
    parser = AlphaExpressionParser()
    
    if use_panel:
        # 面板模式：长表经 pivot_table(index='dt', columns='代码', values=value_cols, aggfunc='first') 转为面板，
        # 再按 alphas.py 方式算因子（Tsrank 等沿时间、按股票正确），得到 (T,N) 的 alpha 矩阵
        panel = long_to_panel(date_range)
        # 诊断 LOG/DIV 是否导致 NaN
        diag = _diagnose_log_div(parser, alpha_expr, panel)
        print(f"  [LOG/DIV 诊断] LOG 输入≤0或NaN的格子数: {diag['log_bad_count']}, DIV 除数为0或NaN的格子数: {diag['div_bad_count']}")
        if diag['log_bad_count'] > 0 or diag['div_bad_count'] > 0:
            print(f"    → 上述问题可能导致 NaN，建议检查表达式或对 LOG 输入做 clip、对 DIV 做安全除")
        alpha_result = parser.create_alpha_function_panel(alpha_expr, panel)
        if alpha_result is None:
            print("错误: 无法计算 alpha 值")
            return None
        # alpha_result 形状 (T, N)，即由 pivot_table 得到的 alpha 因子值矩阵，取目标日期一行
        if target_date not in alpha_result.index:
            print(f"错误: 目标日期 {target_date.strftime('%Y-%m-%d')} 不在计算结果索引中")
            return None
        alpha_series = alpha_result.loc[target_date].rename('alpha_value')
        target_df = date_range[date_range['dt'] == target_date].copy()
        target_df = target_df.merge(
            alpha_series, left_on='代码', right_index=True, how='inner'
        )
        nan_count = target_df['alpha_value'].isna().sum()
        print(f"  计算结果: 目标日有效 alpha 数 {target_df['alpha_value'].notna().sum()}, NaN 数 {nan_count}")
        alpha_full = alpha_result
    else:
        # 长表模式：先算 alpha Series，再用 pivot_table(index='dt', columns='代码', values='alpha_value', aggfunc='first')
        # 得到 (T,N) 的 alpha 因子值矩阵，再取目标日期行
        alpha_values = parser.create_alpha_function(alpha_expr, date_range)
        if alpha_values is None:
            print("错误: 无法计算 alpha 值")
            return None
        # 构造 (dt, 代码, alpha_value) 长表，用 pivot_table 得到 alpha 因子值矩阵
        alpha_long = date_range[['dt', '代码']].copy()
        alpha_long['alpha_value'] = alpha_values.reindex(date_range.index).values
        alpha_matrix = alpha_long.pivot_table(
            index='dt', columns='代码', values='alpha_value', aggfunc='first'
        )
        print(f"  计算结果: alpha 矩阵形状 {alpha_matrix.shape}, NaN 数 {alpha_matrix.isna().sum().sum()}")
        target_df = date_range[date_range['dt'] == target_date].copy()
        if target_date not in alpha_matrix.index:
            print(f"错误: 目标日期 {target_date.strftime('%Y-%m-%d')} 不在 alpha 矩阵索引中")
            return None
        alpha_series = alpha_matrix.loc[target_date]
        target_df = target_df.merge(
            alpha_series.rename('alpha_value'), left_on='代码', right_index=True, how='left'
        )
        alpha_full = alpha_matrix
    
    # 计算因子 IC（日均横截面相关）与 ICIR
    # 时间对齐：alpha 为「当日 dt 的因子值」，future_return 为「当日收盘到次日收盘的收益率」；
    # 即对每个交易日 t，用 t 日因子值 与 t→t+1 收益率做横截面 Spearman 相关，再对「有次日数据」的交易日取平均。
    alpha_stack = alpha_full.stack()
    fr_series = df.set_index(['dt', '代码'])['future_return']
    aligned = pd.DataFrame({'alpha': alpha_stack, 'future_return': fr_series.reindex(alpha_stack.index)}).dropna(how='any')
    daily_ics = []
    dates_used = []
    for dt, g in aligned.groupby(level=0):
        if len(g) < 2:
            continue
        ic = g['alpha'].corr(g['future_return'], method='spearman')
        if not (np.isnan(ic) or np.isinf(ic)):
            daily_ics.append(ic)
            dates_used.append(dt)
    mean_ic = float(np.mean(daily_ics)) if daily_ics else np.nan
    std_ic = float(np.std(daily_ics)) if len(daily_ics) > 1 else 0.0
    icir = (mean_ic / std_ic) if std_ic > 0 else (0.0 if daily_ics else np.nan)
    print(f"  因子 IC (日均, Spearman): {mean_ic:.4f}, ICIR: {icir:.4f}")
    if dates_used:
        print(f"  IC 所用时间段: {min(dates_used).strftime('%Y-%m-%d')} 至 {max(dates_used).strftime('%Y-%m-%d')}（共 {len(dates_used)} 个交易日，每日: 当日因子值 vs 当日→次日收益率）")
        # 按 |IC| 排序，列出 IC 特别高的几天
        daily_pairs = [(dates_used[i], daily_ics[i]) for i in range(len(daily_ics))]
        daily_pairs.sort(key=lambda x: -abs(x[1]))
        top_k = min(10, len(daily_pairs))
        if top_k > 0:
            print(f"  |IC| 最高的 {top_k} 个交易日:")
            for dt, ic in daily_pairs[:top_k]:
                print(f"    {dt.strftime('%Y-%m-%d')}  IC = {ic:.4f}")

    # 多视野 IC 衰减：t 日因子值 vs t→t+n 日收益（n=1/5/10/20/60）
    # 用途：若短视野 IC 为正而长视野转负，说明因子在追「拉升后均值回归」的形态（坐庄出货风险），
    # 单看 1 日 IC 无法发现。各视野统一用面板口径（与上方 1 日 IC 的 max_gap_days=3 口径略有差异）。
    close_panel_full = df.pivot_table(index='dt', columns='代码', values='收盘价(元)', aggfunc='first')
    decay = compute_ic_decay_table(alpha_full, close_panel_full)
    table_text = format_ic_decay_table(decay)
    if table_text:
        print()
        print(table_text)
    
    # 移除 alpha 值为 NaN 的记录
    # target_df = target_df.dropna(subset=['alpha_value'])
    
    if len(target_df) == 0:
        print("错误: 目标日期没有有效的 alpha 值")
        return None
    
    print(f"有效 alpha 值: {len(target_df)} 条记录")
    
    # 7. 按 alpha 值排序（降序，值越大越好）
    target_df = target_df.sort_values('alpha_value', ascending=False)
    
    # 8. 取前 top_n 只股票（排序后 head 为最佳）
    top_stocks = target_df.head(top_n).copy()
    
    # 9. 准备输出结果（只选取存在的列）
    out_cols = ['代码', '简称', 'dt', '开盘价(元)', '最高价(元)', '最低价(元)', 
                '收盘价(元)', '均价(元)', '成交量(万股)', 'alpha_value']
    result = top_stocks[[c for c in out_cols if c in top_stocks.columns]].copy()
    
    # 添加排名
    result.insert(0, '排名', range(1, len(result) + 1))
    
    return result


def main():
    """主函数"""
    print("=" * 60)
    print("Alpha 因子排序筛选程序")
    print("=" * 60)
    
    # 配置参数
    # alpha_expr = "DIV(SUB(LOW, CLOSE), SUM(HIGH, 11))"
    alpha_expr = "DIV(LOW, CLOSE)"



    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # alpha_craft
    from stock_data import stock_data_path

    csv_file = stock_data_path(base_dir)
    month = 3
    day = 18
    top_n = 800
    
    # 检查文件是否存在
    if not os.path.exists(csv_file):
        print(f"错误: 找不到文件 {csv_file}")
        return
    
    # 计算并获取结果
    result = calculate_alpha_ranking(
        alpha_expr=alpha_expr,
        csv_file=csv_file,
        target_date=None,  # 自动查找最新的 3月19日
        top_n=top_n,
        month=month,
        day=day
    )
    
    # 若结果中有 NaN，可取消下行注释诊断指定股票（如万科A）
    # debug_trace_stock(csv_file, alpha_expr, '000002.SZ', None, month, day)
    
    if result is None or len(result) == 0:
        print("没有找到符合条件的股票")
        return
    
    # 输出结果
    print("\n" + "=" * 60)
    print(f"前 {len(result)} 只股票（按 alpha 值降序排列）")
    print("=" * 60)
    print(result.to_string(index=False))
    
    # 保存结果
    output_file = os.path.join(base_dir, 'data', f'alpha_ranking_{result.iloc[0]["dt"].strftime("%Y%m%d")}.csv')
    result.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"\n结果已保存到: {output_file}")
    
    # 输出统计信息
    print("\n" + "=" * 60)
    print("统计信息")
    print("=" * 60)
    print(f"目标日期: {result.iloc[0]['dt'].strftime('%Y-%m-%d')}")
    print(f"总股票数: {len(result)}")
    print(f"Alpha 值范围: {result['alpha_value'].min():.6f} ~ {result['alpha_value'].max():.6f}")
    print(f"Alpha 值均值: {result['alpha_value'].mean():.6f}")
    print(f"Alpha 值中位数: {result['alpha_value'].median():.6f}")


if __name__ == '__main__':
    main()
