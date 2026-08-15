#!/usr/bin/env python3
"""
从 factors.txt 读取 alpha 因子（格式：序号、alpha编号、表达式），批量计算 IC/ICIR，按 IC 从高到低排序输出。
"""

import pandas as pd
import numpy as np
import os
import sys
import warnings
warnings.filterwarnings('ignore')

# 兼容「直接运行脚本」与「作为包运行」
try:
    from .factor_calculate import AlphaExpressionParser, load_and_prepare_data, set_current_df, Rank, long_to_panel
    from .factor_generator import ICEvaluator
except ImportError:
    from factor_calculate import AlphaExpressionParser, load_and_prepare_data, set_current_df, Rank, long_to_panel
    from factor_generator import ICEvaluator
from scipy.stats import rankdata
from concurrent.futures import ProcessPoolExecutor
import tempfile
import pickle
import re


class ExtendedAlphaExpressionParser(AlphaExpressionParser):
    """扩展的 Alpha 表达式解析器，支持更多语法"""
    
    def parse_expression(self, expr: str) -> str:
        """解析表达式，标准化函数名和特征名，并处理特殊语法"""
        # 移除多余空格
        expr = expr.strip()
        
        # 移除可能的引号
        if expr.startswith('"') or expr.startswith("'"):
            expr = expr[1:]
        if expr.endswith('"') or expr.endswith("'"):
            expr = expr[:-1]
        
        # 1. 替换 self.xxx -> xxx
        expr = re.sub(r'self\.(\w+)', r'\1', expr)
        
        # 2. 替换 log -> Log (函数名标准化)
        expr = re.sub(r'\blog\b', 'Log', expr, flags=re.IGNORECASE)
        
        # 3. 替换 RET -> Returns(close) (假设 RET 是收盘价收益率)
        expr = re.sub(r'\bRET\b', 'Returns(close)', expr)
        
        # 4. 替换 ^ 为 ** (幂运算)
        expr = re.sub(r'\^', '**', expr)
        
        # 5. 替换 || 为 | (按位或，用于 pandas Series)
        # 注意：不能使用 or，因为 pandas Series 不支持逻辑 or，只能使用按位或 |
        expr = re.sub(r'\|\|', ' | ', expr)
        
        # 5.1 替换 && 为 & (按位与，用于 pandas Series)
        # 注意：不能使用 and，因为 pandas Series 不支持逻辑 and，只能使用按位与 &
        expr = re.sub(r'&&', ' & ', expr)
        
        # 6. 替换三元运算符 ? : 为 where() 函数调用
        # 使用栈来匹配括号和三元运算符
        expr = self._replace_ternary_operators(expr)
        
        # 7. 替换 = 为 == (在比较表达式中)
        # 注意：这应该在三元运算符替换之后进行
        # 需要排除 <=, >=, ==, != 这些比较运算符
        expr = self._replace_single_equals(expr)
        
        # 8. 调用父类的标准化方法
        # 标准化函数名（处理大小写）
        for func_name in sorted(self.func_map.keys(), key=len, reverse=True):
            pattern = r'\b' + re.escape(func_name) + r'\b'
            expr = re.sub(pattern, func_name, expr, flags=re.IGNORECASE)
        
        # 标准化特征名（处理大小写）
        for feature_key, feature_value in self.feature_map.items():
            pattern = r'\b' + re.escape(feature_key) + r'\b'
            expr = re.sub(pattern, feature_value, expr, flags=re.IGNORECASE)
        
        return expr
    
    def _replace_ternary_operators(self, expr: str) -> str:
        """替换三元运算符 ? : 为 where() 函数调用
        
        使用从内到外的方法处理嵌套的三元运算符
        """
        max_iterations = 100
        iteration = 0
        
        while '?' in expr and iteration < max_iterations:
            original_expr = expr
            iteration += 1
            
            # 找到最内层的三元运算符（最右边的 ?，且不在其他三元运算符的 true_value 中）
            # 策略：从右到左找 ?，找到第一个能匹配到对应 : 的
            q_positions = [i for i, char in enumerate(expr) if char == '?']
            
            if not q_positions:
                break
            
            # 从右到左尝试每个 ?
            found_match = False
            for q_pos in reversed(q_positions):
                # 尝试找到这个 ? 对应的 :
                colon_pos, false_end = self._match_ternary_operator(expr, q_pos)
                
                if colon_pos != -1:
                    # 找到了匹配的三元运算符
                    # 提取各部分
                    condition_start = self._find_condition_start(expr, q_pos)
                    condition = expr[condition_start:q_pos].strip()
                    true_value = expr[q_pos+1:colon_pos].strip()
                    false_value = expr[colon_pos+1:false_end].strip()
                    
                    # 清理条件
                    condition = self._clean_outer_parens(condition)
                    
                    # 在条件中替换 = 为 ==（在替换三元运算符之前，条件中的 = 还没有被替换）
                    # 注意：需要排除 <=, >=, ==, != 这些比较运算符
                    condition = self._replace_single_equals(condition)
                    
                    # 确保 true_value 和 false_value 被括号包围（如果它们包含运算符或三元运算符）
                    # 这样可以避免运算符优先级问题
                    true_value = self._ensure_parenthesized(true_value)
                    false_value = self._ensure_parenthesized(false_value)
                    
                    # 如果 true_value 和 false_value 中不包含三元运算符，也需要替换其中的 = 为 ==
                    # 如果包含三元运算符，会在后续迭代中处理
                    if '?' not in true_value:
                        true_value = self._replace_single_equals(true_value)
                    if '?' not in false_value:
                        false_value = self._replace_single_equals(false_value)
                    
                    # 转换为 where() 形式（使用包装函数确保返回 pandas Series），避免 pandas Series 的布尔值歧义问题
                    replacement = f'where({condition}, {true_value}, {false_value})'
                    
                    # 替换
                    expr = expr[:condition_start] + replacement + expr[false_end:]
                    found_match = True
                    break
            
            if not found_match:
                # 如果找不到匹配的，输出调试信息并退出
                print(f"警告: 无法找到匹配的三元运算符，剩余表达式: {expr[:200]}...")
                print(f"剩余的 ? 位置: {[i for i, char in enumerate(expr) if char == '?']}")
                break
            
            # 如果表达式没有变化，退出循环
            if expr == original_expr:
                print(f"警告: 表达式没有变化，可能无法继续替换三元运算符")
                break
        
        # 检查是否还有未替换的三元运算符
        if '?' in expr:
            print(f"警告: 替换后仍包含三元运算符，剩余 ? 数量: {expr.count('?')}")
        
        return expr
    
    def _match_ternary_operator(self, expr: str, q_pos: int) -> tuple:
        """匹配三元运算符，找到对应的 : 和 false_value 的结束位置
        
        返回: (colon_pos, false_end_pos) 或 (-1, -1) 如果匹配失败
        """
        # 从 ? 位置向后查找对应的 :
        depth = 0
        colon_pos = -1
        
        for i in range(q_pos + 1, len(expr)):
            char = expr[i]
            
            if char == '(':
                depth += 1
            elif char == ')':
                depth -= 1
            elif char == '?' and depth == 0:
                # 遇到另一个 ?，说明这是嵌套的三元运算符
                # 当前 ? 对应的 : 应该在更后面
                # 继续查找
                pass
            elif char == ':' and depth == 0:
                # 找到对应的 :，但需要验证这是正确的匹配
                # 检查从 q_pos 到 i 之间是否有未匹配的 ?
                q_count = expr[q_pos+1:i].count('?')
                colon_count = expr[q_pos+1:i].count(':')
                
                # 如果 ? 和 : 的数量匹配（除了当前这个 :），说明这是正确的匹配
                if q_count == colon_count:
                    colon_pos = i
                    break
        
        if colon_pos == -1:
            return -1, -1
        
        # 从 : 位置向后查找 false_value 的结束位置
        false_end = self._find_expression_end(expr, colon_pos + 1)
        
        return colon_pos, false_end
    
    def _find_condition_start(self, expr: str, q_pos: int) -> int:
        """找到条件的开始位置（从 ? 向前查找）
        
        策略：从 ? 向前查找，找到条件的自然开始位置
        - 跟踪括号深度
        - 当括号深度为 0 时，检查是否是分隔符
        - 如果遇到函数调用，函数调用是条件的一部分，不应该跳过
        """
        pos = q_pos - 1
        
        # 跳过空格
        while pos >= 0 and expr[pos] in ' \t\n':
            pos -= 1
        
        if pos < 0:
            return 0
        
        # 从 ? 向前查找，跟踪括号深度
        depth = 0
        
        while pos >= 0:
            char = expr[pos]
            
            if char == ')':
                depth += 1
            elif char == '(':
                depth -= 1
                if depth < 0:
                    # 找到了一个未匹配的 (，这可能是条件的开始
                    # 检查前面是否是函数调用
                    if pos > 0:
                        func_end = pos - 1
                        while func_end >= 0 and (expr[func_end].isalnum() or expr[func_end] == '_'):
                            func_end -= 1
                        if func_end < pos - 1:
                            # 前面有函数名，这是函数调用的 (
                            # 函数调用是条件的一部分，继续向前查找
                            depth = 0
                            pos = func_end
                            continue
                    # 否则，条件从 ( 之后开始（如果 ( 是外层的）
                    return pos + 1
            elif depth == 0:
                # 在括号深度为 0 时，检查是否是分隔符
                if char in ',;':
                    return pos + 1
            
            pos -= 1
        
        return 0
    
    def _find_expression_end(self, expr: str, start_pos: int) -> int:
        """找到表达式的结束位置（考虑括号、函数调用、嵌套三元运算符）
        
        策略：从 start_pos 开始，跟踪括号深度，找到表达式的自然结束位置
        表达式可能在以下位置结束：
        1. 遇到逗号或分号（函数参数分隔符）
        2. 遇到右括号且括号深度回到初始值（函数调用结束）
        3. 表达式结束
        """
        pos = start_pos
        depth = 0
        initial_depth = 0
        
        # 计算初始括号深度
        for i in range(start_pos):
            if expr[i] == '(':
                initial_depth += 1
            elif expr[i] == ')':
                initial_depth -= 1
        
        while pos < len(expr):
            char = expr[pos]
            
            if char == '(':
                depth += 1
            elif char == ')':
                if depth == 0:
                    # 括号深度回到初始值，这是表达式的结束
                    return pos + 1
                depth -= 1
            elif depth == 0:
                # 在括号深度为 0 时，检查是否是分隔符
                if char in ',;':
                    return pos
            
            pos += 1
        
        return len(expr)
    
    def _clean_outer_parens(self, expr: str) -> str:
        """移除表达式外层多余的括号"""
        expr = expr.strip()
        
        # 处理完整括号包围的情况
        while expr.startswith('(') and expr.endswith(')'):
            # 检查括号是否匹配
            depth = 0
            can_remove = True
            
            for i, char in enumerate(expr):
                if char == '(':
                    depth += 1
                elif char == ')':
                    depth -= 1
                    if depth == 0 and i < len(expr) - 1:
                        # 括号在中间就闭合了，不能移除
                        can_remove = False
                        break
            
            if can_remove and depth == 0:
                expr = expr[1:-1].strip()
            else:
                break
        
        # 处理以 ( 开头但括号不匹配的情况（可能是外层的括号）
        if expr.startswith('(') and not expr.endswith(')'):
            # 检查括号是否匹配
            depth = 0
            for char in expr:
                if char == '(':
                    depth += 1
                elif char == ')':
                    depth -= 1
            
            # 如果左括号多于右括号，且第一个字符是 (，可能是外层的括号
            if depth > 0:
                # 尝试移除开头的 (
                # 但需要小心：这可能不是外层的括号
                # 简化：如果移除后表达式仍然有效，则移除
                test_expr = expr[1:].strip()
                if test_expr and not test_expr.startswith(')'):
                    # 检查移除后括号是否更平衡
                    test_depth = 0
                    for char in test_expr:
                        if char == '(':
                            test_depth += 1
                        elif char == ')':
                            test_depth -= 1
                    if abs(test_depth) < abs(depth):
                        expr = test_expr
        
        return expr
    
    def _replace_single_equals(self, expr: str) -> str:
        """替换单独的 = 为 ==，但排除 <=, >=, ==, != 这些比较运算符"""
        # 使用占位符方法：先保护复合运算符，替换单独的 =，再恢复
        # 这样可以避免正则表达式的复杂性
        placeholders = {
            '__LE__': '<=',
            '__GE__': '>=',
            '__EQ__': '==',
            '__NE__': '!=',
        }
        
        # 先替换复合运算符为占位符
        protected_expr = expr
        for placeholder, operator in placeholders.items():
            protected_expr = protected_expr.replace(operator, placeholder)
        
        # 替换单独的 = 为 ==
        protected_expr = protected_expr.replace('=', '==')
        
        # 恢复复合运算符
        result = protected_expr
        for placeholder, operator in placeholders.items():
            result = result.replace(placeholder, operator)
        
        return result
    
    def _ensure_parenthesized(self, expr: str) -> str:
        """确保表达式被括号包围（如果它包含运算符或三元运算符）"""
        expr = expr.strip()
        
        # 如果已经是括号包围的，检查括号是否匹配
        if expr.startswith('(') and expr.endswith(')'):
            depth = 0
            is_balanced = True
            for char in expr:
                if char == '(':
                    depth += 1
                elif char == ')':
                    depth -= 1
                    if depth == 0 and char != expr[-1]:
                        # 括号在中间就闭合了
                        is_balanced = False
                        break
            if is_balanced and depth == 0:
                return expr
        
        # 检查是否包含运算符或三元运算符
        # 如果包含，需要加括号
        has_operators = any(op in expr for op in ['+', '-', '*', '/', '^', '**'])
        has_ternary = ' if ' in expr and ' else ' in expr
        
        if has_operators or has_ternary:
            return f'({expr})'
        
        return expr
    
    def create_alpha_function(self, expr: str, df: pd.DataFrame) -> pd.Series:
        """创建 alpha 因子函数并返回计算结果（使用父类的实现，但添加 where 函数支持）"""
        # 解析表达式（使用扩展的解析方法处理特殊语法）
        parsed_expr = self.parse_expression(expr)
        
        # 调试：检查是否还有未替换的三元运算符
        if '?' in parsed_expr:
            print(f"警告: 解析后的表达式仍包含三元运算符")
            print(f"原始表达式: {expr[:150]}...")
            print(f"解析后表达式: {parsed_expr[:200]}...")
            print(f"包含 ? 的数量: {parsed_expr.count('?')}")
        
        # 调用父类的 create_alpha_function，但需要添加 where 函数到命名空间
        # 由于父类方法内部会重新解析表达式，我们需要重写它以使用已解析的表达式
        # 或者，我们可以直接调用父类方法，但需要扩展命名空间
        
        # 保存原始索引
        original_index = df.index.copy()
        
        # 对数据进行排序（与父类方法一致）
        if '代码' in df.columns and 'dt' in df.columns:
            df_sorted = df.sort_values(['代码', 'dt']).copy()
            sorted_index = df_sorted.index
        else:
            df_sorted = df
            sorted_index = df.index
        
        # 设置全局 DataFrame 以便 Rank 函数使用
        set_current_df(df_sorted)
        
        # 准备数据字典（使用排序后的数据）
        data_dict = {
            'open': df_sorted['开盘价(元)'],
            'close': df_sorted['收盘价(元)'],
            'high': df_sorted['最高价(元)'],
            'low': df_sorted['最低价(元)'],
            'volume': df_sorted['成交量(万股)'],
            'vwap': df_sorted['均价(元)']
        }
        
        # 创建 where 包装函数，确保返回 pandas Series
        def where(condition, true_value, false_value):
            """包装 np.where，确保返回 pandas Series"""
            # 确保参数是 Series 或可以转换为 Series，并统一索引
            if not isinstance(condition, pd.Series):
                if isinstance(condition, np.ndarray):
                    condition = pd.Series(condition, index=df_sorted.index)
                else:
                    condition = pd.Series([condition] * len(df_sorted), index=df_sorted.index)
            else:
                condition = condition.reindex(df_sorted.index)
            
            if not isinstance(true_value, pd.Series):
                if isinstance(true_value, np.ndarray):
                    true_value = pd.Series(true_value, index=df_sorted.index)
                else:
                    true_value = pd.Series([true_value] * len(df_sorted), index=df_sorted.index)
            else:
                true_value = true_value.reindex(df_sorted.index)
            
            if not isinstance(false_value, pd.Series):
                if isinstance(false_value, np.ndarray):
                    false_value = pd.Series(false_value, index=df_sorted.index)
                else:
                    false_value = pd.Series([false_value] * len(df_sorted), index=df_sorted.index)
            else:
                false_value = false_value.reindex(df_sorted.index)
            
            # 使用 np.where 但返回 Series
            result = np.where(condition, true_value, false_value)
            return pd.Series(result, index=df_sorted.index)
        

        # 添加所有函数到命名空间
        namespace = {**self.func_map, **data_dict}
        namespace['Rank'] = Rank
        # namespace['Tsrank'] = Tsrank_grouped
        namespace['np'] = np
        namespace['where'] = where
        
        # 安全地执行表达式
        try:
            result = eval(parsed_expr, {"__builtins__": {}}, namespace)
            
            # 确保结果是 Series 类型
            if isinstance(result, pd.Series):
                # 结果现在有排序后的索引，需要映射回原始索引
                if '代码' in df.columns and 'dt' in df.columns and len(result) == len(df_sorted):
                    result_with_sorted_index = pd.Series(result.values, index=sorted_index)
                    result = result_with_sorted_index.reindex(original_index)
                else:
                    result = result.reindex(original_index)
                return result
            elif isinstance(result, (np.ndarray, list)):
                if len(result) == len(df_sorted):
                    result_series = pd.Series(result, index=sorted_index)
                    return result_series.reindex(original_index)
                else:
                    print(f"警告: 结果长度 {len(result)} 与数据长度 {len(df_sorted)} 不匹配")
                    return None
            else:
                return pd.Series([result] * len(df_sorted), index=sorted_index).reindex(original_index)
        
        except Exception as e:
            print(f"执行表达式时出错:")
            print(f"原始表达式: {expr[:150]}...")
            print(f"解析后表达式: {parsed_expr[:200]}...")
            print(f"解析后表达式是否包含 ?: {'?' in parsed_expr}")
            print(f"解析后表达式是否包含 where(: {'where(' in parsed_expr}")
            print(f"错误类型: {type(e).__name__}")
            print(f"错误信息: {str(e)}")
            import traceback
            traceback.print_exc()
            return None


def preprocess_alpha_expression(expr: str) -> str:
    """预处理 alpha 表达式（保留用于兼容性）"""
    return expr


def extract_alphas_from_prompt(prompt_file: str, start_line: int = None, end_line: int = None):
    """从 prompt.txt 中按新格式提取 alpha 因子：识别 (n) 某某类 为类别，数字、表达式 为因子。
    返回 list of dict: [{"category": "动量/趋势追踪类", "expression": "close-Delay(close,5)", "item_no": 1}, ...]
    若提供 start_line/end_line 则仅在指定行范围内解析（兼容旧用法）。
    """
    with open(prompt_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    # 确定解析范围：从「# 示例阿尔法：」后到「## 限制」前；若指定了 start_line/end_line 则用行号
    if start_line is not None and end_line is not None:
        start_idx = max(0, start_line - 1)
        end_idx = min(end_line, len(lines))
        section_lines = [lines[i].strip() for i in range(start_idx, end_idx)]
    else:
        in_section = False
        section_lines = []
        for line in lines:
            line_stripped = line.strip()
            if '# 示例阿尔法：' in line_stripped or line_stripped == '# 示例阿尔法：':
                in_section = True
                continue
            if in_section:
                if line_stripped.startswith('## ') or line_stripped == '## 限制':
                    break
                section_lines.append(line_stripped)
    
    alphas = []
    current_category = ""
    
    # 类别行: (1) 动量/趋势追踪类 或 (2) 反转/均值回复类
    category_pattern = re.compile(r'^\s*\(\d+\)\s*(.+?类)\s*$')
    # 表达式行: 1、expr 或 2、expr（支持全角、半角序号）
    expr_pattern = re.compile(r'^\s*\d+[、]\s*(.+)$')
    
    for line in section_lines:
        if not line or line.startswith('#') or line.startswith('//'):
            continue
        m_cat = category_pattern.match(line)
        if m_cat:
            current_category = m_cat.group(1).strip()
            continue
        m_expr = expr_pattern.match(line)
        if m_expr and current_category:
            expr = m_expr.group(1).strip()
            if expr:
                alphas.append({
                    'category': current_category,
                    'expression': expr,
                    'item_no': len([a for a in alphas if a['category'] == current_category]) + 1,
                })
    
    return alphas


def _panel_result_to_series(panel_result: pd.DataFrame, df_long: pd.DataFrame) -> pd.Series:
    """将面板格式的 alpha 结果 (DataFrame index=dt, columns=代码) 转为与长表 df 对齐的 Series，供 ICEvaluator 使用。"""
    if panel_result is None or panel_result.size == 0:
        return None
    # stack 得到 MultiIndex (dt, 代码) -> value
    s = panel_result.stack()
    s.index.names = ['dt', '代码']
    # 按长表 df 的 (dt, 代码) 顺序对齐，索引改为 df.index
    df_multi = df_long.set_index(['dt', '代码']).index
    return s.reindex(df_multi).set_axis(df_long.index)


def _process_alpha_chunk(args):
    """多进程 worker：处理一批 alpha 因子，计算 IC/ICIR。args = (chunk, df_path, panel_path)。"""
    chunk, df_path, panel_path = args
    df = pd.read_pickle(df_path)
    with open(panel_path, 'rb') as f:
        panel = pickle.load(f)
    parser = ExtendedAlphaExpressionParser()
    evaluator = ICEvaluator(df)
    results = []
    for idx_in_chunk, item in enumerate(chunk):
        if isinstance(item, dict):
            category = item.get('category', '')
            alpha_expr = item.get('expression', '')
            item_no = item.get('item_no', idx_in_chunk + 1)
            alpha_index = item.get('alpha_index', idx_in_chunk + 1)
            alpha_name = item.get('alpha_name', '')
        else:
            category = ''
            alpha_expr = item
            item_no = idx_in_chunk + 1
            alpha_index = idx_in_chunk + 1
            alpha_name = ''
        rec = {
            'alpha_index': alpha_index,
            'alpha_name': alpha_name,
            'category': category,
            'item_no': item_no,
            'alpha_expression': alpha_expr,
            'ic_value': np.nan,
            'icir': np.nan,
            'status': '成功',
        }
        factor_label = alpha_name or f"#{alpha_index}"
        try:
            alpha_values_df = parser.create_alpha_function_panel(alpha_expr, panel)
            alpha_values = _panel_result_to_series(alpha_values_df, df) if alpha_values_df is not None else None
        except Exception as e:
            rec['status'] = f'执行失败: {str(e)[:50]}'
            results.append(rec)
            print(f"  因子号: {factor_label}  IC: N/A  ICIR: N/A  状态: {rec['status']}")
            continue
        if alpha_values is None or len(alpha_values) == 0:
            rec['status'] = '结果为空'
            results.append(rec)
            print(f"  因子号: {factor_label}  IC: N/A  ICIR: N/A  状态: {rec['status']}")
            continue
        if alpha_values.isna().all():
            rec['status'] = '所有值为NaN'
            results.append(rec)
            print(f"  因子号: {factor_label}  IC: N/A  ICIR: N/A  状态: {rec['status']}")
            continue
        try:
            ic_value, icir = evaluator.calculate_ic(alpha_values)
            rec['ic_value'] = ic_value
            rec['icir'] = icir
        except Exception as e:
            rec['status'] = f'IC计算失败: {str(e)[:50]}'
        results.append(rec)
        if rec['status'] == '成功':
            print(f"  因子号: {factor_label}  IC: {rec['ic_value']:.6f}  ICIR: {rec['icir']:.6f}")
        else:
            print(f"  因子号: {factor_label}  IC: N/A  ICIR: N/A  状态: {rec['status']}")
    return results


def extract_alphas_from_factors(factors_file: str):
    """从 factors.txt 读取 alpha 因子。格式：序号、alpha编号、表达式（全角顿号 、 分隔）。
    返回 list of dict: [{"alpha_index": 1, "alpha_name": "alpha001", "expression": "..."}, ...]
    """
    alphas = []
    with open(factors_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # 最多分 2 次，得到 序号、alpha编号、表达式（表达式内可能不含、）
            parts = line.split('、', 2)
            if len(parts) < 3:
                continue
            try:
                alpha_index = int(parts[0].strip())
            except ValueError:
                continue
            alpha_name = parts[1].strip()
            expression = parts[2].strip()
            if expression:
                alphas.append({
                    'alpha_index': alpha_index,
                    'alpha_name': alpha_name,
                    'expression': expression,
                })
    return alphas


def calculate_alphas_ic(alphas: list, csv_file: str):
    """计算多个 alpha 因子的 IC 与 ICIR。加载数据后转为 pivot 面板格式，再调用 factor_calculate 的 create_alpha_function_panel 计算因子。"""
    print("=" * 60)
    print("计算 Alpha 因子 IC 值（面板 pivot 模式）")
    print("=" * 60)
    
    # 1. 加载原始数据（长表）
    print("\n[1/4] 加载数据...")
    df = load_and_prepare_data(csv_file)
    print(f"数据加载完成: {len(df)} 条记录")
    
    # 2. 将长表转为 pivot_table 面板格式（与 factor_calculate.long_to_panel 一致）
    print("\n[2/4] 构建面板数据（pivot_table）...")
    panel = long_to_panel(df)
    print(f"面板构建完成: {list(panel.keys())}，形状示例 close {panel['close'].shape}")
    
    # 3. 将 df 与 panel 写入临时文件，供多进程读取（避免主进程多次 pickle 大对象）
    print("\n[3/4] 准备多进程数据...")
    _df_path = os.path.join(tempfile.gettempdir(), f'factor_batch_df_{os.getpid()}.pkl')
    _panel_path = os.path.join(tempfile.gettempdir(), f'factor_batch_panel_{os.getpid()}.pkl')
    df.to_pickle(_df_path)
    with open(_panel_path, 'wb') as f:
        pickle.dump(panel, f)
    try:
        n_workers = min(20, os.cpu_count() or 20)
        # 4. 单因子或单进程时串行，否则多进程
        print("\n[4/4] 计算 IC 值（create_alpha_function_panel）...")
        results = []
        if len(alphas) <= 1 or n_workers <= 1:
            # 串行：直接在本进程算
            parser = ExtendedAlphaExpressionParser()
            evaluator = ICEvaluator(df)
            for idx, item in enumerate(alphas):
                if isinstance(item, dict):
                    category = item.get('category', '')
                    alpha_expr = item.get('expression', '')
                    item_no = item.get('item_no', idx + 1)
                    alpha_index = item.get('alpha_index', idx + 1)
                    alpha_name = item.get('alpha_name', '')
                else:
                    category = ''
                    alpha_expr = item
                    item_no = idx + 1
                    alpha_index = idx + 1
                    alpha_name = ''
                try:
                    print(f"\n处理 第 {idx + 1}/{len(alphas)} 个 [{alpha_name or ('#' + str(alpha_index))}] {category}:")
                    print(f"  表达式: {alpha_expr[:80]}...")
                    try:
                        alpha_values_df = parser.create_alpha_function_panel(alpha_expr, panel)
                        alpha_values = _panel_result_to_series(alpha_values_df, df) if alpha_values_df is not None else None
                    except Exception as e:
                        print(f"  执行失败: {str(e)[:100]}")
                        results.append({'alpha_index': alpha_index, 'alpha_name': alpha_name, 'category': category, 'item_no': item_no, 'alpha_expression': alpha_expr, 'ic_value': np.nan, 'icir': np.nan, 'status': f'执行失败: {str(e)[:50]}'})
                        continue
                    if alpha_values is None or len(alpha_values) == 0:
                        print(f"  跳过（无法执行或结果为空）")
                        results.append({'alpha_index': alpha_index, 'alpha_name': alpha_name, 'category': category, 'item_no': item_no, 'alpha_expression': alpha_expr, 'ic_value': np.nan, 'icir': np.nan, 'status': '结果为空'})
                        continue
                    if alpha_values.isna().all():
                        print(f"  跳过（所有值都是 NaN）")
                        results.append({'alpha_index': alpha_index, 'alpha_name': alpha_name, 'category': category, 'item_no': item_no, 'alpha_expression': alpha_expr, 'ic_value': np.nan, 'icir': np.nan, 'status': '所有值为NaN'})
                        continue
                    ic_value, icir = evaluator.calculate_ic(alpha_values)
                    results.append({'alpha_index': alpha_index, 'alpha_name': alpha_name, 'category': category, 'item_no': item_no, 'alpha_expression': alpha_expr, 'ic_value': ic_value, 'icir': icir, 'status': '成功'})
                    print(f"  IC 值: {ic_value:.6f}, ICIR: {icir:.6f}")
                except Exception as e:
                    print(f"  处理失败: {e}")
                    results.append({'alpha_index': alpha_index, 'alpha_name': alpha_name, 'category': category if isinstance(item, dict) else '', 'item_no': item_no, 'alpha_expression': alpha_expr, 'ic_value': np.nan, 'icir': np.nan, 'status': f'处理失败: {str(e)[:50]}'})
        else:
            chunk_size = max(1, (len(alphas) + n_workers - 1) // n_workers)
            chunks = [alphas[i:i + chunk_size] for i in range(0, len(alphas), chunk_size)]
            task_args = [(chunk, _df_path, _panel_path) for chunk in chunks]
            print(f"  并行计算 IC（{len(alphas)} 个因子，{n_workers} 进程）...")
            with ProcessPoolExecutor(max_workers=n_workers) as executor:
                chunk_results = list(executor.map(_process_alpha_chunk, task_args))
            for chunk_records in chunk_results:
                results.extend(chunk_records)
    finally:
        if os.path.exists(_df_path):
            try:
                os.remove(_df_path)
            except Exception:
                pass
        if os.path.exists(_panel_path):
            try:
                os.remove(_panel_path)
            except Exception:
                pass
    return results


def main():
    """主函数：从 factors.txt 读取 alpha 因子，批量计算 IC/ICIR，按 IC 从高到低排序输出。"""
    print("=" * 60)
    print("Alpha 因子批量 IC/ICIR 计算程序")
    print("=" * 60)
    
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # alpha_craft
    from stock_data import stock_data_path

    factors_file = os.path.join(base_dir, 'factors.txt')
    csv_file = stock_data_path(base_dir)
    
    if not os.path.exists(factors_file):
        print(f"错误: 找不到文件 {factors_file}")
        return
    
    if not os.path.exists(csv_file):
        print(f"错误: 找不到文件 {csv_file}")
        return
    
    # 从 factors.txt 读取（格式：序号、alpha编号、表达式）
    print(f"\n从 {factors_file} 读取 alpha 因子...")
    alphas = extract_alphas_from_factors(factors_file)
    print(f"读取到 {len(alphas)} 个 alpha 因子")
    
    if len(alphas) == 0:
        print("没有找到 alpha 因子表达式")
        return
    
    # 计算 IC 与 ICIR
    results = calculate_alphas_ic(alphas, csv_file)
    
    results_df = pd.DataFrame(results)
    
    # 按 IC 值从高到低排序（NaN 排在最后）
    results_df['ic_value_sorted'] = results_df['ic_value'].fillna(-np.inf)
    results_df = results_df.sort_values('ic_value_sorted', ascending=False)
    results_df = results_df.drop('ic_value_sorted', axis=1)
    
    valid_ics = results_df['ic_value'].notna()
    results_df.loc[valid_ics, 'rank'] = range(1, int(valid_ics.sum()) + 1)
    results_df.loc[~valid_ics, 'rank'] = np.nan
    
    # 输出结果：按 IC 从高到低，同时输出 IC 与 ICIR，并标明原始 alpha 编号
    print("\n" + "=" * 60)
    print("IC 值排序结果（从高到低，含 ICIR）")
    print("=" * 60)
    
    for idx, row in results_df.iterrows():
        rank_str = f"第 {int(row['rank'])} 名" if pd.notna(row['rank']) else "计算失败"
        alpha_label = row.get('alpha_name', '') or f"#{int(row['alpha_index'])}"
        ic_str = f"{row['ic_value']:.6f}" if pd.notna(row['ic_value']) else "N/A"
        icir_str = f"{row['icir']:.6f}" if pd.notna(row.get('icir')) else "N/A"
        print(f"\n{rank_str}  {alpha_label}  IC: {ic_str}  ICIR: {icir_str}")
        print(f"  状态: {row['status']}")
        print(f"  表达式: {row['alpha_expression'][:100]}{'...' if len(str(row['alpha_expression'])) > 100 else ''}")
    
    output_file = os.path.join(base_dir, 'data', 'factors_ic_results.csv')
    results_df.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"\n结果已保存到: {output_file}")
    
    valid_results = results_df[results_df['ic_value'].notna()]
    if len(valid_results) > 0:
        print("\n" + "=" * 60)
        print("统计信息")
        print("=" * 60)
        print(f"总 alpha 因子数: {len(results_df)}")
        print(f"成功计算 IC 的因子数: {len(valid_results)}")
        print(f"计算失败的因子数: {len(results_df) - len(valid_results)}")
        print(f"\nIC/ICIR 统计（仅成功计算的因子）:")
        print(f"  平均 IC 值: {valid_results['ic_value'].mean():.6f}")
        print(f"  最大 IC 值: {valid_results['ic_value'].max():.6f}")
        print(f"  最小 IC 值: {valid_results['ic_value'].min():.6f}")
        print(f"  平均 ICIR: {valid_results['icir'].mean():.6f}")
        print(f"  IC > 0 的因子数: {(valid_results['ic_value'] > 0).sum()}")
        print(f"  IC > 0.01 的因子数: {(valid_results['ic_value'] > 0.01).sum()}")
        print(f"  IC > 0.05 的因子数: {(valid_results['ic_value'] > 0.05).sum()}")


if __name__ == '__main__':
    main()
