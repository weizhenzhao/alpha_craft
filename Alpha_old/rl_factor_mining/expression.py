#!/usr/bin/env python3
"""
因子表达式表示与求值
支持前缀表示法（波兰表示法）的表达式树
"""

import numpy as np
import pandas as pd
from typing import List, Union, Optional, Callable, Dict
from dataclasses import dataclass
from enum import Enum
import random


class NodeType(Enum):
    """表达式节点类型"""
    # 原始数据字段
    OPEN = 'open'
    HIGH = 'high'
    LOW = 'low'
    CLOSE = 'close'
    VOLUME = 'volume'
    VWAP = 'vwap'
    AMOUNT = 'amount'
    
    # 常数
    CONSTANT = 'const'
    
    # 占位符（用于增量式构建，表示待填充的空位）
    PLACEHOLDER = 'placeholder'
    
    # 一元运算符
    RANK = 'rank'
    ABS = 'abs'
    SIGN = 'sign'
    LOG = 'log'
    DELTA = 'delta'  # 需要参数
    DELAY = 'delay'  # 需要参数
    SUM = 'sum'      # 需要窗口参数
    MEAN = 'mean'    # 需要窗口参数
    STD = 'std'      # 需要窗口参数
    TSMAX = 'tsmax'  # 需要窗口参数
    TSMIN = 'tsmin'  # 需要窗口参数'
    TSRANK = 'tsrank' # 需要窗口参数
    
    # 二元运算符
    ADD = 'add'
    SUB = 'sub'
    MUL = 'mul'
    DIV = 'div'
    MAX = 'max'
    MIN = 'min'
    CORR = 'corr'    # 需要窗口参数
    COV = 'cov'      # 需要窗口参数


# 运算符元数据
OPERATOR_INFO = {
    # (arity, requires_window, min_window, max_window)
    NodeType.RANK: (1, False, None, None),
    NodeType.ABS: (1, False, None, None),
    NodeType.SIGN: (1, False, None, None),
    NodeType.LOG: (1, False, None, None),
    NodeType.DELTA: (1, True, 1, 10),
    NodeType.DELAY: (1, True, 1, 10),
    NodeType.SUM: (1, True, 2, 20),
    NodeType.MEAN: (1, True, 2, 20),
    NodeType.STD: (1, True, 2, 20),
    NodeType.TSMAX: (1, True, 2, 20),
    NodeType.TSMIN: (1, True, 2, 20),
    NodeType.TSRANK: (1, True, 2, 10),
    NodeType.ADD: (2, False, None, None),
    NodeType.SUB: (2, False, None, None),
    NodeType.MUL: (2, False, None, None),
    NodeType.DIV: (2, False, None, None),
    NodeType.MAX: (2, False, None, None),
    NodeType.MIN: (2, False, None, None),
    NodeType.CORR: (2, True, 5, 20),
    NodeType.COV: (2, True, 5, 20),
}

# 原始数据字段（叶子节点）— 与 AlphaCFG 一致：6 个价量特征；RETURNS 非节点类型，AMOUNT 仅保留枚举供显式报错
RAW_FIELDS = [
    NodeType.OPEN, NodeType.HIGH, NodeType.LOW, NodeType.CLOSE,
    NodeType.VOLUME, NodeType.VWAP,
]

# 所有运算符
ALL_OPERATORS = list(OPERATOR_INFO.keys())

# 字段动作使用的二元运算符：ADD/SUB/MUL/DIV/MAX/MIN/CORR/COV 随机选一
# 注：CORR/COV 需要窗口参数，在 agent 中创建节点时单独处理
FIELD_BINARY_OPERATORS = [
    NodeType.ADD, NodeType.SUB, NodeType.MUL, NodeType.DIV,
    NodeType.MAX, NodeType.MIN, NodeType.CORR, NodeType.COV
]

# 所有可选择的动作（6 个字段 + 18 个运算符 = 24 个）
ALL_ACTIONS = RAW_FIELDS + ALL_OPERATORS


# 与 AlphaCFG 线性状态串一致：最左非终结符 Q / J / num（前缀 token 从左扫描）
LINEAR_NONTERMINAL_TOKENS = frozenset({'Q', 'J', 'num'})


@dataclass
class ExprNode:
    """表达式树节点"""
    node_type: NodeType
    window: Optional[int] = None  # 对于需要窗口的运算符
    const_value: Optional[float] = None  # 对于常数节点
    children: List['ExprNode'] = None
    # 仅 PLACEHOLDER：在前缀序列化中的记号，用于「线性串最左」与官方 alpha_env 对齐
    ph_kind: Optional[str] = None  # 'Q' | 'J' | 'num'，None 视为 'Q'
    
    def __post_init__(self):
        if self.children is None:
            self.children = []
    
    def to_prefix(self) -> List[str]:
        """转换为前缀表达式列表"""
        result = []
        if self.node_type == NodeType.CONSTANT:
            result.append(f"const({self.const_value})")
        elif self.node_type == NodeType.PLACEHOLDER:
            k = self.ph_kind or 'Q'
            if k not in LINEAR_NONTERMINAL_TOKENS:
                k = 'Q'
            result.append(k)
        elif self.node_type in OPERATOR_INFO:
            arity, needs_window, _, _ = OPERATOR_INFO[self.node_type]
            if needs_window:
                result.append(f"{self.node_type.value}({self.window})")
            else:
                result.append(self.node_type.value)
            for child in self.children:
                result.extend(child.to_prefix())
        else:
            result.append(self.node_type.value)
        return result
    
    def to_formula(self) -> str:
        """转换为可读的公式字符串"""
        if self.node_type == NodeType.CONSTANT:
            return f"{self.const_value:.4f}"
        
        if self.node_type in RAW_FIELDS:
            return self.node_type.value.upper()
        
        if self.node_type == NodeType.PLACEHOLDER:
            k = self.ph_kind or 'Q'
            if k not in LINEAR_NONTERMINAL_TOKENS:
                k = 'Q'
            return k.upper() if k != 'num' else 'num'
        
        if self.node_type in OPERATOR_INFO:
            arity, needs_window, _, _ = OPERATOR_INFO[self.node_type]
            op_name = self.node_type.value.upper()
            
            if arity == 1:
                child_str = self.children[0].to_formula()
                if needs_window:
                    return f"{op_name}({child_str}, {self.window})"
                return f"{op_name}({child_str})"
            elif arity == 2:
                left = self.children[0].to_formula()
                right = self.children[1].to_formula()
                if needs_window:
                    return f"{op_name}({left}, {right}, {self.window})"
                return f"{op_name}({left}, {right})"
        
        return self.node_type.value
    
    def depth(self) -> int:
        """计算表达式深度"""
        if not self.children:
            return 1
        return 1 + max(child.depth() for child in self.children)
    
    def node_count(self) -> int:
        """计算节点数量"""
        if not self.children:
            return 1
        return 1 + sum(child.node_count() for child in self.children)


class FactorExpression:
    """因子表达式"""
    
    def __init__(self, root: Optional[ExprNode] = None):
        self.root = root
        self.fitness = None  # 存储 IC 或 ICIR
    
    def from_prefix(self, tokens: List[str]) -> 'FactorExpression':
        """从前缀表达式列表构建"""
        self.root = self._parse_prefix(tokens, 0)[0]
        return self
    
    def _parse_prefix(self, tokens: List[str], idx: int) -> (ExprNode, int):
        """递归解析前缀表达式"""
        if idx >= len(tokens):
            raise ValueError("Unexpected end of expression")
        
        token = tokens[idx]
        
        if token.lower() == 'returns':
            raise ValueError(
                "不支持 returns/RETURNS 作为表达式节点；请使用 open/high/low/close/volume/vwap，"
                "或用 DELTA、DELAY 等在树上的变换构造收益类特征。"
            )
        
        # 处理常数
        if token.startswith('const('):
            value = float(token[6:-1])
            return ExprNode(NodeType.CONSTANT, const_value=value), idx + 1
        
        # 处理带窗口参数的运算符
        if '(' in token and not token.startswith('const('):
            op_name = token[:token.index('(')]
            window = int(token[token.index('(')+1:token.index(')')])
            node_type = NodeType(op_name)
            node = ExprNode(node_type, window=window)
            
            arity, _, _, _ = OPERATOR_INFO[node_type]
            next_idx = idx + 1
            for _ in range(arity):
                child, next_idx = self._parse_prefix(tokens, next_idx)
                node.children.append(child)
            return node, next_idx
        
        # 处理普通运算符
        if token in [op.value for op in ALL_OPERATORS]:
            node_type = NodeType(token)
            node = ExprNode(node_type)
            
            arity, _, _, _ = OPERATOR_INFO.get(node_type, (0, False, None, None))
            next_idx = idx + 1
            for _ in range(arity):
                child, next_idx = self._parse_prefix(tokens, next_idx)
                node.children.append(child)
            return node, next_idx
        
        # 处理原始字段
        if token in [field.value for field in RAW_FIELDS]:
            return ExprNode(NodeType(token)), idx + 1
        
        # 占位符：AlphaCFG 线性串 Q/J/num；兼容旧 _placeholder_
        if token in LINEAR_NONTERMINAL_TOKENS:
            return ExprNode(NodeType.PLACEHOLDER, ph_kind=token), idx + 1
        if token == "_placeholder_":
            return ExprNode(NodeType.PLACEHOLDER, ph_kind='Q'), idx + 1
        
        raise ValueError(f"Unknown token: {token}")
    
    def to_prefix(self) -> List[str]:
        """转换为前缀表达式"""
        if self.root is None:
            return []
        return self.root.to_prefix()
    
    def to_formula(self) -> str:
        """转换为公式字符串"""
        if self.root is None:
            return ""
        return self.root.to_formula()
    
    def depth(self) -> int:
        """表达式深度"""
        if self.root is None:
            return 0
        return self.root.depth()
    
    def __str__(self):
        return self.to_formula()
    
    # ===== 增量式构建方法 =====
    
    def leftmost_placeholder_slot_index(self) -> int:
        """
        与 AlphaCFG alpha_env 一致：在前缀线性 token 序列中，从左到右第一个 Q/J/num
        对应的空位下标（与 find_empty_slots() 列表顺序一致，即先序）。
        """
        tokens = self.to_prefix()
        for i, t in enumerate(tokens):
            if t in LINEAR_NONTERMINAL_TOKENS:
                return sum(1 for x in tokens[:i] if x in LINEAR_NONTERMINAL_TOKENS)
        return 0

    def linear_state_str(self) -> str:
        """调试用：与官方类似的空格分隔线性状态串。"""
        return ' '.join(self.to_prefix())

    def find_empty_slots(self) -> List[tuple]:
        """
        找到所有待填充的空位（placeholder）
        返回: [(path, 子节点在父节点中的索引), ...]
        顺序 = 前缀线性串中 Q/J/num 从左到右的出现顺序（先序）。
        """
        slots = []
        if self.root is None:
            return slots
        
        def _find_slots_recursive(node: ExprNode, path: List[int]):
            # 检查当前节点是否是占位符
            if node.node_type == NodeType.PLACEHOLDER:
                # 找到空位，记录父节点路径和子节点索引（与 fill_slot 一致）
                if not path:
                    # 整棵树仅为根占位符：用 ([], 0) 标记，fill_slot 会替换 self.root
                    slots.append(([], 0))
                else:
                    parent_path = path[:-1]
                    child_idx = path[-1]
                    slots.append((parent_path, child_idx))
                return
            
            # 检查子节点
            if node.node_type in OPERATOR_INFO:
                arity, _, _, _ = OPERATOR_INFO[node.node_type]
                for i, child in enumerate(node.children):
                    _find_slots_recursive(child, path + [i])
        
        _find_slots_recursive(self.root, [])
        return slots
    
    def has_empty_slots(self) -> bool:
        """检查是否还有空位需要填充"""
        return len(self.find_empty_slots()) > 0
    
    def is_complete(self) -> bool:
        """检查表达式是否完整（没有空位）"""
        return not self.has_empty_slots()
    
    def contains_operator(self) -> bool:
        """树中是否至少有一个运算符节点（排除「单变量价量叶子」等无算子表达式）。"""
        if self.root is None:
            return False

        def walk(node: Optional[ExprNode]) -> bool:
            if node is None:
                return False
            if node.node_type in OPERATOR_INFO:
                return True
            for ch in node.children:
                if walk(ch):
                    return True
            return False

        return walk(self.root)
    
    def fill_slot(self, slot_idx: int, node_type: NodeType, 
                  window: Optional[int] = None) -> bool:
        """
        在指定空位填充节点
        Args:
            slot_idx: 空位索引（来自 find_empty_slots 的顺序）
            node_type: 要填充的节点类型（字段或运算符）
            window: 窗口参数（如果需要）
        Returns:
            是否成功填充
        """
        slots = self.find_empty_slots()
        if slot_idx >= len(slots):
            return False
        
        parent_path, child_idx = slots[slot_idx]
        
        # 创建新节点
        new_node = ExprNode(node_type, window=window)
        
        # 如果是运算符，需要添加占位符子节点
        if node_type in OPERATOR_INFO:
            arity, needs_window, min_w, max_w = OPERATOR_INFO[node_type]
            for ci in range(arity):
                # 二元：左 Q 右 J，与 AlphaCFG 中 J 表示部分右支/常数侧习惯一致；一元仅 Q
                ph_kind = 'Q' if arity == 1 or ci == 0 else 'J'
                placeholder = ExprNode(NodeType.PLACEHOLDER, ph_kind=ph_kind)
                new_node.children.append(placeholder)
        
        # 找到父节点并替换子节点
        # parent_path 是空列表表示根节点的直接子节点
        parent = self._get_node_at_path(parent_path) if parent_path is not None else self.root
        if parent and child_idx < len(parent.children):
            parent.children[child_idx] = new_node
            return True
        elif not parent_path and self.root.node_type == NodeType.PLACEHOLDER:
            # 根节点本身就是空位
            self.root = new_node
            return True
        
        return False
    
    def _get_node_at_path(self, path: List[int]) -> Optional[ExprNode]:
        """根据路径获取节点"""
        node = self.root
        for idx in path:
            if node is None or idx >= len(node.children):
                return None
            node = node.children[idx]
        return node
    
    def get_slot_count(self) -> int:
        """获取当前空位数量"""
        return len(self.find_empty_slots())
    
    @staticmethod
    def create_with_root_operator(op_type: NodeType, window: Optional[int] = None) -> 'FactorExpression':
        """
        创建一个以运算符为根的表达式，子节点为占位符
        用于 Step 1 初始化
        """
        if op_type not in OPERATOR_INFO:
            raise ValueError(f"Root must be an operator, got {op_type}")
        
        arity, _, _, _ = OPERATOR_INFO[op_type]
        root = ExprNode(op_type, window=window)
        
        # 添加占位符子节点（线性串：一元 Q；二元 Q J）
        for ci in range(arity):
            ph_kind = 'Q' if arity == 1 or ci == 0 else 'J'
            placeholder = ExprNode(NodeType.PLACEHOLDER, ph_kind=ph_kind)
            root.children.append(placeholder)
        
        return FactorExpression(root)


class ExpressionEvaluator:
    """表达式求值器 - 使用 alphas191 中的函数"""
    
    def __init__(self, panel_data: pd.DataFrame):
        """
        panel_data: MultiIndex DataFrame，columns = (field, asset)
        需要价量六字段：open, high, low, close, volume, vwap（不要求 amount）。
        """
        self.panel = panel_data
        self.cache = {}
        
        # 价量 6 字段（与 RAW_FIELDS 一致）；不含 amount，求值器也不再加载 amount
        g0 = panel_data.columns.get_level_values(0)
        self.data = {
            'open': panel_data['open'] if 'open' in g0 else panel_data.xs('open', axis=1, level=0),
            'high': panel_data['high'] if 'high' in g0 else panel_data.xs('high', axis=1, level=0),
            'low': panel_data['low'] if 'low' in g0 else panel_data.xs('low', axis=1, level=0),
            'close': panel_data['close'] if 'close' in g0 else panel_data.xs('close', axis=1, level=0),
            'volume': panel_data['volume'] if 'volume' in g0 else panel_data.xs('volume', axis=1, level=0),
            'vwap': panel_data['vwap'] if 'vwap' in g0 else panel_data.xs('vwap', axis=1, level=0),
        }
        
    def _rank(self, df):
        """列方向排序并转百分比"""
        return df.rank(axis=1, method='min', pct=True)
    
    def _delta(self, df, period):
        """差分"""
        return df.diff(period)
    
    def _delay(self, df, period):
        """滞后"""
        return df.shift(period)
    
    def _corr(self, x, y, window):
        """滚动相关系数"""
        r = x.rolling(window).corr(y).fillna(0)
        return r
    
    def _sum(self, df, window):
        """滚动求和"""
        return df.rolling(window, min_periods=1).sum()
    
    def _mean(self, df, window):
        """滚动均值"""
        return df.rolling(window, min_periods=1).mean()
    
    def _std(self, df, window):
        """滚动标准差"""
        return df.rolling(window, min_periods=1).std()
    
    def _tsmax(self, df, window):
        """滚动最大值"""
        return df.rolling(window, min_periods=1).max()
    
    def _tsmin(self, df, window):
        """滚动最小值"""
        return df.rolling(window, min_periods=1).min()
    
    def _tsrank(self, df, window):
        """滚动排序末尾值顺位"""
        from scipy.stats import rankdata
        return df.rolling(window, min_periods=1).apply(lambda x: rankdata(x)[-1] if len(x) > 0 else np.nan)
    
    def evaluate(self, node: ExprNode) -> pd.DataFrame:
        """递归求值表达式树"""
        cache_key = str(node.to_prefix())
        if cache_key in self.cache:
            return self.cache[cache_key]
        
        result = None
        
        # 原始数据字段
        if node.node_type in RAW_FIELDS:
            result = self.data[node.node_type.value].copy()
        
        # 常数
        elif node.node_type == NodeType.CONSTANT:
            shape = self.data['close'].shape
            result = pd.DataFrame(node.const_value, index=self.data['close'].index, columns=self.data['close'].columns)
        
        # 一元运算符
        elif node.node_type == NodeType.RANK:
            child_val = self.evaluate(node.children[0])
            result = self._rank(child_val)
        
        elif node.node_type == NodeType.ABS:
            child_val = self.evaluate(node.children[0])
            result = child_val.abs()
        
        elif node.node_type == NodeType.SIGN:
            child_val = self.evaluate(node.children[0])
            result = np.sign(child_val)
        
        elif node.node_type == NodeType.LOG:
            # AlphaCFG 风格 Log → 对 |x| 取对数（定义域），等价于 Log(Abs(x))
            child_val = self.evaluate(node.children[0])
            abs_val = np.abs(child_val).replace(0, np.nan)
            result = np.log(abs_val)
        
        elif node.node_type == NodeType.DELTA:
            child_val = self.evaluate(node.children[0])
            result = self._delta(child_val, node.window)
        
        elif node.node_type == NodeType.DELAY:
            child_val = self.evaluate(node.children[0])
            result = self._delay(child_val, node.window)
        
        elif node.node_type == NodeType.SUM:
            child_val = self.evaluate(node.children[0])
            result = self._sum(child_val, node.window)
        
        elif node.node_type == NodeType.MEAN:
            child_val = self.evaluate(node.children[0])
            result = self._mean(child_val, node.window)
        
        elif node.node_type == NodeType.STD:
            child_val = self.evaluate(node.children[0])
            result = self._std(child_val, node.window)
        
        elif node.node_type == NodeType.TSMAX:
            child_val = self.evaluate(node.children[0])
            result = self._tsmax(child_val, node.window)
        
        elif node.node_type == NodeType.TSMIN:
            child_val = self.evaluate(node.children[0])
            result = self._tsmin(child_val, node.window)
        
        elif node.node_type == NodeType.TSRANK:
            child_val = self.evaluate(node.children[0])
            result = self._tsrank(child_val, node.window)
        
        # 二元运算符
        elif node.node_type == NodeType.ADD:
            left = self.evaluate(node.children[0])
            right = self.evaluate(node.children[1])
            result = left + right
        
        elif node.node_type == NodeType.SUB:
            left = self.evaluate(node.children[0])
            right = self.evaluate(node.children[1])
            result = left - right
        
        elif node.node_type == NodeType.MUL:
            left = self.evaluate(node.children[0])
            right = self.evaluate(node.children[1])
            result = left * right
        
        elif node.node_type == NodeType.DIV:
            left = self.evaluate(node.children[0])
            right = self.evaluate(node.children[1])
            result = left / right.replace(0, np.nan)
        
        elif node.node_type == NodeType.MAX:
            left = self.evaluate(node.children[0])
            right = self.evaluate(node.children[1])
            result = np.maximum(left, right)
        
        elif node.node_type == NodeType.MIN:
            left = self.evaluate(node.children[0])
            right = self.evaluate(node.children[1])
            result = np.minimum(left, right)
        
        elif node.node_type == NodeType.CORR:
            left = self.evaluate(node.children[0])
            right = self.evaluate(node.children[1])
            result = self._corr(left, right, node.window)
        
        elif node.node_type == NodeType.COV:
            left = self.evaluate(node.children[0])
            right = self.evaluate(node.children[1])
            result = left.rolling(node.window, min_periods=1).cov(right)
        
        elif node.node_type == NodeType.AMOUNT:
            raise ValueError(
                "AMOUNT 已移除：面板与 RAW_FIELDS 均不含 amount，请改写表达式或换用 open/high/low/close/volume/vwap"
            )
        
        else:
            raise ValueError(f"Unknown node type: {node.node_type}")
        
        self.cache[cache_key] = result
        return result
    
    def evaluate_expression(self, expr: FactorExpression) -> pd.DataFrame:
        """求值整个因子表达式"""
        if expr.root is None:
            raise ValueError("Empty expression")
        return self.evaluate(expr.root)


def copy_node(node: ExprNode) -> ExprNode:
    """深拷贝节点（模块级函数，供外部使用）"""
    new_node = ExprNode(
        node.node_type,
        window=node.window,
        const_value=node.const_value,
        ph_kind=node.ph_kind,
    )
    for child in node.children:
        new_node.children.append(copy_node(child))
    return new_node


def get_fixed_initial_expressions() -> List['FactorExpression']:
    """
    固定初始表达式池，符合语法规则（规则2、3、5）
    返回有代表性的 2-3 层表达式
    """
    try:
        from .expression_grammar import get_grammar_compliant_initial_expressions
        prefixes = get_grammar_compliant_initial_expressions()
    except Exception:
        prefixes = [
            ['add', 'open', 'close'],
            ['rank', 'close'],
            ['std(20)', 'volume'],
            ['tsrank(10)', 'vwap'],
            ['corr(20)', 'high', 'low'],
            ['div', 'volume', 'close'],
            ['delta(10)', 'close'],
            ['min', 'high', 'low'],
        ]
    result = []
    for p in prefixes:
        try:
            result.append(FactorExpression().from_prefix(p))
        except Exception:
            continue
    return result if result else [FactorExpression().from_prefix(['add', 'open', 'close'])]


def random_expression(max_depth: int = 5, current_depth: int = 0,
                     use_grammar: bool = True) -> FactorExpression:
    """随机生成表达式，可选语法约束（规则2、5）"""
    if current_depth >= max_depth:
        field = random.choice(RAW_FIELDS)
        return FactorExpression(ExprNode(field))
    
    if current_depth == 0:
        is_operator = True
    elif current_depth >= max_depth - 2:
        is_operator = False
    else:
        is_operator = random.random() < 0.7
    
    if not is_operator:
        node_type = random.choice(RAW_FIELDS)
        return FactorExpression(ExprNode(node_type))
    
    if use_grammar and current_depth == 0:
        # 根节点优先选符合经济意义的算子（规则2、5）
        root_ops = [
            NodeType.DELAY, NodeType.DELTA, NodeType.RANK,
            NodeType.SUM, NodeType.MEAN, NodeType.STD,
            NodeType.CORR, NodeType.ADD, NodeType.SUB, NodeType.DIV
        ]
        op = random.choice(root_ops)
    else:
        op = random.choice(ALL_OPERATORS)
    
    arity, needs_window, min_w, max_w = OPERATOR_INFO[op]
    window = random.randint(min_w, max_w) if needs_window else None
    
    node = ExprNode(op, window=window)
    for _ in range(arity):
        child_expr = random_expression(max_depth, current_depth + 1, use_grammar)
        node.children.append(child_expr.root)
    
    return FactorExpression(node)


def mutate_expression(expr: FactorExpression, max_depth: int = 5) -> FactorExpression:
    """变异表达式 - 确保有一定变化"""
    if expr.root is None:
        return random_expression(max_depth)
    
    def mutate_node(node: ExprNode, depth: int, force_mutate: bool = False) -> ExprNode:
        """变异节点 - force_mutate 强制变异"""
        # 基础变异概率 50%，随深度递减
        mutate_prob = 0.5 / (depth * 0.5 + 1)
        
        if force_mutate or random.random() < mutate_prob:
            if node.node_type in RAW_FIELDS:
                # 叶子节点：换成另一个字段
                new_type = random.choice([f for f in RAW_FIELDS if f != node.node_type])
                return ExprNode(new_type)
            elif node.node_type == NodeType.CONSTANT:
                # 常数节点：改变值
                return ExprNode(NodeType.CONSTANT, const_value=random.uniform(-10, 10))
            else:
                # 运算符节点：30%概率换运算符，70%递归变异子节点
                if random.random() < 0.3:
                    new_op = random.choice([op for op in ALL_OPERATORS if op != node.node_type])
                    arity, needs_window, min_w, max_w = OPERATOR_INFO[new_op]
                    new_window = random.randint(min_w, max_w) if needs_window else None
                    new_node = ExprNode(new_op, window=new_window)
                    # 生成新的子节点
                    for _ in range(arity):
                        child = random_expression(max_depth, depth + 1)
                        new_node.children.append(child.root)
                    return new_node
        
        # 如果没有变异，递归处理子节点
        new_node = ExprNode(node.node_type, window=node.window, const_value=node.const_value)
        if node.children:
            for child in node.children:
                new_node.children.append(mutate_node(child, depth + 1))
        return new_node
    
    # 先深拷贝，然后变异（确保不修改原表达式）
    copied_root = copy_node(expr.root)
    # 强制至少有一处变异
    new_root = mutate_node(copied_root, 0, force_mutate=False)
    
    # 如果完全没有变异，随机选择一个叶子节点强制变异
    def has_variation(node1: ExprNode, node2: ExprNode) -> bool:
        if node1.node_type != node2.node_type:
            return True
        if node1.window != node2.window:
            return True
        if node1.const_value != node2.const_value:
            return True
        if len(node1.children) != len(node2.children):
            return True
        for c1, c2 in zip(node1.children, node2.children):
            if has_variation(c1, c2):
                return True
        return False
    
    if not has_variation(expr.root, new_root):
        # 强制在根节点或第一层变异
        new_root = mutate_node(copied_root, 0, force_mutate=True)
    
    return FactorExpression(new_root)


def crossover(expr1: FactorExpression, expr2: FactorExpression) -> FactorExpression:
    """交叉两个表达式"""
    if expr1.root is None or expr2.root is None:
        return random_expression()
    
    import copy
    
    def copy_node(node: ExprNode) -> ExprNode:
        """深拷贝节点，防止循环引用"""
        new_node = ExprNode(
            node.node_type,
            window=node.window,
            const_value=node.const_value
        )
        for child in node.children:
            new_node.children.append(copy_node(child))
        return new_node
    
    def get_random_subtree(node: ExprNode) -> ExprNode:
        """随机获取子树"""
        if not node.children or random.random() < 0.3:
            return node
        return get_random_subtree(random.choice(node.children))
    
    def replace_subtree(node: ExprNode, target_depth: int, new_subtree: ExprNode, current_depth: int = 0) -> ExprNode:
        """在指定深度替换子树 - 使用深拷贝防止循环引用"""
        # 深拷贝当前节点，避免修改原表达式
        current_copy = copy_node(node)
        
        if current_depth == target_depth:
            # 深拷贝新子树，防止与原树共享节点
            return copy_node(new_subtree)
        
        if current_copy.children and current_depth < target_depth:
            idx = random.randint(0, len(current_copy.children) - 1)
            current_copy.children[idx] = replace_subtree(
                current_copy.children[idx], target_depth, new_subtree, current_depth + 1
            )
        
        return current_copy
    
    # 从 expr2 获取随机子树（深拷贝，防止后续修改影响原表达式）
    subtree_source = get_random_subtree(expr2.root)
    subtree = copy_node(subtree_source)
    
    # 在 expr1 的随机深度替换
    max_depth = expr1.depth()
    if max_depth > 1:
        target_depth = random.randint(0, max_depth - 1)
        # 深拷贝 expr1.root 防止修改原表达式
        new_root = replace_subtree(expr1.root, target_depth, subtree)
        return FactorExpression(new_root)
    
    # 如果 expr1 太浅，返回其深拷贝
    return FactorExpression(copy_node(expr1.root))
