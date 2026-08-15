#!/usr/bin/env python3
"""
因子表达式语法规则 - 基于运算符类型系统与量纲约束
实现规则 1-5，指导表达式树的合理生成
"""

from typing import List, Set, Optional, Tuple
from enum import Enum
import random

# 延迟导入避免循环
NodeType = None
RAW_FIELDS = None
OPERATOR_INFO = None
ExprNode = None
FactorExpression = None


def _ensure_imports():
    global NodeType, RAW_FIELDS, OPERATOR_INFO, ExprNode, FactorExpression
    if NodeType is None:
        from .expression import (
            NodeType, RAW_FIELDS, OPERATOR_INFO,
            ExprNode, FactorExpression, OPERATOR_INFO as OI
        )


# ========== 一、运算符类型系统 ==========

class OpCategory(Enum):
    """运算符类别"""
    TIME_AGG = "时序聚合"   # SUM, MEAN, STD, DELTA, DELAY, TSMAX, TSMIN, TSRANK
    CROSS_SECTION = "截面"  # RANK
    ELEMENTWISE = "逐元素"  # ABS, SIGN, LOG
    BINARY_ARITH = "二元算术"  # ADD, SUB, MUL, DIV, MAX, MIN
    STAT_CORR = "统计相关"   # CORR, COV


class FieldDimension(Enum):
    """字段量纲（6 价量特征，与 AlphaCFG 一致）"""
    PRICE = "价格"      # OPEN, HIGH, LOW, CLOSE, VWAP
    VOLUME = "成交量"   # VOLUME
    DIMENSIONLESS = "无量纲"  # RANK 结果、比值


# 运算符分类映射
OP_CATEGORY = {
    "sum": OpCategory.TIME_AGG,
    "mean": OpCategory.TIME_AGG,
    "std": OpCategory.TIME_AGG,
    "delta": OpCategory.TIME_AGG,
    "delay": OpCategory.TIME_AGG,
    "tsmax": OpCategory.TIME_AGG,
    "tsmin": OpCategory.TIME_AGG,
    "tsrank": OpCategory.TIME_AGG,
    "rank": OpCategory.CROSS_SECTION,
    "abs": OpCategory.ELEMENTWISE,
    "sign": OpCategory.ELEMENTWISE,
    "log": OpCategory.ELEMENTWISE,
    "add": OpCategory.BINARY_ARITH,
    "sub": OpCategory.BINARY_ARITH,
    "mul": OpCategory.BINARY_ARITH,
    "div": OpCategory.BINARY_ARITH,
    "max": OpCategory.BINARY_ARITH,
    "min": OpCategory.BINARY_ARITH,
    "corr": OpCategory.STAT_CORR,
    "cov": OpCategory.STAT_CORR,
}

# 字段量纲映射
FIELD_DIMENSION = {
    "open": FieldDimension.PRICE,
    "high": FieldDimension.PRICE,
    "low": FieldDimension.PRICE,
    "close": FieldDimension.PRICE,
    "vwap": FieldDimension.PRICE,
    "volume": FieldDimension.VOLUME,
}

# 时序聚合算子（只能包裹原始字段、逐元素变换、DELAY/DELTA）
TIME_AGG_OPS = {"sum", "mean", "std", "delta", "delay", "tsmax", "tsmin", "tsrank"}

# 逐元素变换
ELEMENTWISE_OPS = {"abs", "sign", "log"}

# 统计相关（需双变量+窗口）
STAT_CORR_OPS = {"corr", "cov"}

# 合法量纲运算（规则4）
# 价格±价格、成交量±成交量、收益率±收益率
COMPATIBLE_DIMENSIONS = {
    FieldDimension.PRICE: {FieldDimension.PRICE, FieldDimension.DIMENSIONLESS},
    FieldDimension.VOLUME: {FieldDimension.VOLUME, FieldDimension.DIMENSIONLESS},
    FieldDimension.DIMENSIONLESS: {
        FieldDimension.PRICE, FieldDimension.VOLUME, FieldDimension.DIMENSIONLESS
    },
}

# 运算符共现（软规则）：前置算子 -> 高频后置算子
CO_OCCURRENCE = {
    "delta": ["abs", "rank", "sum", "mean"],
    "delay": ["sub", "div", "corr"],
    "sum": ["div", "sub", "rank"],
    "mean": ["div", "sub", "rank"],
    "std": ["div", "rank"],
    "corr": ["rank", "tsrank"],
    "abs": ["sum", "mean", "rank"],
    "log": ["sub", "div", "corr"],
}


def get_node_output_type(node) -> Optional[str]:
    """获取节点输出类型：'timeseries' | 'crosssection' | 'any'"""
    from .expression import NodeType, RAW_FIELDS, OPERATOR_INFO
    
    if node.node_type in RAW_FIELDS:
        return "timeseries"
    if node.node_type == NodeType.RANK:
        return "crosssection"
    if node.node_type.value in TIME_AGG_OPS or node.node_type.value in ELEMENTWISE_OPS:
        return "timeseries"
    if node.node_type.value in STAT_CORR_OPS:
        return "timeseries"
    if node.node_type.value in {"add", "sub", "mul", "div", "max", "min"}:
        return "timeseries"  # 算术运算输出时序
    return "timeseries"


def get_node_dimension(node) -> Optional[FieldDimension]:
    """获取节点量纲（仅叶子或简单表达式）"""
    from .expression import NodeType, RAW_FIELDS
    
    if node.node_type in RAW_FIELDS:
        return FIELD_DIMENSION.get(node.node_type.value, FieldDimension.DIMENSIONLESS)
    if node.node_type == NodeType.RANK:
        return FieldDimension.DIMENSIONLESS
    if node.node_type.value in {"div", "mul"}:
        return FieldDimension.DIMENSIONLESS  # 比值/乘积常无量纲
    if node.node_type.value in ELEMENTWISE_OPS and node.children:
        return get_node_dimension(node.children[0])
    if node.node_type.value in {"add", "sub"} and node.children:
        d1 = get_node_dimension(node.children[0])
        d2 = get_node_dimension(node.children[1])
        if d1 and d2 and d2 in (COMPATIBLE_DIMENSIONS.get(d1) or set()):
            return d1
        return FieldDimension.DIMENSIONLESS
    return FieldDimension.DIMENSIONLESS


def get_valid_unary_ops_for_child(child_node) -> List[str]:
    """
    给定子节点，返回可包裹的一元运算符
    规则1：时序聚合只能包裹原始字段、逐元素变换、DELAY/DELTA
    规则2：嵌套深度限制
    """
    from .expression import NodeType, RAW_FIELDS
    
    output = get_node_output_type(child_node)
    valid = []
    
    # 原始字段：所有一元算子都可
    if child_node.node_type in RAW_FIELDS:
        valid = list(TIME_AGG_OPS | ELEMENTWISE_OPS | {"rank"})
        return valid
    
    # 逐元素变换结果：可接时序聚合、RANK
    if child_node.node_type.value in ELEMENTWISE_OPS:
        valid = list(TIME_AGG_OPS | {"rank"})
        return valid
    
    # DELAY/DELTA 结果：可接 SUM/MEAN/STD、ABS、RANK
    if child_node.node_type.value in {"delay", "delta"}:
        valid = ["sum", "mean", "std", "abs", "rank", "tsrank"]
        return valid
    
    # SUM/MEAN/STD 结果：可接 DIV/SUB/RANK、或同类型嵌套（MEAN(MEAN(...))）
    if child_node.node_type.value in {"sum", "mean", "std"}:
        valid = ["div", "sub", "rank", "mean", "sum"]  # 同类型嵌套+算术
        return valid
    
    # CORR/COV 结果：可接 RANK
    if child_node.node_type.value in STAT_CORR_OPS:
        valid = ["rank", "tsrank"]
        return valid
    
    # RANK 结果：可接算术运算（MUL/DIV等）
    if child_node.node_type.value == "rank":
        valid = ["add", "sub", "mul", "div", "max", "min"]
        return valid
    
    # 算术运算结果：可接 RANK
    if child_node.node_type.value in {"add", "sub", "mul", "div", "max", "min"}:
        valid = ["rank", "abs", "sign"]
        return valid
    
    return list(TIME_AGG_OPS | ELEMENTWISE_OPS | {"rank"})


def get_valid_binary_ops_for_children(left_node, right_node) -> List[str]:
    """
    给定左右子节点，返回合法的二元运算符
    规则4：单位一致性
    """
    from .expression import NodeType, RAW_FIELDS
    
    left_dim = get_node_dimension(left_node)
    right_dim = get_node_dimension(right_node)
    
    # CORR/COV：双变量需均为时序
    left_ts = get_node_output_type(left_node) == "timeseries"
    right_ts = get_node_output_type(right_node) == "timeseries"
    if left_ts and right_ts:
        valid = ["add", "sub", "mul", "div", "max", "min", "corr", "cov"]
    else:
        valid = ["add", "sub", "mul", "div", "max", "min"]
    
    # 量纲检查：ADD/SUB 需同量纲
    if left_dim and right_dim:
        compatible = right_dim in (COMPATIBLE_DIMENSIONS.get(left_dim) or set())
        if not compatible and left_dim != right_dim:
            valid = [o for o in valid if o in {"mul", "div", "corr", "cov"}]  # MUL/DIV 可跨量纲
    
    return valid


def get_valid_fields_for_binary_op(op: str, slot: int, sibling_node) -> List[str]:
    """
    二元运算符的某侧为字段时，返回合法字段
    slot: 0=左, 1=右
    """
    from .expression import NodeType, RAW_FIELDS
    
    sib_dim = get_node_dimension(sibling_node) if sibling_node else None
    
    if op in {"corr", "cov"}:
        return [f.value for f in RAW_FIELDS]  # 双时序即可
    
    if op in {"add", "sub"}:
        if sib_dim:
            compat = COMPATIBLE_DIMENSIONS.get(sib_dim, set())
            return [f.value for f in RAW_FIELDS if FIELD_DIMENSION.get(f.value, FieldDimension.DIMENSIONLESS) in compat]
        return [f.value for f in RAW_FIELDS]
    
    if op in {"mul", "div"}:
        return [f.value for f in RAW_FIELDS]  # MUL/DIV 较宽松
    
    return [f.value for f in RAW_FIELDS]


def get_grammar_aware_unary_op(current_root) -> Optional[Tuple[str, Optional[int]]]:
    """
    根据当前表达式根节点，返回一个符合语法的（一元运算符, window）
    用于在表达式外包一层
    """
    from .expression import OPERATOR_INFO, NodeType
    
    valid_ops = get_valid_unary_ops_for_child(current_root)
    if not valid_ops:
        return None
    
    # 软规则：优先选共现高频
    parent_op = current_root.node_type.value if current_root else None
    if parent_op and parent_op in CO_OCCURRENCE:
        preferred = [o for o in CO_OCCURRENCE[parent_op] if o in valid_ops]
        if preferred:
            op = random.choice(preferred)
        else:
            op = random.choice(valid_ops)
    else:
        op = random.choice(valid_ops)
    
    op_type = NodeType(op)
    info = OPERATOR_INFO.get(op_type, (1, False, 1, 10))
    needs_window = info[1] if len(info) > 1 else False
    min_w, max_w = (info[2], info[3]) if len(info) > 3 else (None, None)
    window = random.randint(min_w, max_w) if needs_window and min_w is not None and max_w is not None else None
    return (op, window)


def get_grammar_aware_binary_op_and_field(current_root, selected_field) -> Optional[Tuple[str, int, str]]:
    """
    当前表达式 + 选中字段，返回 (二元运算符, window, field)
    确保符合语法
    """
    from .expression import NodeType, RAW_FIELDS, OPERATOR_INFO, ExprNode
    
    field_node = ExprNode(NodeType(selected_field))
    valid_ops = get_valid_binary_ops_for_children(current_root, field_node)
    if not valid_ops:
        valid_ops = ["add", "sub", "mul", "div"]
    
    op = random.choice(valid_ops)
    op_type = NodeType(op)
    _, needs_window, min_w, max_w = OPERATOR_INFO.get(op_type, (2, False, None, None))
    window = random.randint(min_w, max_w) if needs_window and max_w else None
    return (op, window, selected_field)


def get_grammar_aware_second_child(op: str, first_child, max_depth: int = 2) -> Optional[str]:
    """
    二元运算符已确定，第一子节点已确定，生成符合语法的第二子节点类型
    返回: 'field' 表示需要选字段，或具体 NodeType
    """
    from .expression import NodeType, RAW_FIELDS
    
    if op in STAT_CORR_OPS:
        # CORR/COV 第二子节点应为字段或简单时序
        return "field"
    
    if op in {"add", "sub", "mul", "div", "max", "min"}:
        # 软规则：DIV 分母常为聚合；ADD/SUB 同类型
        return "field"
    
    return "field"


def get_grammar_compliant_initial_expressions() -> List[List[str]]:
    """
    返回符合语法的初始表达式前缀列表
    基于规则2、3、5的经济意义
    格式: 与 expression.from_prefix 兼容
    """
    return [
        ["add", "open", "close"],           # 价格+价格
        ["rank", "close"],                  # RANK(截面)
        ["std(20)", "volume"],              # STD(VOLUME, 20)
        ["tsrank(10)", "vwap"],             # TSRANK(VWAP, 10)
        ["corr(20)", "high", "low"],        # CORR(HIGH, LOW, 20)
        ["div", "volume", "close"],         # 量比类
        ["delta(10)", "close"],             # DELTA(CLOSE, 10)
        ["min", "high", "low"],             # MIN(HIGH, LOW)
        ["sub", "close", "delay(5)", "close"],  # 动量
        ["div", "sub", "close", "mean(20)", "close", "std(20)", "close"],  # Z-score
    ]
