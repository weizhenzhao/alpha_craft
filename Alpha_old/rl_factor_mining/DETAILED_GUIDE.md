# 强化学习因子挖掘 - 详细实现文档

## 一、整体架构流程

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        RL 因子挖掘系统架构                                    │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────┐  │
│  │   数据准备   │───▶│  表达式生成   │───▶│  因子求值    │───▶│ IC计算   │  │
│  └──────────────┘    └──────────────┘    └──────────────┘    └────┬─────┘  │
│         │                                                            │       │
│         ▼                                                            ▼       │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────┐  │
│  │  iFinD CSV   │    │  前缀表达式树 │    │  面板数据运算 │    │ 奖励计算 │  │
│  │  中证800指数  │    │  随机/变异   │    │  时序/截面   │    │ RL更新  │  │
│  └──────────────┘    └──────────────┘    └──────────────┘    └──────────┘  │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 二、主流程详细步骤

### 步骤 1: 数据准备与加载

**目的**: 从 iFinD 数据构建面板格式 (panel data)，提取计算所需的原始字段。

**代码位置**: `factor_gen/run_alphas191.py::prepare_stock_panel()`

```python
def prepare_stock_panel(stock_csv: str, index_excel: str, year: str = '2025') -> pd.DataFrame:
    """
    数据准备流程:
    1. 读取 iFinD 股票 CSV
    2. 读取中证800指数 Excel  
    3. 数据清洗（去除无效值、转数值）
    4. 按日期和股票代码构建面板
    5. 计算 vwap、returns 等派生字段
    """
    # 1.1 读取股票数据
    stock_data = pd.read_csv(stock_csv, encoding='utf-8-sig', low_memory=False)
    
    # 1.2 处理日期列
    date_col = '时间' if '时间' in stock_data.columns else 'dt'
    stock_data[date_col] = pd.to_datetime(stock_data[date_col].astype(str).str[:10])
    
    # 1.3 数值列转换
    stock_data['openPrice'] = pd.to_numeric(stock_data['开盘价(元)'], errors='coerce')
    stock_data['closePrice'] = pd.to_numeric(stock_data['收盘价(元)'], errors='coerce')
    stock_data['highestPrice'] = pd.to_numeric(stock_data['最高价(元)'], errors='coerce')
    stock_data['lowestPrice'] = pd.to_numeric(stock_data['最低价(元)'], errors='coerce')
    stock_data['volume'] = pd.to_numeric(stock_data['成交量(万股)'], errors='coerce')
    stock_data['amount'] = pd.to_numeric(stock_data['成交金额(万元)'], errors='coerce')
    
    # 1.4 与指数数据合并（确定交易日历）
    panel = panel.merge(target_df, how='outer', left_on=date_col, right_on='交易日期')
    
    # 1.5 构建面板格式 - MultiIndex columns: (field, asset)
    panel = panel[["asset", "date", "open", "close", "high", "low", "volume", "amount", "vwap"]]
    result = panel.pivot(index="date", columns="asset")
    
    return result  # shape: (dates, (fields, assets))
```

**关键输出**: 
- `panel` 是 MultiIndex DataFrame，columns 为 `(field, asset)`，如 `('close', '000001.SZ')`
- 后续表达式求值基于此面板进行列和时间的运算

---

### 步骤 2: 表达式表示（前缀表达式树）

**目的**: 将因子公式表示为树结构，便于遗传算法和 RL 操作。

**代码位置**: `Alpha_old/rl_factor_mining/expression.py`

```python
class NodeType(Enum):
    """表达式节点类型 - 两大类：原始字段和运算符"""
    # 原始数据字段（叶子节点）
    OPEN = 'open'
    HIGH = 'high'
    LOW = 'low'
    CLOSE = 'close'
    VOLUME = 'volume'
    VWAP = 'vwap'
    RETURNS = 'returns'
    
    # 运算符（内部节点）
    RANK = 'rank'        # 一元: 截面排序
    DELTA = 'delta'      # 一元: 时序差分，需窗口参数
    CORR = 'corr'        # 二元: 滚动相关，需窗口参数
    ADD = 'add'          # 二元: 加法
    # ... 其他运算符

@dataclass
class ExprNode:
    """表达式树节点 - 递归定义"""
    node_type: NodeType
    window: Optional[int] = None      # 时序运算符的窗口参数
    const_value: Optional[float] = None  # 常数节点的值
    children: List['ExprNode'] = None    # 子节点列表（递归）

class FactorExpression:
    """因子表达式 - 封装表达式树操作"""
    
    def to_prefix(self) -> List[str]:
        """转换为前缀表达式列表（波兰表示法）
        
        示例: RANK(CORR(CLOSE, VOLUME, 20))
        输出: ['rank', 'corr(20)', 'close', 'volume']
        """
        return self.root.to_prefix() if self.root else []
    
    def to_formula(self) -> str:
        """转换为可读公式字符串
        
        用于输出和验证
        """
        return self.root.to_formula() if self.root else ""
```

**前缀表示法示例**:

| 数学公式 | 前缀表示 |
|---------|---------|
| `RANK(CLOSE)` | `['rank', 'close']` |
| `DELTA(CLOSE, 5)` | `['delta(5)', 'close']` |
| `CORR(CLOSE, VOLUME, 20)` | `['corr(20)', 'close', 'volume']` |
| `ADD(RANK(CLOSE), RANK(VOLUME))` | `['add', 'rank', 'close', 'rank', 'volume']` |
| `ADD(placeholder, HIGH)` | `['add', '_placeholder_', 'high']`（增量构建中间状态）|

#### 增量式构建方法（新增）

支持逐步构建表达式树，用于进化式 episode 生成：

```python
class FactorExpression:
    """支持增量式构建的表达式类"""
    
    @staticmethod
    def create_with_root_operator(op_type: NodeType, window=None) -> 'FactorExpression':
        """创建以运算符为根的表达式，子节点为占位符"""
        arity = OPERATOR_INFO[op_type][0]
        root = ExprNode(op_type, window=window)
        for _ in range(arity):
            root.children.append(ExprNode(NodeType.PLACEHOLDER))
        return FactorExpression(root)
    
    def find_empty_slots(self) -> List[tuple]:
        """找到所有待填充的空位（placeholder）"""
        slots = []
        def _find(node, path):
            if node.node_type == NodeType.PLACEHOLDER:
                slots.append((path[:-1], path[-1]))
                return
            for i, child in enumerate(node.children):
                _find(child, path + [i])
        _find(self.root, [])
        return slots
    
    def fill_slot(self, slot_idx, node_type, window=None) -> bool:
        """在指定空位填充节点（字段或运算符）"""
        slots = self.find_empty_slots()
        if slot_idx >= len(slots):
            return False
        parent_path, child_idx = slots[slot_idx]
        
        # 创建新节点
        new_node = ExprNode(node_type, window=window)
        if node_type in OPERATOR_INFO:
            arity = OPERATOR_INFO[node_type][0]
            for _ in range(arity):
                new_node.children.append(ExprNode(NodeType.PLACEHOLDER))
        
        # 替换占位符
        parent = self._get_node_at_path(parent_path)
        parent.children[child_idx] = new_node
        return True
    
    def has_empty_slots(self) -> bool:
        """检查是否还有空位需要填充"""
        return len(self.find_empty_slots()) > 0
    
    def is_complete(self) -> bool:
        """检查表达式是否完整（没有占位符）"""
        return not self.has_empty_slots()
```

---

### 步骤 3: 表达式求值

**目的**: 将表达式树转换为因子值的 DataFrame。

**代码位置**: `Alpha_old/rl_factor_mining/expression.py::ExpressionEvaluator`

```python
class ExpressionEvaluator:
    """表达式求值器 - 递归求值表达式树"""
    
    def __init__(self, panel_data: pd.DataFrame):
        # 从面板提取各字段的 DataFrame
        self.data = {
            'open': panel_data['open'] if 'open' in ... else panel_data.xs('open', axis=1, level=0),
            'high': panel_data['high'] if 'high' in ... else panel_data.xs('high', axis=1, level=0),
            'close': panel_data['close'] if 'close' in ... else panel_data.xs('close', axis=1, level=0),
            'volume': panel_data['volume'] if 'volume' in ... else panel_data.xs('volume', axis=1, level=0),
            'vwap': panel_data['vwap'] if 'vwap' in ... else panel_data.xs('vwap', axis=1, level=0),
        }
        self.cache = {}  # 求值缓存，避免重复计算
    
    def evaluate(self, node: ExprNode) -> pd.DataFrame:
        """递归求值 - 核心算法"""
        cache_key = str(node.to_prefix())
        if cache_key in self.cache:
            return self.cache[cache_key]
        
        result = None
        
        # 情况 1: 叶子节点 - 返回原始数据
        if node.node_type in RAW_FIELDS:
            result = self.data[node.node_type.value].copy()
        
        # 情况 2: 一元运算符
        elif node.node_type == NodeType.RANK:
            child_val = self.evaluate(node.children[0])  # 递归求子节点
            result = self._rank(child_val)  # 截面排序
            
        elif node.node_type == NodeType.DELTA:
            child_val = self.evaluate(node.children[0])
            result = self._delta(child_val, node.window)  # 时序差分
            
        elif node.node_type == NodeType.SUM:
            child_val = self.evaluate(node.children[0])
            result = self._sum(child_val, node.window)  # 滚动求和
        
        # 情况 3: 二元运算符
        elif node.node_type == NodeType.ADD:
            left = self.evaluate(node.children[0])
            right = self.evaluate(node.children[1])
            result = left + right
            
        elif node.node_type == NodeType.CORR:
            left = self.evaluate(node.children[0])
            right = self.evaluate(node.children[1])
            result = self._corr(left, right, node.window)  # 滚动相关
        
        # 缓存结果
        self.cache[cache_key] = result
        return result
    
    def _rank(self, df):
        """截面排序: 每行（日期）内对资产排序并转百分比"""
        return df.rank(axis=1, method='min', pct=True)
    
    def _delta(self, df, period):
        """时序差分: 每列（资产）的时间序列差分"""
        return df.diff(period)
    
    def _sum(self, df, window):
        """滚动求和: 每列的滚动窗口求和"""
        return df.rolling(window, min_periods=1).sum()
    
    def _corr(self, x, y, window):
        """滚动相关: 两列间的滚动相关系数"""
        return x.rolling(window).corr(y).fillna(0)
```

**求值流程示例**:

```
表达式: RANK(DELTA(CLOSE, 5))

求值过程:
1. evaluate(NodeType.RANK)
   └─ evaluate(NodeType.DELTA, window=5)
      └─ evaluate(NodeType.CLOSE)
         └─ 返回 close DataFrame (dates × assets)
      └─ _delta(close_df, 5) 
         └─ 对每列做 diff(5)，得到 delta_close
   └─ _rank(delta_close)
      └─ 对每行做 rank(axis=1)，得到最终因子值

输出: DataFrame (dates × assets)，每个单元格是该日期该股票的因子值
```

---

### 步骤 4: IC 计算（奖励函数核心）

**目的**: 计算因子与未来收益率的秩相关系数，作为 RL 奖励信号。

**代码位置**: `Alpha_old/rl_factor_mining/environment.py::FactorMiningEnv.calculate_ic()`

```python
def calculate_ic(self, factor_values: pd.DataFrame) -> Tuple[float, float]:
    """
    IC 计算流程:
    1. 展平因子和收益率（从 date×asset 二维变一维）
    2. 按日期分组
    3. 每天计算 Spearman 秩相关系数
    4. 汇总得到 IC 均值和 ICIR
    """
    # 4.1 展平为 Series: index = (date, asset)
    factor_flat = factor_values.stack()  # shape: (date*asset,)
    returns_flat = self.returns.stack()
    
    # 4.2 对齐索引（确保同一天同一股票）
    common_idx = factor_flat.index.intersection(returns_flat.index)
    factor_aligned = factor_flat.loc[common_idx]
    returns_aligned = returns_flat.loc[common_idx]
    
    # 4.3 按日期分组计算 IC
    dates = factor_aligned.index.get_level_values(0)
    unique_dates = np.unique(dates)
    
    ic_list = []
    for dt in unique_dates:
        mask = dates == dt
        f_day = factor_aligned[mask]  # 该日所有股票的因子值
        r_day = returns_aligned[mask]   # 该日所有股票的未来收益
        
        if len(f_day) < 5:  # 股票数太少跳过
            continue
        
        # 转换为秩（排名）
        f_rank = f_day.rank()
        r_rank = r_day.rank()
        
        # Spearman 相关系数 = 秩相关系数
        ic = f_rank.corr(r_rank, method='spearman')
        if not np.isnan(ic):
            ic_list.append(ic)
    
    # 4.4 汇总统计
    ic_mean = np.mean(ic_list)           # IC 均值
    ic_std = np.std(ic_list)             # IC 标准差
    icir = ic_mean / (ic_std + 1e-6)     # ICIR = IC均值 / IC标准差
    
    return ic_mean, icir
```

**IC 含义解释**:
- **IC > 0**: 因子与未来收益正相关（因子值大的股票未来涨得多）
- **IC < 0**: 负相关（可反向操作）
- **|IC| > 0.03**: 通常认为是有效的因子
- **ICIR > 0.3**: 因子稳定性较好

---

### 步骤 5: PPO 强化学习训练循环（含并行批量评估）

**目的**: 使用 PPO (Proximal Policy Optimization) 算法训练策略网络，并支持并行批量评估加速。

**核心改进**:
1. **PPO 算法**: 比 REINFORCE 更稳定，支持样本复用
2. **批量并行评估**: 每个 episode 的多个表达式并行计算 IC（多进程加速）
3. **价值网络**: 估计状态价值，用于计算优势函数
4. **GAE 优势估计**: 更稳定的梯度信号

**代码位置**: `Alpha_old/rl_factor_mining/agent.py::PPOFactorMiner`

#### 5.1 网络架构（带残差连接）

```python
class PolicyNetwork(nn.Module):
    """策略网络 - 输出动作概率（带残差连接 + LayerNorm，增强稳定性）"""
    def __init__(self, state_dim=33, hidden_dim=128, action_dim=28):
        # 输入投影层
        self.input_proj = nn.Linear(state_dim, hidden_dim)
        
        # 残差块层（维度一致，便于残差连接）
        self.res_block1 = nn.Linear(hidden_dim, hidden_dim)
        self.res_block2 = nn.Linear(hidden_dim, hidden_dim)
        self.res_block3 = nn.Linear(hidden_dim, hidden_dim)
        
        # LayerNorm 用于稳定残差学习
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.norm3 = nn.LayerNorm(hidden_dim)
        
        self.output = nn.Linear(hidden_dim, action_dim)
        self.dropout = nn.Dropout(0.2)
    
    def forward(self, x):
        # 输入投影
        x = self.input_proj(x)
        
        # 残差块 1: x = relu(norm(x + res_block(x)))
        residual = x
        x = self.res_block1(x)
        x = self.dropout(x)
        x = self.norm1(x + residual)  # 残差连接 + LayerNorm
        x = torch.relu(x)
        
        # 残差块 2
        residual = x
        x = self.res_block2(x)
        x = self.dropout(x)
        x = self.norm2(x + residual)
        x = torch.relu(x)
        
        # 残差块 3
        residual = x
        x = self.res_block3(x)
        x = self.dropout(x)
        x = self.norm3(x + residual)
        x = torch.relu(x)
        
        logits = self.output(x)
        return logits

class ValueNetwork(nn.Module):
    """价值网络 - 估计状态价值 V(s)（带残差连接）"""
    def __init__(self, state_dim=33, hidden_dim=128):
        # 结构同 PolicyNetwork，最后输出1维状态价值
        self.input_proj = nn.Linear(state_dim, hidden_dim)
        self.res_block1 = nn.Linear(hidden_dim, hidden_dim)
        self.res_block2 = nn.Linear(hidden_dim, hidden_dim)
        self.res_block3 = nn.Linear(hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.norm3 = nn.LayerNorm(hidden_dim)
        self.output = nn.Linear(hidden_dim, 1)  # 输出标量价值
        self.dropout = nn.Dropout(0.2)
    
    def forward(self, x):
        # 与 PolicyNetwork 相同的前向传播
        x = self.input_proj(x)
        
        residual = x
        x = self.res_block1(x)
        x = self.dropout(x)
        x = self.norm1(x + residual)
        x = torch.relu(x)
        
        residual = x
        x = self.res_block2(x)
        x = self.dropout(x)
        x = self.norm2(x + residual)
        x = torch.relu(x)
        
        residual = x
        x = self.res_block3(x)
        x = self.dropout(x)
        x = self.norm3(x + residual)
        x = torch.relu(x)
        
        value = self.output(x)
        return value.squeeze(-1)
```

**残差连接设计说明**:
- **残差块结构**: `x = relu(norm(x + res_block(x)))`
- **跳跃连接**: 每层输入直接加到输出上，缓解梯度消失
- **LayerNorm**: 在残差相加后归一化，稳定深层网络训练
- **3层残差块**: 保持网络表达能力的同时确保梯度流畅传播

#### 5.2 网络参数初始化策略

**初始化目标**: 确保训练初期网络输出合理，加速收敛

```python
def _init_weights(self):
    """
    网络参数初始化策略：
    1. 线性层使用 Kaiming 初始化（适配 ReLU 激活）
    2. LayerNorm 初始化为标准状态（gamma=1, beta=0）
    3. 输出层使用较小增益，避免初始输出过大
    """
    for name, module in self.named_modules():
        if isinstance(module, nn.Linear):
            if name == 'output':
                # 输出层：较小增益 (a=0.1)，避免初始 logits/values 过大
                nn.init.kaiming_normal_(module.weight, 
                                       mode='fan_in', 
                                       nonlinearity='relu', 
                                       a=0.1)  # 减小初始方差
            else:
                # 隐藏层：标准 Kaiming 初始化
                nn.init.kaiming_normal_(module.weight, 
                                       mode='fan_in', 
                                       nonlinearity='relu')
            
            # Bias 初始化为 0
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        
        elif isinstance(module, nn.LayerNorm):
            # LayerNorm: weight=1, bias=0（标准配置）
            nn.init.constant_(module.weight, 1.0)
            nn.init.constant_(module.bias, 0)
```

**初始化效果验证**:
| 指标 | 策略网络初始值 | 价值网络初始值 | 理想值 |
|------|---------------|---------------|--------|
| 隐藏层权重 std | ~0.125 | ~0.125 | ~0.12-0.13 (Kaiming) |
| 输出层权重 std | ~0.12 | ~0.12 | 较小即可 |
| 策略熵 | ~2.9 | - | 接近 uniform(3.33) |
| 价值输出范围 | - | [-3.6, -0.3] | 围绕 0 附近 |

**初始化优势**:
1. **Kaiming 初始化**: 专为 ReLU 设计，保持前向/反向传播方差稳定
2. **输出层保守**: 较小增益避免初始策略过于确定性（熵保留好）
3. **LayerNorm 标准态**: gamma=1, beta=0 确保归一化层初始时"透明"
4. **零偏置**: 简化初始学习，让网络从 0 开始学习调整

#### 5.3 批量并行评估（关键加速！）

#### 5.2 批量并行评估（关键加速！）

```python
# 新增: batch_evaluator.py - 批量并行评估器
from multiprocessing import Pool

def _eval_single_expression(args: Tuple) -> Dict:
    """评估单个表达式的包装函数（用于多进程）"""
    expr, panel_data, returns_data, min_stocks = args
    
    evaluator = ExpressionEvaluator(panel_data)
    factor_values = evaluator.evaluate_expression(expr)
    ic_mean, icir = _calculate_ic_single(factor_values, returns_data)
    
    return {'ic': ic_mean, 'icir': icir, 'formula': expr.to_formula()}

class BatchEvaluator:
    """批量评估器 - 并行评估多个表达式"""
    
    def evaluate_batch(self, expressions: List[FactorExpression]) -> List[Dict]:
        """使用多进程池并行评估"""
        args_list = [
            (expr, self.panel_data, self.returns_data, self.min_stocks)
            for expr in expressions
        ]
        
        with Pool(processes=self.n_workers) as pool:
            results = pool.map(_eval_single_expression, args_list)
        
        return results
```

#### 5.3 Episode 训练流程（进化式构建 + 并行评估）

```python
class PPOFactorMiner:
    """PPO 因子挖掘器 - 进化式构建版本"""
    
    def train_episode(self, env, partner_pool, epsilon, 
                       use_batch_eval=True, n_workers=15, episode=0) -> Dict:
        """
        训练一个 episode - 进化式构建 + 并行批量评估
        
        流程:
        1. 生成初始完整表达式（Step 0）
        2. 基于前一个表达式逐步修改（Step 1~n）
        3. 批量并行评估所有完整表达式
        4. 计算 reward（含滑动窗口创新奖励）并存储
        5. PPO 更新
        """
        from expression import RAW_FIELDS, ALL_OPERATORS, random_expression, copy_node
        
        # ===== 步骤 1: 初始化表达式（进化式起点）=====
        state_expr = random_expression(max_depth=env.max_depth)
        print(f"  初始表达式: {state_expr.to_formula()}")
        
        trajectory_data = []
        expressions = []
        
        # ===== 步骤 2: 进化式构建（基于前一个修改）=====
        for step in range(env.max_steps):
            state_vec = env.get_state_vector()
            
            # 选择动作（28 个节点类型之一）
            action_idx, node_type, log_prob, value = self.select_action(state_vec, epsilon)
            
            # 执行动作（去掉 mutate，使用确定性操作）
            if node_type in RAW_FIELDS:
                # 字段动作 → 用 ADD 包装当前表达式和选中字段
                # 例：选择 CLOSE → ADD(当前表达式, CLOSE)
                if state_expr.depth() < env.max_depth:
                    new_root = ExprNode(NodeType('add'))
                    new_root.children.append(copy_node(state_expr.root))  # 当前表达式
                    new_root.children.append(ExprNode(node_type))          # 选中字段
                    state_expr = FactorExpression(new_root)
                else:
                    # 深度已满，跳过（保持原表达式）
                    pass
            else:
                # 运算符动作 → extend（包装一层）
                if state_expr.depth() < env.max_depth:
                    # 用运算符包装当前表达式
                    arity, needs_window, min_w, max_w = OPERATOR_INFO[node_type]
                    window = random.randint(min_w, max_w) if needs_window else None
                    new_root = ExprNode(node_type, window=window)
                    new_root.children.append(copy_node(state_expr.root))
                    if arity == 2:
                        second_child = random_expression(max_depth=2)
                        new_root.children.append(second_child.root)
                    state_expr = FactorExpression(new_root)
                else:
                    # 深度已满，跳过（保持原表达式）
                    pass
            
            # 存储（每步都是完整表达式）
            expr_copy = FactorExpression()
            expr_copy.from_prefix(state_expr.to_prefix())
            
            trajectory_data.append({
                'state': state_vec, 'action': action_idx,
                'log_prob': log_prob, 'value': value,
                'expression': expr_copy
            })
            expressions.append(expr_copy)
            print(f"    Step {step+1}: {expr_copy.to_formula()}")
        
        # ===== 步骤 3: 批量并行评估 =====
        print(f"  [并行评估] {len(expressions)} 个表达式，使用 {n_workers} 进程...")
        
        evaluator = BatchEvaluator(env.evaluator.panel, env.returns, n_workers)
        results = evaluator.evaluate_batch(expressions)
        
        # ===== 步骤 4: 计算 reward（滑动窗口创新奖励）=====
        total_reward = 0
        best_ic = 0
        
        for i, (traj, result) in enumerate(zip(trajectory_data, results)):
            ic_mean = result['ic']
            icir = result['icir']
            
            # 基础 reward（范围限制）
            reward = abs(ic_mean) * 100
            if abs(ic_mean) > 0.05:
                reward += min(5.0, abs(ic_mean) * 100)
            if icir > 0.3:
                reward += min(2.0, icir * 5)
            
            # 复杂度奖励/惩罚
            depth = expressions[i].depth()
            if 3 <= depth <= 5:
                reward += 1.0
            if depth <= 2:
                reward -= 1.0
            depth_penalty = max(0, depth - 6) * 0.3
            reward -= depth_penalty
            
            # 创新奖励（滑动窗口，最近 10 个 episode）
            expr_prefix = tuple(expressions[i].to_prefix())
            is_new = all(expr_prefix != e for _, e in self.seen_expressions_window)
            self.seen_expressions_window.append((episode, expr_prefix))
            self.seen_expressions_window = [(ep, e) for ep, e in self.seen_expressions_window if ep > episode - 10]
            
            if is_new and abs(ic_mean) > 0.04:
                reward += min(2.0, abs(ic_mean) * 40)
            
            # 限制范围 [-5, 10]
            reward = max(-5.0, min(10.0, reward))
            
            # 存储到 PPO 缓冲区
            self.store_transition(...)
            total_reward += reward
            
            if abs(ic_mean) > abs(best_ic):
                best_ic = ic_mean
        
        # ===== 步骤 5: PPO 更新（batch_size=5 匹配 max_steps）=====
        loss_info = self.update()  # 使用 batch_size=5
        
        return {
            'total_reward': total_reward,
            'best_ic': best_ic,
            'policy_loss': loss_info.get('policy_loss'),
            'value_loss': loss_info.get('value_loss')
        }
```

#### 5.4 PPO 核心更新算法

```python
def update(self) -> Dict:
    """
    PPO 核心更新算法
    
    1. 从缓冲区采样数据
    2. 计算 GAE 优势估计
    3. 多次 epoch 更新（样本复用）
    4. 裁剪目标函数限制策略变化
    """
    # 计算 GAE 优势
    advantages, returns = self.compute_gae(rewards, values, dones)
    
    # PPO 多次更新（样本复用关键！）
    for epoch in range(self.ppo_epochs):
        for batch in batches:
            # 新策略概率
            logits = self.policy(batch_states)
            probs = torch.softmax(logits, dim=-1)
            new_log_probs = torch.log(probs.gather(1, batch_actions))
            
            # 概率比率 r(θ)
            ratio = torch.exp(new_log_probs - batch_old_log_probs)
            
            # 裁剪目标（PPO 核心！）
            surr1 = ratio * batch_advantages
            surr2 = torch.clamp(ratio, 1-clip_eps, 1+clip_eps) * batch_advantages
            policy_loss = -torch.min(surr1, surr2).mean()
            
            # 更新策略网络和价值网络
            ...
```

#### 5.5 加速效果对比

| 模式 | 每 episode 时间 | 100 episodes 总时间 | 加速比 |
|-----|-----------------|-------------------|-------|
| 串行评估 | ~60 秒 | ~100 分钟 | 1x |
| 并行评估 (15 进程) | ~5 秒 | ~8 分钟 | **~12x** |

---

## 三、完整训练主流程

**代码位置**: `Alpha_old/rl_factor_mining/train.py::main()`

```python
def main():
    # 阶段 1: 数据准备
    train_panel, train_returns, val_panel, val_returns = prepare_data(
        data_csv, index_excel, year
    )
    # train_panel: 训练用面板数据 (80%)
    # val_panel: 验证用面板数据 (20%)
    
    # 阶段 2: 创建环境
    train_env = FactorMiningEnv(train_panel, train_returns, max_steps=15)
    val_env = FactorMiningEnv(val_panel, val_returns, max_steps=15)
    
    # 阶段 3: 创建 RL 智能体
    agent = PPOFactorMiner(state_dim=33, hidden_dim=128)
    
    # 阶段 4: 训练循环
    for episode in range(episodes):
        # 递减探索率
        epsilon = max(0.1, 1.0 - episode / (episodes * 0.8))
        
        # 训练一个 episode
        stats = agent.train_episode(train_env, expression_pool, epsilon)
        
        # 定期验证
        if (episode + 1) % 50 == 0:
            # 在验证集上评估当前最佳因子
            val_ic, val_icir = validate_on_env(val_env, train_env.current_expr)
            print(f"Episode {episode+1}: Train IC={stats['best_ic']:.4f}, Val IC={val_ic:.4f}")
        
        # 更新表达式池（用于交叉操作）
        if stats['best_ic'] > 0.02:
            expression_pool.append(train_env.current_expr)
    
    # 阶段 5: 输出结果
    print("Top 10 发现的高 IC 因子:")
    for i, (ic, formula, icir) in enumerate(agent.best_expressions[:10], 1):
        print(f"{i}. IC={ic:.4f}, ICIR={icir:.4f}, {formula}")
    
    # 阶段 6: 保存模型和结果
    agent.save(f'{save_dir}/rl_factor_model.pt')
    save_results(agent.best_expressions, f'{save_dir}/rl_results.json')
```

---

## 四、数据流向图

```
原始数据                    表达式表示              因子值计算               IC评估
─────────                  ───────────            ───────────            ────────

iFinD CSV                  前缀表达式树            递归求值                 截面秩相关
    │                           │                      │                      │
    ▼                           ▼                      ▼                      ▼
┌─────────┐              ┌─────────────┐          ┌─────────────┐        ┌─────────┐
│  读取   │              │ ExprNode    │          │ 时序运算    │        │ 每天    │
│ 清洗    │─────────────▶│ - node_type │─────────▶│ - delta     │───────▶│ 因子值   │
│ 转换    │              │ - window    │          │ - sum       │        │ 与收益  │
└────┬────┘              │ - children  │          │ - corr      │        │ 算相关  │
     │                   └─────────────┘          └─────────────┘        └────┬────┘
     │                                                                          │
     ▼                                                                          ▼
面板数据 (Panel)                                                        IC均值/ICIR
- MultiIndex: (field, asset)                                             ↓
- shape: (dates, fields×assets)                                   RL奖励信号
     │                                                            - |IC| × 100
     ▼                                                            - 高 IC 额外奖励
特征提取                                                          - 深度惩罚
┌─────────────┐
│ 状态向量    │
│ - 深度      │
│ - 节点数    │
│ - 运算符统计 │
└─────────────┘
     │
     ▼
策略网络 (Policy Network)
- 输入: 20维状态向量
- 隐藏层: 128维
- 输出: 4维动作概率 [mutate, crossover, extend, shrink]
```

---

## 五、核心设计决策说明

### 5.1 为什么选择前缀表达式树？

| 特性 | 前缀表达式 | 中缀表达式 | 后缀表达式 |
|-----|-----------|-----------|-----------|
| 递归求值 | ✅ 自然递归 | ❌ 需解析括号 | ✅ 可用栈 |
| 遗传操作 | ✅ 子树替换直观 | ❌ 复杂 | ✅ 较直观 |
| 可读性 | ⚠️ 一般 | ✅ 好 | ⚠️ 一般 |
| 程序生成 | ✅ 直接构建 | ❌ 需处理优先级 | ✅ 直接构建 |

### 5.2 奖励函数设计

```python
reward = |IC| × 100                    # 基础奖励

if |IC| > 0.03:                        # 高 IC 阈值
    reward += |IC| × 200               # 额外奖励

if ICIR > 0.3:                         # 稳定性奖励
    reward += ICIR × 50

reward -= max(0, depth - 5) × 0.5      # 深度惩罚（防止过拟合）
```

### 5.3 状态向量构成

```python
state_vector = [
    depth,              # 表达式深度（防止过深）
    node_count,         # 节点总数
    current_step,       # 当前 episode 步数
    best_ic_so_far,     # 历史最佳 IC
    count(rank),        # 各运算符出现次数
    count(delta),       # （用于策略网络学习偏好）
    count(corr),
    ...
]  # 共 20 维
```

---

## 六、使用方法（按顺序）

```bash
# 步骤 1: 快速测试（验证系统正常）
python -m Alpha_old.rl_factor_mining.run_quick_test

# 步骤 2: 小规模训练（测试参数）
python -m Alpha_old.rl_factor_mining.train \
    --method rl \
    --episodes 50 \
    --year 2025

# 步骤 3: 完整训练
python -m Alpha_old.rl_factor_mining.train \
    --method ppo \
    --episodes 500 \
    --max-steps 20 \
    --save-dir ./rl_results

# 步骤 4: 查看结果
cat rl_results/ppo/ppo_results.json
```

---

## 七、最新实现变更（重要更新）

### 7.1 动作空间扩展（28 个直接选择）

**变更**: 动作空间从 3 个（mutate/crossover/extend）扩展到 **28 个直接节点类型选择**（8 字段 + 20 运算符）。

```python
# 原动作空间
self.actions = ['mutate', 'crossover', 'extend']  # 3 个

# 新动作空间
ALL_ACTIONS = RAW_FIELDS + ALL_OPERATORS  # 26→28 个
# RAW_FIELDS: OPEN, HIGH, LOW, CLOSE, VOLUME, VWAP, AMOUNT, RETURNS
# ALL_OPERATORS: RANK, ABS, ADD, SUB, MUL, DELTA, CORR, COV, etc.
```

**执行逻辑**:
- 字段动作 → 执行 `mutate`（随机修改表达式）
- 运算符动作 → 执行 `extend`（用运算符包装当前表达式，增加一层）

### 7.2 进化式 Episode 构建

**变更**: 每个 episode 采用**基于前一个表达式逐步修改**的进化式构建，而非独立生成。

```python
# 进化式构建流程
Step 0: 生成初始完整表达式（如 ADD(OPEN, HIGH)）
Step 1: 基于 Step 0 修改 → MUL(ADD(OPEN, HIGH), VOLUME)
Step 2: 基于 Step 1 修改 → MUL(ADD(OPEN, LOW), VOLUME)
...
```

**优势**:
- 每个 step 都是完整表达式，可立即计算 IC
- 策略网络学习的是"如何修改"而非"从头生成"
- 更稳定的策略学习过程

### 7.3 TensorBoard 可视化

**新增**: 支持 TensorBoard 实时可视化训练过程。

标量分组（见 `train.py`）：

| 前缀 | 含义 |
|------|------|
| `PPO/Return` | 本局回报合计 |
| `PPO/Epsilon` | 先验混合权重 ε：在**合法动作**上对 mask 后 softmax 先验与 **Dirichlet(α)** 做凸组合再采样（类 MCTS 根结点噪声）。`PPOFactorMiner(prior_dirichlet_root_only=True)` 时仅每局**第一步**使用 ε；为 0 时退化为纯策略采样。`prior_dirichlet_alpha` 默认 0.03 |
| `PPO/Episode_Length` | 本局步数/转移数 |
| `PPO/Discarded` | 是否因深度顶格未完成丢弃整局 (0/1) |
| `PPO/Entropy` | 策略熵（有 PPO 更新时） |
| `IC/Episode_Abs` | 本局终端 IC 绝对值 |
| `IC/Best_So_Far_Abs` | 迄今最佳 \|IC\|（按训练集 episode 更新） |
| `Loss/Policy`, `Loss/Value` | PPO 损失（有更新时） |

**启动命令**:
```bash
tensorboard --logdir=./rl_factor_results/ppo/runs --port=6006
```

### 7.4 修复的关键 Bug

#### Bug 1: batch_size 不匹配
**问题**: `batch_size=32` 大于每个 episode 的 5 个 step，导致 PPO 几乎不更新。
**修复**: 改为 `batch_size=5`（与 `max_steps` 匹配）。

#### Bug 2: 表达式重置问题
**问题**: 旧代码每步重置表达式，导致无法学习连贯的修改策略。
**修复**: 改为进化式构建，每步基于前一个表达式修改。

#### Bug 3: Reward 非平稳性
**问题**: `seen_expressions` 每 episode 重置，导致同一表达式获得不同 reward。
**修复**: 采用滑动窗口机制（保留最近 10 个 episode 的表达式记忆）。

### 7.5 超参数调整

```python
# Epsilon 设置（保守探索）
epsilon = max(0.05, 0.3 - episode * 0.25 / episodes)
# Episode 1: 0.30 → Episode 100: 0.05

# Reward 范围限制
reward = max(-5.0, min(10.0, reward))  # 限制在 [-5, 10]

# 创新奖励（滑动窗口）
if is_new and abs(ic_mean) > 0.04:
    novelty_bonus = min(2.0, abs(ic_mean) * 40)  # 与 IC 质量挂钩
```

## 八、扩展建议

1. **调整 PPO 超参数**: 根据具体数据调整 `clip_eps`, `ppo_epochs`, `gae_lambda` 以获得更好效果
2. **添加树形神经网络**: 使用 Tree-LSTM 或 GNN 处理表达式树结构
3. **多目标优化**: 同时优化 IC、换手率、回撤等多个指标
4. **预训练策略**: 在已知好因子上预训练策略网络，加速收敛
5. **自适应并行度**: 根据 CPU 核心数自动调整 `n_workers`
6. **早停机制**: 当 IC 连续多个 episode 没有提升时自动停止，节省计算资源
7. **增量式构建可视化**: 在 TensorBoard 中添加表达式结构可视化
8. **动作掩码**: 根据当前表达式深度动态屏蔽某些动作（如已达最大深度时禁止 extend）
