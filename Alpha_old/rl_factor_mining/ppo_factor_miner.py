#!/usr/bin/env python3
"""
PPO 因子挖掘器 - 使用 PPO 算法稳定训练
包含策略网络和价值网络，支持 GAE 优势估计和裁剪目标
"""

import math
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import List, Tuple, Dict, Optional
import random

from .shared_policy_value import SharedPolicyValueNet
from .asr_encoder import ASRTreeEncoder, clone_expression


class PPOFactorMiner:
    """
    PPO 因子挖掘器 - 使用 PPO 算法稳定训练
    
    PPO 核心改进：
    1. 经验回放缓冲区 - 样本可以复用多次
    2. 价值网络 - 估计状态价值，计算优势函数
    3. GAE - 更稳定的优势估计
    4. 裁剪目标 - 限制策略更新幅度，防止崩溃
    """
    
    def __init__(self, asr_embed_dim: int = 128, hidden_dim: int = 128,
                 lr_policy: float = 3e-4, lr_value: float = 1e-3,
                 gamma: float = 0.99, gae_lambda: float = 0.95,
                 clip_eps: float = 0.2, ppo_epochs: int = 4,
                 batch_size: int = 16, entropy_coef: float = 0.01,
                 value_coef: float = 0.5, nan_penalty_coef: float = 10.0,
                 prior_dirichlet_alpha: float = 0.03,
                 prior_dirichlet_root_only: bool = True,
                 replay_buffer_size: int = 20000,
                 returns_clip_abs: Optional[float] = 1.0,
                 device: str = None):
        """
        Args:
            asr_embed_dim: ASR 树编码器输出维度（与 Policy/Value 输入维一致，对齐 AlphaCFG 常用 128）
            hidden_dim: 保留兼容；共享主干中间维固定为 64（与 AlphaCFG policy_.py 一致）
            lr_policy: ASR 编码器 + 共享主干 + 策略头学习率
            lr_value: 价值头学习率（仅 value_head 参数组；共享主干仍受两路梯度）
            gamma: 折扣因子
            gae_lambda: GAE 参数
            clip_eps: PPO 裁剪阈值 ε (通常 0.2)
            ppo_epochs: 每次收集数据后的更新次数
            batch_size: 每次更新的批次大小
            entropy_coef: 熵奖励系数（鼓励探索）
            value_coef: 价值损失系数（加权进总 loss）
            nan_penalty_coef: NaN 惩罚系数（因子 NaN 比例越高，reward 扣分越多）
            prior_dirichlet_alpha: 与 MCTS 根结点类似，在合法动作上对先验做 Dirichlet 噪声时的浓度 α（各维相同）
            prior_dirichlet_root_only: True 时仅在每局第一步（从初始 Q 出发的第一步）对先验加噪声，对应 MCTS「根」；
                False 时每一步都可用噪声（由 train_episode 的 epsilon 控制混合权重）
            replay_buffer_size: 经验回放缓冲区容量（转移条数上限，按「整局」从最早一局丢弃，避免截断 GAE）。
                ≤0 表示不限制（仅受内存约束）
            returns_clip_abs: 价值拟合目标对 returns 做 ``[-c,c]`` 裁剪；None 表示不裁剪（仅影响 value loss，GAE 仍用原 returns）
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.asr_embed_dim = asr_embed_dim
        
        # 导入所有可选动作（6 字段 + 18 运算符 = 24）
        from .expression import ALL_ACTIONS
        self.action_list = ALL_ACTIONS
        action_dim = len(self.action_list)
        
        # ASR → 定长向量；共享 trunk（embed→64→embed）+ policy_head / value_head（对齐 AlphaCFG 代码库）
        self.asr_encoder = ASRTreeEncoder(hidden_dim=asr_embed_dim, dropout=0.1).to(self.device)
        # AlphaCFG policy_.py 中第一层隐藏单元为 64；与 embed_dim 解耦
        trunk_hidden = 64
        self.actor_critic = SharedPolicyValueNet(
            embed_dim=asr_embed_dim,
            action_dim=action_dim,
            trunk_hidden=trunk_hidden,
            dropout=0.1,
        ).to(self.device)
        
        # 共享主干参数不能拆到两个 lr 组；策略头与价值头分学习率（与论文「双头」一致）
        self.optimizer = optim.Adam(
            [
                {'params': self.asr_encoder.parameters(), 'lr': lr_policy},
                {
                    'params': list(self.actor_critic.shared_trunk.parameters())
                    + list(self.actor_critic.policy_head.parameters()),
                    'lr': lr_policy,
                },
                {'params': self.actor_critic.value_head.parameters(), 'lr': lr_value},
            ]
        )
        
        # 超参数
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.ppo_epochs = ppo_epochs
        self.batch_size = batch_size
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.nan_penalty_coef = nan_penalty_coef
        self.prior_dirichlet_alpha = float(prior_dirichlet_alpha)
        self.prior_dirichlet_root_only = bool(prior_dirichlet_root_only)
        self.replay_buffer_size = int(replay_buffer_size)
        self.returns_clip_abs = (
            float(returns_clip_abs) if returns_clip_abs is not None and float(returns_clip_abs) > 0 else None
        )
        self._value_criterion_mse = nn.MSELoss()
        # 每局长度列表，用于在超容量时按整局 FIFO 丢弃（保持 PPO/GAE 轨迹完整）
        self._episode_lengths: List[int] = []
        
        # 经验回放缓冲区：状态为 ASR（表达式树快照），非手工统计向量
        self.buffer = {
            'state_exprs': [],
            'actions': [],
            'rewards': [],
            'next_state_exprs': [],
            'dones': [],
            'old_log_probs': [],
            'values': []
        }
        
        # 已见因子记忆（滑动窗口，最近 N 个 episode 的表达式，避免非平稳性）
        self.seen_expressions_window = []  # 存储 (episode, 表达式前缀) 的列表
        self.window_size = 10  # 滑动窗口大小
        
        # 全局最佳跟踪（跨episode）
        self.global_best_ic = 0.0  # 全局最佳IC值
        self.global_best_formula = ""  # 全局最佳公式
        
        # 训练记录
        self.episode_rewards = []
        self.episode_ics = []  # 每个episode的最佳IC
        self.best_expressions = []  # (ic, formula, icir, reward)
        # 终端 IC 批量评估：复用进程池，避免每批 games 重建 Pool + 重复序列化 panel
        self._ic_batch_evaluator = None
        self._ic_evaluator_key: Optional[Tuple[int, int, int]] = None

    def _get_ic_batch_evaluator(self, env, n_workers: int):
        """按 (panel, returns, n_workers) 缓存 BatchEvaluator；变更时关闭旧池。"""
        from .batch_evaluator import BatchEvaluator

        panel = env.evaluator.panel
        returns = env.returns
        key = (id(panel), id(returns), int(n_workers))
        if self._ic_batch_evaluator is not None and self._ic_evaluator_key == key:
            return self._ic_batch_evaluator
        if self._ic_batch_evaluator is not None:
            try:
                self._ic_batch_evaluator.close()
            except Exception:
                pass
        self._ic_batch_evaluator = BatchEvaluator(
            panel,
            returns,
            n_workers=n_workers,
            reuse_pool=True,
        )
        self._ic_evaluator_key = key
        return self._ic_batch_evaluator

    def close_ic_evaluator_pool(self) -> None:
        """显式释放 IC 评估子进程（训练结束或切换数据前可调用）。"""
        if self._ic_batch_evaluator is not None:
            try:
                self._ic_batch_evaluator.close()
            except Exception:
                pass
            self._ic_batch_evaluator = None
            self._ic_evaluator_key = None

    def select_action(self, state_expr, epsilon: float = 0.0) -> Tuple[int, str, float, float]:
        """
        根据策略选择动作 - 状态为当前表达式 ASR（FactorExpression）。
        直接选择 len(ALL_ACTIONS) 个节点类型之一（当前为 24）
        
        Returns:
            (action_idx, node_type_name, log_prob, value)
        """
        from .expression import FactorExpression
        
        if not isinstance(state_expr, FactorExpression):
            raise TypeError("PPO 状态须为 FactorExpression（ASR），请传 env.current_expr 或 clone_expression(...)")
        
        emb = self.asr_encoder.forward_expr(state_expr)
        
        with torch.no_grad():
            logits, value = self.actor_critic(emb)
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()
            action_idx = int(action.item())
            log_prob = dist.log_prob(action)
        
        if random.random() < epsilon:
            action_idx = random.randint(0, len(self.action_list) - 1)
            dist = torch.distributions.Categorical(logits=logits)
            log_prob = dist.log_prob(
                torch.tensor(action_idx, dtype=torch.long, device=self.device)
            )
        
        selected_node_type = self.action_list[action_idx]
        
        return action_idx, selected_node_type.value, log_prob.item(), float(value.item())
    
    def store_transition(self, state_expr, action, reward, next_state_expr, done, log_prob, value):
        """存储转移；state_expr / next_state_expr 为表达式树深拷贝（ASR 状态）"""
        self.buffer['state_exprs'].append(state_expr)
        self.buffer['actions'].append(action)
        self.buffer['rewards'].append(reward)
        self.buffer['next_state_exprs'].append(next_state_expr)
        self.buffer['dones'].append(done)
        self.buffer['old_log_probs'].append(log_prob)
        self.buffer['values'].append(value)
    
    def clear_buffer(self):
        """清空缓冲区"""
        for key in self.buffer:
            self.buffer[key] = []
        self._episode_lengths = []
    
    def _trim_replay_to_capacity(self) -> None:
        """超过 replay_buffer_size 时从缓冲区头部按整局删除。"""
        cap = self.replay_buffer_size
        if cap <= 0:
            return
        while len(self.buffer['state_exprs']) > cap and self._episode_lengths:
            n0 = self._episode_lengths.pop(0)
            if n0 <= 0:
                continue
            for key in self.buffer:
                self.buffer[key] = self.buffer[key][n0:]
    
    def _append_episode_transitions(self, transitions: List[Tuple]) -> None:
        """
        将一局的所有转移追加进 buffer，并触发按整局裁剪。
        transitions: (state_expr, action, reward, next_state_expr, done, log_prob, value)
        """
        if not transitions:
            return
        for t in transitions:
            self.store_transition(*t)
        self._episode_lengths.append(len(transitions))
        self._trim_replay_to_capacity()
    
    def _discarded_placeholder_out(
        self, trajectory_data: List[Dict], final_expr
    ) -> Dict:
        return {
            'discarded': True,
            'transitions': [],
            'total_reward': 0.0,
            'best_ic': 0.0,
            'best_icir': 0.0,
            'steps': len(trajectory_data),
            'final_expr': final_expr.to_formula() if final_expr is not None else "",
            'new_best': False,
        }
    
    def _finalize_placeholder_rollout(
        self,
        game_seed: int,
        trajectory_data: List[Dict],
        expressions: List,
        term_result: Dict,
        verbose: bool,
    ) -> Dict:
        """由已算好的终端 IC（term_result）构造 PPO 转移与统计（与单局收集后半段一致）。"""
        term_idx = len(expressions) - 1 if expressions else -1
        final_expr = expressions[term_idx] if term_idx >= 0 else None
        
        results = []
        for i in range(len(expressions)):
            if i < term_idx:
                results.append({
                    'ic': None,
                    'icir': None,
                    'formula': expressions[i].to_formula(),
                    'nan_ratio': 0.0,
                    'semantic_ok': True,
                })
            else:
                results.append(term_result)
        
        n_traj = len(trajectory_data)
        min_steps_for_terminal_reward = 2
        transitions: List[Tuple] = []
        total_reward = 0.0
        best_ic = 0.0
        best_info = {'icir': 0.0, 'new_best': False}
        
        for i, (traj, result) in enumerate(zip(trajectory_data, results)):
            is_terminal = (i == len(trajectory_data) - 1)
            
            if not is_terminal:
                reward = 0.0
                transitions.append((
                    traj['state_expr'], traj['action'], reward,
                    traj['next_state_expr'], False, traj['log_prob'], traj['value'],
                ))
                continue
            
            ic_mean = result.get('ic', 0.0)
            icir = result.get('icir', 0.0)
            semantic_ok = result.get('semantic_ok', True)
            terminal_expr = expressions[i]
            
            try:
                ic_f = float(ic_mean)
            except (TypeError, ValueError):
                ic_f = float("nan")
            if (
                semantic_ok
                and terminal_expr.is_complete()
                and math.isfinite(ic_f)
                and n_traj >= min_steps_for_terminal_reward
            ):
                reward = abs(ic_f)
            else:
                reward = 0.0
            
            transitions.append((
                traj['state_expr'], traj['action'], reward,
                traj['next_state_expr'], True, traj['log_prob'], traj['value'],
            ))
            total_reward += reward
            
            ic_report = ic_f if math.isfinite(ic_f) else 0.0
            best_ic = ic_report
            best_info = {
                'ic': ic_report,
                'icir': icir,
                'formula': result['formula'],
                'new_best': True,
            }
            
            if semantic_ok and math.isfinite(ic_f) and abs(ic_f) > 0.02:
                self.best_expressions.append((ic_f, result['formula'], icir, reward))
        
        self.best_expressions = sorted(
            self.best_expressions,
            key=lambda x: x[3] if len(x) > 3 else abs(x[0]),
            reverse=True,
        )[:100]
        
        if verbose:
            fe_str = final_expr.to_formula() if final_expr is not None else ""
            n_steps = len(trajectory_data)
            print(
                f"  IC={best_ic:.4f} total_R={total_reward:.4f} | [game seed={game_seed}] "
                f"终局 ({n_steps}步): {fe_str}"
            )
        
        return {
            'discarded': False,
            'transitions': transitions,
            'total_reward': total_reward,
            'best_ic': best_ic,
            'best_icir': best_info.get('icir', 0.0),
            'steps': len(trajectory_data),
            'final_expr': expressions[-1].to_formula() if expressions else "",
            'new_best': best_info.get('new_best', False),
        }
    
    def _collect_placeholder_games_batched(
        self,
        env,
        game_seeds: List[int],
        epsilon: float,
        n_workers: int,
        verbose: bool = True,
        min_steps: int = 0,
    ) -> List[Dict]:
        """
        多局并行 rollout：每个全局步对**仍在进行**的局拼 batch 做一次 actor_critic 前向。
        终局 IC 用一次 evaluate_batch 算完（与逐局多次 evaluate_batch 等价但 IPC 更少）。
        
        Args:
            min_steps: 完整表达式最少需要多少步；步数少于此时 discarded（不入 replay）。
        """
        from .expression import FactorExpression
        from .placeholder_mdp import (
            initial_partial_expression,
            expand_first_placeholder,
            should_truncate_episode,
            _valid_expansions_for_leftmost_slot,
        )
        B = len(game_seeds)
        if B == 0:
            return []
        sem_k_max = getattr(env, "sem_k_max", None)
        exprs = [
            initial_partial_expression(s, rng=random, sem_k_max=sem_k_max)
            for s in game_seeds
        ]
        step_cnt = [0] * B
        active = [True] * B
        trajectory_data: List[List[Dict]] = [[] for _ in range(B)]
        
        max_guard = (env.max_steps + 3) * B * 20
        guard = 0
        
        while any(active):
            guard += 1
            if guard > max_guard:
                raise RuntimeError("_collect_placeholder_games_batched: guard exceeded")
            
            for i in range(B):
                if active[i] and exprs[i].is_complete():
                    active[i] = False
            
            idx_act = [i for i in range(B) if active[i]]
            if not idx_act:
                break
            
            valid_info: Dict[int, Tuple] = {}
            for i in idx_act:
                state_snap = clone_expression(exprs[i])
                valid_node_types = _valid_expansions_for_leftmost_slot(
                    state_snap, sem_k_max=sem_k_max
                )
                if not valid_node_types:
                    active[i] = False
                    continue
                valid_indices = [self.action_list.index(nt) for nt in valid_node_types]
                vt = torch.tensor(valid_indices, dtype=torch.long, device=self.device)
                vt = torch.unique(vt, sorted=True)
                valid_info[i] = (state_snap, vt)
            
            idx_act = [i for i in idx_act if i in valid_info]
            if not idx_act:
                continue
            
            embs = torch.cat(
                [self.asr_encoder.forward_expr(valid_info[i][0]) for i in idx_act],
                dim=0,
            )
            with torch.no_grad():
                logits, value_t = self.actor_critic(embs)
            
            for j, i in enumerate(idx_act):
                state_snap, valid_tensor = valid_info[i]
                logits_vec = logits[j]
                vt = valid_tensor
                n_act = logits_vec.shape[0]
                vt = vt[(vt >= 0) & (vt < n_act)]
                if vt.numel() == 0:
                    active[i] = False
                    continue
                
                fill_val = torch.finfo(logits_vec.dtype).min / 4
                masked_logits = torch.full_like(logits_vec, fill_val)
                picked_src = torch.nan_to_num(
                    logits_vec[vt], nan=0.0, posinf=0.0, neginf=0.0
                )
                masked_logits[vt] = picked_src
                dist = torch.distributions.Categorical(logits=masked_logits)
                
                st = step_cnt[i]
                use_blend = float(epsilon) > 0.0 and (
                    not self.prior_dirichlet_root_only or st == 0
                )
                blend_eps = float(epsilon) if use_blend else 0.0
                if blend_eps > 0.0:
                    picked_idx = self._sample_global_action_dirichlet_on_valid(
                        logits_vec, vt, blend_eps
                    )
                else:
                    picked_idx = int(dist.sample().item())
                
                selected_node_type = self.action_list[picked_idx]
                new_expr, _a, _b = expand_first_placeholder(
                    state_snap,
                    selected_node_type,
                    env.max_depth,
                    random,
                    sem_k_max=sem_k_max,
                )
                log_prob = dist.log_prob(
                    torch.tensor(picked_idx, dtype=torch.long, device=self.device)
                ).item()
                value = float(value_t[j].item())
                
                step_cnt[i] = st + 1
                expr_copy = FactorExpression()
                expr_copy.from_prefix(new_expr.to_prefix())
                
                done_now = (
                    expr_copy.is_complete()
                    or should_truncate_episode(
                        expr_copy, step_cnt[i], env.max_steps, env.max_depth
                    )
                )
                
                trajectory_data[i].append({
                    'state_expr': state_snap,
                    'action': picked_idx,
                    'log_prob': log_prob,
                    'value': value,
                    'expression': expr_copy,
                    'next_state_expr': clone_expression(expr_copy),
                    'done': done_now,
                })
                exprs[i] = expr_copy
                if done_now:
                    active[i] = False
        
        outs: List[Optional[Dict]] = [None] * B
        pending_final: List[Tuple] = []
        
        for i in range(B):
            traj = trajectory_data[i]
            expr_list = [t['expression'] for t in traj]
            final_e = expr_list[-1] if expr_list else exprs[i]
            n_steps = len(traj)
            if not final_e.is_complete():
                outs[i] = self._discarded_placeholder_out(traj, final_e)
            elif not final_e.contains_operator():
                outs[i] = self._discarded_placeholder_out(traj, final_e)
            elif min_steps > 0 and n_steps < min_steps:
                # 强制最少步数：太短的完整式子也丢弃
                outs[i] = self._discarded_placeholder_out(traj, final_e)
            else:
                pending_final.append((i, traj, expr_list, game_seeds[i]))
        
        if pending_final:
            evaluator = self._get_ic_batch_evaluator(env, n_workers)
            finals = [t[2][-1] for t in pending_final]
            term_results = evaluator.evaluate_batch(finals)
            for (i, traj, expr_list, gs), tr in zip(pending_final, term_results):
                outs[i] = self._finalize_placeholder_rollout(
                    gs, traj, expr_list, tr, verbose
                )
        
        if B > 0:
            env.current_expr = clone_expression(exprs[-1])
            env.current_step = step_cnt[-1]
        
        return [outs[i] for i in range(B)]
    
    def _collect_placeholder_game(
        self,
        env,
        epsilon: float,
        game_seed: int,
        n_workers: int,
        verbose: bool = True,
        min_steps: int = 0,
    ) -> Dict:
        """
        单局自对弈（占位符 MDP）：内部走 ``_collect_placeholder_games_batched`` B=1。
        """
        return self._collect_placeholder_games_batched(
            env, [game_seed], epsilon, n_workers, verbose=verbose, min_steps=min_steps
        )[0]
    
    def _sample_global_action_dirichlet_on_valid(
        self,
        logits_vec: torch.Tensor,
        valid_tensor: torch.Tensor,
        blend_eps: float,
    ) -> int:
        """
        在合法动作子集上，对策略先验做与 MCTS 根类似的扰动：
        π' = (1-ε)·softmax(子 logits) + ε·Dirichlet(α,...,α)，再按 π' 采样，返回全局动作下标。
        """
        k = int(valid_tensor.numel())
        if k <= 0:
            raise ValueError("valid_tensor 为空")
        sub = logits_vec[valid_tensor].clone()
        sub = torch.nan_to_num(sub, nan=0.0, posinf=0.0, neginf=0.0)
        p = torch.softmax(sub, dim=0)
        be = float(blend_eps)
        if be > 0.0:
            alpha = max(self.prior_dirichlet_alpha, 1e-6)
            conc = torch.full((k,), alpha, device=logits_vec.device, dtype=p.dtype)
            eta = torch.distributions.Dirichlet(conc).sample()
            p_mix = (1.0 - be) * p + be * eta
            p_mix = p_mix / (p_mix.sum() + 1e-12)
        else:
            p_mix = p
        j = int(torch.distributions.Categorical(probs=p_mix).sample().item())
        return int(valid_tensor[j].item())
    
    def compute_gae(self, rewards, values, dones, next_values):
        """
        计算 GAE (Generalized Advantage Estimation)
        
        优势函数 A(s,a) = Q(s,a) - V(s)
        GAE 是一种更稳定的优势估计方法
        
        Args:
            rewards: 奖励序列
            values: 价值估计序列
            dones: 是否结束序列
            next_values: 下一状态价值
        
        Returns:
            advantages: 优势估计
            returns: 折扣回报（用于更新价值网络）
        """
        advantages = []
        gae = 0
        
        # 从后向前计算
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = next_values
            else:
                next_value = values[t + 1]
            
            # TD 误差: δ_t = r_t + γ*V(s_{t+1}) - V(s_t)
            delta = rewards[t] + self.gamma * next_value * (1 - dones[t]) - values[t]
            
            # GAE: A_t = δ_t + γ*λ*δ_{t+1} + (γ*λ)^2*δ_{t+2} + ...
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages.insert(0, gae)
        
        advantages = np.array(advantages)
        
        # 计算回报（用于价值网络目标）
        returns = advantages + np.array(values)
        
        return advantages, returns
    
    def _encode_expr_batch_indices(self, expr_list, idx_array) -> torch.Tensor:
        """将若干 ASR 表达式编码为 [B, asr_embed_dim]"""
        parts = [self.asr_encoder.forward_expr(expr_list[i]) for i in idx_array]
        return torch.cat(parts, dim=0)
    
    def update(self) -> Dict:
        """
        PPO 核心更新算法（状态为 ASR 表达式树，经 asr_encoder 得到定长向量）。
        应在 ``train_iteration`` / ``train_episode`` 等**收集完** replay 后调用；收集过程中不调用本方法。
        """
        if len(self.buffer['state_exprs']) == 0:
            return {}
        
        state_exprs = self.buffer['state_exprs']
        next_state_exprs = self.buffer['next_state_exprs']
        n = len(state_exprs)
        
        actions = np.array(self.buffer['actions'])
        rewards = np.array(self.buffer['rewards'])
        dones = np.array(self.buffer['dones'], dtype=np.float32)
        old_log_probs = np.array(self.buffer['old_log_probs'])
        values = np.array(self.buffer['values'])
        
        with torch.no_grad():
            next_embs = torch.cat(
                [self.asr_encoder.forward_expr(e) for e in next_state_exprs],
                dim=0,
            )
            next_values = self.actor_critic.forward_value_only(next_embs).cpu().numpy()
            final_next_value = float(next_values[-1]) if len(next_values) > 0 else 0.0
        
        advantages, returns = self.compute_gae(rewards, values, dones, final_next_value)
        
        actions_tensor = torch.LongTensor(actions).to(self.device)
        old_log_probs_tensor = torch.FloatTensor(old_log_probs).to(self.device)
        advantages_tensor = torch.FloatTensor(advantages).to(self.device)
        returns_tensor = torch.FloatTensor(returns).to(self.device)
        # 仅约束价值头拟合目标，减轻极端终端回报对 critic 梯度主导（GAE 仍用未裁剪的 advantages/上游 returns）
        if self.returns_clip_abs is not None:
            c = self.returns_clip_abs
            returns_tensor = torch.clamp(returns_tensor, -c, c)
        
        # 单样本时 torch.std(unbiased=True) 为 0/0 → nan，会把整网梯度打成 nan
        adv_std = advantages_tensor.std(unbiased=False)
        advantages_tensor = (advantages_tensor - advantages_tensor.mean()) / (adv_std + 1e-8)
        
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        update_count = 0
        
        all_params = (
            list(self.asr_encoder.parameters())
            + list(self.actor_critic.parameters())
        )
        
        for _epoch in range(self.ppo_epochs):
            indices = np.random.permutation(n)
            
            for start in range(0, n, self.batch_size):
                end = min(start + self.batch_size, n)
                if start >= end:
                    continue
                
                batch_idx = indices[start:end]
                bi = torch.as_tensor(batch_idx, dtype=torch.long, device=self.device)
                
                batch_states = self._encode_expr_batch_indices(state_exprs, batch_idx)
                batch_actions = actions_tensor[bi]
                batch_old_log_probs = old_log_probs_tensor[bi]
                batch_advantages = advantages_tensor[bi]
                batch_returns = returns_tensor[bi]
                
                logits, current_values = self.actor_critic(batch_states)
                dist = torch.distributions.Categorical(logits=logits)
                new_log_probs = dist.log_prob(batch_actions)
                entropy = dist.entropy().mean()
                
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean() - self.entropy_coef * entropy
                
                value_loss = self._value_criterion_mse(current_values, batch_returns)
                
                loss = policy_loss + self.value_coef * value_loss
                
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(all_params, 0.5)
                self.optimizer.step()
                
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.item()
                update_count += 1
        
        self.clear_buffer()
        
        if update_count > 0:
            return {
                'policy_loss': total_policy_loss / update_count,
                'value_loss': total_value_loss / update_count,
                'entropy': total_entropy / update_count
            }
        return {}
    
    def train_episode(self, env, partner_pool: List = None, epsilon: float = 0.1,
                       use_batch_eval: bool = True, n_workers: int = 15, episode: int = 0,
                       episodes: int = None) -> Dict:
        """
        训练一个 episode —— **仅**自对弈生成并把转移写入 replay buffer，**不**在此方法内调用 ``update()``；
        调用方需在收集结束后执行 ``agent.update()`` 做 PPO 更新。
        
        批量模式（use_batch_eval=True）：**占位符驱动 MDP**（对齐 AlphaCFG）
        — 初态与官方 alpha_env 一致：仅单根 **Q**；每步在最左 Q/J/num 上展开；
        episode 在 **无占位符（完整 α）** 时自然结束，并由 **max_steps / max_depth** 上限截断。
        
        新增：支持批量并行评估，可一次性用多进程计算终端 IC
        
        Args:
            env: FactorMiningEnv 环境
            partner_pool: 用于交叉的表达式池
            epsilon: 对「合法动作上的策略先验」的 Dirichlet 混合权重 ε（π'=(1-ε)π+ε·Dirichlet(α)）；
                若 prior_dirichlet_root_only=True 则仅第一步使用；为 0 时退化为纯 softmax 采样
            use_batch_eval: 是否使用批量并行评估
            n_workers: 并行进程数（默认15个，对应15个表达式）
            episode: 当前 episode 编号（用于滑动窗口）
            episodes: 总 episode 数（与 train 脚本兼容传入；批量模式下探索由 epsilon 调度）
        
        Returns:
            episode 统计信息
        """
        # 交叉用的伙伴列表（AlphaFactorPool 需转成 FactorExpression 列表）
        partner_list = partner_pool
        if partner_pool is not None and hasattr(partner_pool, 'expressions'):
            partner_list = partner_pool.expressions()
            if len(partner_list) == 0:
                partner_list = None

        env.reset()
        
        # ===== 批量评估模式：占位符驱动增量构建（论文式终止 + 步数/深度上限） =====
        if use_batch_eval:
            self.clear_buffer()
            out = self._collect_placeholder_game(
                env, epsilon, game_seed=episode, n_workers=n_workers, verbose=True
            )
            if out['discarded']:
                self.episode_rewards.append(0.0)
                self.episode_ics.append(0.0)
                return {
                    'total_reward': 0.0,
                    'best_ic': 0.0,
                    'best_icir': 0.0,
                    'steps': out.get('steps', 0),
                    'final_expr': out.get('final_expr', ''),
                    'new_best': False,
                    'discarded': True,
                }
            self._append_episode_transitions(out['transitions'])
            # 生成 α 与写入 replay 阶段不 update；由调用方在收集结束后调用 update()
            self.episode_rewards.append(out['total_reward'])
            self.episode_ics.append(out['best_ic'])
            result = {
                'total_reward': out['total_reward'],
                'best_ic': out['best_ic'],
                'best_icir': out['best_icir'],
                'steps': out['steps'],
                'final_expr': out['final_expr'],
                'new_best': out.get('new_best', False),
                'discarded': False,
            }
            return result
        
        # ===== 原始串行模式（保持向后兼容） =====
        self.clear_buffer()
        total_reward = 0
        best_ic = 0
        best_info = {}
        state_expr = env.current_expr
        serial_n = 0
        
        for step in range(env.max_steps):
            serial_n += 1
            state_snap = clone_expression(env.current_expr)
            action_idx, _node_name, log_prob, value = self.select_action(state_snap, epsilon)
            # 串行环境仍使用 mutate 式 step；action_idx 仅用于 PPO 策略梯度
            action_dict = {'type': 'mutate'}
            if partner_list and random.random() < 0.2:
                action_dict = {'type': 'crossover', 'partner': random.choice(partner_list)}
            
            next_expr, reward, done, info = env.step(action_dict)
            next_snap = clone_expression(env.current_expr)
            
            self.store_transition(
                state_snap, action_idx, reward,
                next_snap, done, log_prob, value
            )
            
            total_reward += reward
            
            if info.get('ic', 0) and abs(info['ic']) > abs(best_ic):
                best_ic = info['ic']
                best_info = info.copy()
                best_info['formula'] = next_expr.to_formula()
                best_info['reward'] = reward
            
            if done:
                break
            
            state_expr = next_expr
        
        # 串行模式：收集阶段不 update，由调用方在适当时机调用 update()
        
        self.episode_rewards.append(total_reward)
        self.episode_ics.append(best_ic)
        
        if abs(best_ic) > 0.02:
            self.best_expressions.append((
                best_ic,
                best_info.get('formula', ''),
                best_info.get('best_icir', 0),
                best_info.get('reward', 0)
            ))
            self.best_expressions = sorted(self.best_expressions, key=lambda x: x[3] if len(x) > 3 else abs(x[0]), reverse=True)[:100]
        
        result = {
            'total_reward': total_reward,
            'best_ic': best_ic,
            'best_icir': best_info.get('best_icir', 0),
            'steps': serial_n,
            'final_expr': state_expr.to_formula() if state_expr and state_expr.root else "",
            'new_best': best_info.get('new_best', False),
            'discarded': False,
        }
        
        return result
    
    def train_iteration(
        self,
        env,
        partner_pool: List = None,
        epsilon: float = 0.1,
        iteration: int = 0,
        num_collection_passes: int = 2,
        num_games: int = 50,
        min_games_for_update: int = 20,
        max_collect_rounds: int = 100,
        use_batch_eval: bool = True,
        n_workers: int = 15,
        verbose_games: bool = True,
        min_steps: int = 0,
    ) -> Dict:
        """
        AlphaCFG / run_pool 风格的一轮**数据收集**：
        反复执行「NUM 趟 × 每趟 num_games 局」直到**有效入 buffer 的局数** ≥
        ``min_games_for_update``（默认 20），或达到 ``max_collect_rounds`` 上限。

        本方法**不**调用 ``update()``；调用方应在 ``min_games_target_met`` 为真且 buffer 非空时
        再 ``update()``（见 ``train.py``）。
        
        Args:
            min_steps: 完整 α 至少需要多少步；少于此时 discarded（不入 replay），用于抑制短式剥削。
        """
        if not use_batch_eval:
            raise NotImplementedError("train_iteration 当前仅支持占位符批量 MDP（use_batch_eval=True）")
        
        env.reset()
        self.clear_buffer()
        
        games_ok = 0
        games_discarded = 0
        sum_reward = 0.0
        iter_best_ic = 0.0
        last_final_expr = ""
        last_steps = 0
        collect_round = 0
        # min_games_for_update<=0：仅跑一轮 NUM×num_games（与旧行为一致），有入 buffer 即可 update
        single_sweep_only = int(min_games_for_update) <= 0
        min_target = 1 if single_sweep_only else max(1, int(min_games_for_update))
        max_rounds = 1 if single_sweep_only else max(1, int(max_collect_rounds))
        
        while games_ok < min_target and collect_round < max_rounds:
            for inner in range(num_collection_passes):
                seeds = [
                    iteration * 10_000_000
                    + collect_round * 100_000
                    + inner * 10_000
                    + g
                    for g in range(num_games)
                ]
                batch_outs = self._collect_placeholder_games_batched(
                    env,
                    seeds,
                    epsilon,
                    n_workers=n_workers,
                    verbose=verbose_games,
                    min_steps=min_steps,
                )
                for out in batch_outs:
                    if out['discarded']:
                        games_discarded += 1
                        continue
                    self._append_episode_transitions(out['transitions'])
                    games_ok += 1
                    sum_reward += out['total_reward']
                    if abs(out['best_ic']) > abs(iter_best_ic):
                        iter_best_ic = out['best_ic']
                    last_final_expr = out['final_expr']
                    last_steps = out['steps']
                    if games_ok >= min_target:
                        break
                if games_ok >= min_target:
                    break
            collect_round += 1
        
        n_transitions = len(self.buffer['state_exprs'])
        min_games_target_met = games_ok >= min_target and games_ok > 0
        if n_transitions == 0:
            self.clear_buffer()
        
        self.episode_rewards.append(sum_reward / max(games_ok, 1))
        self.episode_ics.append(iter_best_ic)
        
        print(
            f"  [iteration {iteration + 1}] collect_rounds={collect_round}, "
            f"games_ok={games_ok}/{min_target}, discarded={games_discarded}, "
            f"transitions={n_transitions}, sum_reward={sum_reward:.4f}, best_ic={iter_best_ic:.4f}"
            + ("" if min_games_target_met else "  [未达有效局目标，本轮将跳过 PPO update]")
        )
        
        result = {
            'total_reward': sum_reward,
            'avg_reward_per_game': sum_reward / max(games_ok, 1),
            'best_ic': iter_best_ic,
            'best_icir': 0.0,
            'games_collected': games_ok,
            'games_discarded': games_discarded,
            'transitions_collected': n_transitions,
            'collect_rounds': collect_round,
            'min_games_for_update': min_target,
            'min_games_target_met': min_games_target_met,
            'steps': last_steps,
            'final_expr': last_final_expr,
            'new_best': False,
            'discarded': games_ok == 0,
        }
        return result
    
    def save(self, path: str):
        """保存模型"""
        torch.save({
            'asr_encoder_state_dict': self.asr_encoder.state_dict(),
            'actor_critic_state_dict': self.actor_critic.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'episode_rewards': self.episode_rewards,
            'best_expressions': self.best_expressions,
            'asr_embed_dim': self.asr_embed_dim,
        }, path)
    
    def load(self, path: str):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        if 'asr_encoder_state_dict' in checkpoint:
            self.asr_encoder.load_state_dict(checkpoint['asr_encoder_state_dict'])
        if 'actor_critic_state_dict' in checkpoint:
            self.actor_critic.load_state_dict(checkpoint['actor_critic_state_dict'])
        elif 'policy_state_dict' in checkpoint or 'value_state_dict' in checkpoint:
            import warnings
            warnings.warn(
                "Checkpoint 含独立的 policy/value 权重，与 SharedPolicyValueNet 不兼容，"
                "已跳过策略-价值网络加载（仅加载 ASR 等其它字段）。"
            )
        if 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        else:
            # 旧 checkpoint（33 维状态，无 ASR 编码器）
            pass
        self.episode_rewards = checkpoint.get('episode_rewards', [])
        self.best_expressions = checkpoint.get('best_expressions', [])
