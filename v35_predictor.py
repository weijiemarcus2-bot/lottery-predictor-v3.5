"""
彩票预测系统 v3.5 - 深度多头架构
Deep Multi-Head Lottery Predictor

核心升级：
1. 深度多头解耦架构（共享特征层 + 红球分支 + 蓝球分支）
2. 异常动力学与状态转换模型
3. 约束优化与蒙特卡洛模拟
4. PyTorch + Self-Attention + 集成学习

作者：Lottery AI Lab
版本：v3.5.0
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Dict, Tuple, Optional
from collections import Counter, deque
import math


# ============================================================================
# 第一部分：深度多头解耦架构
# ============================================================================

class SharedFeatureExtractor(nn.Module):
    """
    共享特征提取层
    使用 Self-Attention 捕捉全局依赖关系
    """
    
    def __init__(self, input_dim: int = 60, hidden_dim: int = 128, num_heads: int = 4):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        
        # 输入嵌入层
        self.input_embed = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        # Self-Attention 层（多头）
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=0.2,
            batch_first=True
        )
        
        # 前馈网络
        self.feed_forward = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(0.3)
        )
        
        # 层归一化
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, seq_len, input_dim)
        """
        # 嵌入
        embedded = self.input_embed(x)
        
        # Self-Attention
        attn_output, _ = self.attention(embedded, embedded, embedded)
        attn_output = self.norm1(embedded + attn_output)
        
        # 前馈网络
        ff_output = self.feed_forward(attn_output)
        output = self.norm2(attn_output + ff_output)
        
        return output


class RedBallBranch(nn.Module):
    """
    红球预测分支
    独立处理红球特征，输出红球概率分布
    """
    
    def __init__(self, input_dim: int = 128, red_max: int = 33, red_count: int = 6):
        super().__init__()
        self.red_max = red_max
        self.red_count = red_count
        
        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Dropout(0.3),
            
            nn.Linear(256, 128),
            nn.GELU(),
            nn.LayerNorm(128),
            nn.Dropout(0.3),
            
            nn.Linear(128, red_max),
            nn.Softmax(dim=-1)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, hidden_dim)
        return: (batch, red_max) 概率分布
        """
        return self.network(x)


class BlueBallBranch(nn.Module):
    """
    蓝球预测分支
    独立处理蓝球特征，输出蓝球概率分布
    """
    
    def __init__(self, input_dim: int = 128, blue_max: int = 16, blue_count: int = 1):
        super().__init__()
        self.blue_max = blue_max
        self.blue_count = blue_count
        
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.GELU(),
            nn.LayerNorm(64),
            nn.Dropout(0.3),
            
            nn.Linear(64, 32),
            nn.GELU(),
            nn.LayerNorm(32),
            nn.Dropout(0.2),
            
            nn.Linear(32, blue_max),
            nn.Softmax(dim=-1)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, hidden_dim)
        return: (batch, blue_max) 概率分布
        """
        return self.network(x)


class MultiHeadLotteryPredictor(nn.Module):
    """
    深度多头彩票预测器（核心模型）
    
    架构：
    输入 → 共享特征提取层 (Self-Attention) → 特征解耦
                              ↓
                    ┌─────────┴─────────┐
                    ↓                   ↓
              红球分支              蓝球分支
                    ↓                   ↓
              红球概率              蓝球概率
    """
    
    def __init__(self, lottery_type: str = 'ssq'):
        super().__init__()
        self.lottery_type = lottery_type
        
        # 配置参数
        if lottery_type == 'dlt':  # 大乐透
            self.red_max = 35
            self.red_count = 5
            self.blue_max = 12
            self.blue_count = 2
        else:  # 双色球
            self.red_max = 33
            self.red_count = 6
            self.blue_max = 16
            self.blue_count = 1
        
        # 共享特征提取层
        # input_dim = red_count (每期红球数量)
        self.shared_extractor = SharedFeatureExtractor(
            input_dim=self.red_count,
            hidden_dim=128,
            num_heads=4
        )
        
        # 红球分支
        self.red_branch = RedBallBranch(
            input_dim=128,
            red_max=self.red_max,
            red_count=self.red_count
        )
        
        # 蓝球分支
        self.blue_branch = BlueBallBranch(
            input_dim=128,
            blue_max=self.blue_max,
            blue_count=self.blue_count
        )
        
        # 初始化权重
        self._init_weights()
        
    def _init_weights(self):
        """Xavier 初始化"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: (batch, seq_len, input_dim) 历史序列
        return: (red_probs, blue_probs)
        """
        # 共享特征提取
        features = self.shared_extractor(x)
        
        # 全局池化（取最后一个时间步或平均）
        global_features = features[:, -1, :]  # (batch, 128)
        
        # 分支预测
        red_probs = self.red_branch(global_features)
        blue_probs = self.blue_branch(global_features)
        
        return red_probs, blue_probs
    
    def joint_loss(self, red_probs: torch.Tensor, blue_probs: torch.Tensor,
                   red_targets: torch.Tensor, blue_targets: torch.Tensor,
                   alpha: float = 0.7, beta: float = 0.3) -> torch.Tensor:
        """
        联合损失函数
        L = α * L_red + β * L_blue
        
        红球使用多标签二元交叉熵（因为要选多个不重复号码）
        蓝球使用交叉熵损失
        """
        # 红球损失（多标签）
        red_loss = F.binary_cross_entropy(red_probs, red_targets, reduction='mean')
        
        # 蓝球损失（单标签或多标签）
        if self.blue_count == 1:
            blue_loss = F.cross_entropy(blue_probs, blue_targets.argmax(dim=-1))
        else:
            blue_loss = F.binary_cross_entropy(blue_probs, blue_targets, reduction='mean')
        
        # 联合损失
        total_loss = alpha * red_loss + beta * blue_loss
        
        return total_loss


# ============================================================================
# 第二部分：异常动力学与状态转换模型
# ============================================================================

class AnomalyDynamicsAnalyzer:
    """
    异常动力学分析器
    
    功能：
    1. 组合熵值计算
    2. 均值回归触发器
    3. 状态标签分类
    """
    
    def __init__(self, lottery_type: str = 'ssq', window_size: int = 20):
        self.lottery_type = lottery_type
        self.window_size = window_size
        
        if lottery_type == 'dlt':
            self.red_max = 35
            self.red_count = 5
            self.blue_max = 12
        else:
            self.red_max = 33
            self.red_count = 6
            self.blue_max = 16
        
        self.history = deque(maxlen=100)
        self.entropy_history = deque(maxlen=window_size)
        self.state_labels = []
        
    def add_draw(self, red_balls: List[int], blue_balls: List[int]):
        """添加一期开奖数据"""
        self.history.append({
            'red_balls': sorted(red_balls),
            'blue_balls': sorted(blue_balls),
            'sum': sum(red_balls),
            'span': max(red_balls) - min(red_balls),
            'odd_ratio': sum(1 for n in red_balls if n % 2 == 1) / len(red_balls)
        })
        
        if len(self.history) >= self.window_size:
            self._update_state()
    
    def _calculate_combination_entropy(self, balls: List[int], total: int) -> float:
        """
        计算组合熵值
        衡量号码分布的均匀程度
        """
        if len(balls) == 0:
            return 0.0
        
        # 归一化位置
        positions = np.array(balls) / total
        
        # 计算相邻间隔
        gaps = np.diff(np.concatenate([[0], positions, [1]]))
        
        # 熵值计算
        probs = gaps / gaps.sum()
        entropy = -np.sum(probs * np.log2(probs + 1e-10))
        
        return entropy
    
    def _calculate_mean_reversion_trigger(self) -> Dict:
        """
        均值回归触发器
        检测哪些指标偏离均值过大，可能回归
        """
        if len(self.history) < self.window_size:
            return {'triggered': False, 'signals': []}
        
        signals = []
        
        # 和值均值回归
        sums = [h['sum'] for h in self.history]
        sum_mean = np.mean(sums)
        sum_std = np.std(sums)
        current_sum = sums[-1]
        z_score_sum = (current_sum - sum_mean) / (sum_std + 1e-10)
        
        if abs(z_score_sum) > 2.0:
            signals.append({
                'type': 'sum_reversion',
                'z_score': z_score_sum,
                'direction': 'down' if z_score_sum > 0 else 'up'
            })
        
        # 跨度均值回归
        spans = [h['span'] for h in self.history]
        span_mean = np.mean(spans)
        span_std = np.std(spans)
        current_span = spans[-1]
        z_score_span = (current_span - span_mean) / (span_std + 1e-10)
        
        if abs(z_score_span) > 2.0:
            signals.append({
                'type': 'span_reversion',
                'z_score': z_score_span,
                'direction': 'down' if z_score_span > 0 else 'up'
            })
        
        # 奇偶比均值回归
        odd_ratios = [h['odd_ratio'] for h in self.history]
        odd_mean = np.mean(odd_ratios)
        odd_std = np.std(odd_ratios)
        current_odd = odd_ratios[-1]
        z_score_odd = (current_odd - odd_mean) / (odd_std + 1e-10)
        
        if abs(z_score_odd) > 2.0:
            signals.append({
                'type': 'odd_even_reversion',
                'z_score': z_score_odd,
                'direction': 'down' if z_score_odd > 0 else 'up'
            })
        
        return {
            'triggered': len(signals) > 0,
            'signals': signals
        }
    
    def _update_state(self):
        """更新状态标签"""
        if len(self.history) < self.window_size:
            return
        
        # 计算当前熵值
        recent_reds = []
        for h in list(self.history)[-5:]:
            recent_reds.extend(h['red_balls'])
        
        current_entropy = self._calculate_combination_entropy(
            list(set(recent_reds)), 
            self.red_max
        )
        self.entropy_history.append(current_entropy)
        
        # 状态分类
        entropy_mean = np.mean(self.entropy_history)
        entropy_std = np.std(self.entropy_history)
        
        if current_entropy > entropy_mean + entropy_std:
            state = 'high_entropy'  # 高熵状态（号码分散）
        elif current_entropy < entropy_mean - entropy_std:
            state = 'low_entropy'   # 低熵状态（号码集中）
        else:
            state = 'normal'        # 正常状态
        
        self.state_labels.append(state)
    
    def get_current_state(self) -> Dict:
        """获取当前状态分析结果"""
        if len(self.history) < self.window_size:
            return {'state': 'insufficient_data'}
        
        reversion = self._calculate_mean_reversion_trigger()
        
        current_state = self.state_labels[-1] if self.state_labels else 'unknown'
        current_entropy = self.entropy_history[-1] if self.entropy_history else 0.0
        
        return {
            'state': current_state,
            'entropy': current_entropy,
            'mean_reversion': reversion,
            'recent_states': Counter(self.state_labels[-20:]) if self.state_labels else {}
        }
    
    def get_state_adjustment(self) -> Dict:
        """
        根据状态获取预测调整建议
        """
        state_info = self.get_current_state()
        adjustments = {}
        
        if state_info['state'] == 'high_entropy':
            # 高熵状态：预测更分散的号码
            adjustments['diversity'] = 1.2
            adjustments['clustering_penalty'] = 1.5
        elif state_info['state'] == 'low_entropy':
            # 低熵状态：预测更集中的号码
            adjustments['diversity'] = 0.8
            adjustments['clustering_penalty'] = 0.7
        
        if state_info['mean_reversion']['triggered']:
            adjustments['reversion_signals'] = state_info['mean_reversion']['signals']
        
        return adjustments


# ============================================================================
# 第三部分：约束优化与蒙特卡洛模拟
# ============================================================================

class ConstraintOptimizer:
    """
    约束优化器
    
    动态约束过滤规则：
    1. 和值范围约束
    2. 跨度约束
    3. 奇偶比约束
    4. 连号约束
    5. 重复号约束
    """
    
    def __init__(self, lottery_type: str = 'ssq'):
        self.lottery_type = lottery_type
        
        if lottery_type == 'dlt':
            self.red_max = 35
            self.red_count = 5
            self.expected_sum_min = 50
            self.expected_sum_max = 130
            self.expected_span_min = 15
            self.expected_span_max = 32
        else:
            self.red_max = 33
            self.red_count = 6
            self.expected_sum_min = 70
            self.expected_sum_max = 140
            self.expected_span_min = 18
            self.expected_span_max = 30
        
        # 初始化学习到的约束（默认使用预期值）
        self.learned_sum_min = self.expected_sum_min
        self.learned_sum_max = self.expected_sum_max
        self.learned_span_min = self.expected_span_min
        self.learned_span_max = self.expected_span_max
        
        self.history = []
    
    def load_history(self, history: List[Dict]):
        """加载历史数据以学习约束分布"""
        self.history = history
        self._learn_constraints()
    
    def _learn_constraints(self):
        """从历史数据学习约束分布"""
        if len(self.history) < 20:
            return
        
        sums = [sum(h['red_balls']) for h in self.history]
        spans = [max(h['red_balls']) - min(h['red_balls']) for h in self.history]
        
        # 动态调整约束范围（基于历史分布）
        self.learned_sum_min = np.percentile(sums, 10)
        self.learned_sum_max = np.percentile(sums, 90)
        self.learned_span_min = np.percentile(spans, 10)
        self.learned_span_max = np.percentile(spans, 90)
    
    def check_constraints(self, red_balls: List[int]) -> Tuple[bool, Dict]:
        """
        检查号码组合是否满足约束
        return: (是否满足，约束详情)
        """
        red_balls = sorted(red_balls)
        
        if len(red_balls) != self.red_count:
            return False, {'error': '号码数量不正确'}
        
        # 检查范围
        if any(n < 1 or n > self.red_max for n in red_balls):
            return False, {'error': '号码超出范围'}
        
        # 检查和值
        ball_sum = sum(red_balls)
        sum_ok = self.learned_sum_min <= ball_sum <= self.learned_sum_max
        
        # 检查跨度
        span = max(red_balls) - min(red_balls)
        span_ok = self.learned_span_min <= span <= self.learned_span_max
        
        # 检查奇偶比
        odd_count = sum(1 for n in red_balls if n % 2 == 1)
        even_count = self.red_count - odd_count
        odd_ratio = odd_count / self.red_count
        ratio_ok = 0.3 <= odd_ratio <= 0.7  # 避免极端奇偶比
        
        # 检查连号（最多 2 组连号）
        consecutive_groups = 0
        for i in range(len(red_balls) - 1):
            if red_balls[i+1] - red_balls[i] == 1:
                consecutive_groups += 1
        consecutive_ok = consecutive_groups <= 2
        
        constraints = {
            'sum': {'value': ball_sum, 'ok': sum_ok, 'range': (self.learned_sum_min, self.learned_sum_max)},
            'span': {'value': span, 'ok': span_ok, 'range': (self.learned_span_min, self.learned_span_max)},
            'odd_ratio': {'value': odd_ratio, 'ok': ratio_ok, 'range': (0.3, 0.7)},
            'consecutive': {'value': consecutive_groups, 'ok': consecutive_ok, 'max': 2}
        }
        
        all_ok = sum_ok and span_ok and ratio_ok and consecutive_ok
        
        return all_ok, constraints
    
    def filter_predictions(self, predictions: List[Dict], max_count: int = 10) -> List[Dict]:
        """
        过滤预测结果，只保留满足约束的组合
        """
        valid_predictions = []
        
        for pred in predictions:
            is_valid, _ = self.check_constraints(pred['red_balls'])
            if is_valid:
                valid_predictions.append(pred)
                if len(valid_predictions) >= max_count:
                    break
        
        return valid_predictions


class MonteCarloSimulator:
    """
    蒙特卡洛模拟器
    
    大数模拟生成：
    1. 基于概率分布采样
    2. 多次模拟生成候选组合
    3. 筛选最优组合
    """
    
    def __init__(self, lottery_type: str = 'ssq'):
        self.lottery_type = lottery_type
        
        if lottery_type == 'dlt':
            self.red_max = 35
            self.red_count = 5
            self.blue_max = 12
            self.blue_count = 2
        else:
            self.red_max = 33
            self.red_count = 6
            self.blue_max = 16
            self.blue_count = 1
        
        self.constraint_optimizer = ConstraintOptimizer(lottery_type)
    
    def simulate(self, red_probs: np.ndarray, blue_probs: np.ndarray,
                 num_simulations: int = 10000) -> List[Dict]:
        """
        蒙特卡洛模拟生成号码
        
        Args:
            red_probs: 红球概率分布 (red_max,)
            blue_probs: 蓝球概率分布 (blue_max,)
            num_simulations: 模拟次数
        
        Returns:
            生成的号码组合列表
        """
        candidates = []
        
        for _ in range(num_simulations):
            # 红球采样（不重复）
            red_balls = self._sample_without_replacement(red_probs, self.red_count)
            
            # 蓝球采样
            blue_balls = self._sample_without_replacement(blue_probs, self.blue_count)
            
            candidates.append({
                'red_balls': sorted(red_balls),
                'blue_balls': sorted(blue_balls),
                'probability': self._calculate_combination_probability(red_probs, blue_probs, red_balls, blue_balls)
            })
        
        return candidates
    
    def _sample_without_replacement(self, probs: np.ndarray, count: int) -> List[int]:
        """无放回采样"""
        nums = list(range(1, len(probs) + 1))
        chosen = []
        
        probs_copy = probs.copy()
        
        for _ in range(count):
            # 归一化
            probs_copy = probs_copy / probs_copy.sum()
            
            # 采样
            idx = np.random.choice(len(probs_copy), p=probs_copy)
            chosen.append(nums[idx])
            
            # 移除已选号码
            probs_copy[idx] = 0
        
        return chosen
    
    def _calculate_combination_probability(self, red_probs: np.ndarray, blue_probs: np.ndarray,
                                           red_balls: List[int], blue_balls: List[int]) -> float:
        """计算组合的联合概率"""
        red_prob = np.prod([red_probs[n-1] for n in red_balls])
        blue_prob = np.prod([blue_probs[n-1] for n in blue_balls])
        return red_prob * blue_prob
    
    def generate_optimal(self, red_probs: np.ndarray, blue_probs: np.ndarray,
                         num_results: int = 5, num_simulations: int = 10000) -> List[Dict]:
        """
        生成最优预测结果
        
        流程：
        1. 蒙特卡洛模拟生成大量候选
        2. 约束过滤
        3. 按概率排序
        4. 多样性选择
        """
        # 模拟
        candidates = self.simulate(red_probs, blue_probs, num_simulations)
        
        # 约束过滤
        valid_candidates = []
        for cand in candidates:
            is_valid, _ = self.constraint_optimizer.check_constraints(cand['red_balls'])
            if is_valid:
                valid_candidates.append(cand)
        
        # 按概率排序
        valid_candidates.sort(key=lambda x: x['probability'], reverse=True)
        
        # 多样性选择（避免过于相似）
        selected = self._diversity_selection(valid_candidates, num_results)
        
        return selected
    
    def _diversity_selection(self, candidates: List[Dict], num_results: int) -> List[Dict]:
        """多样性选择算法"""
        if len(candidates) == 0:
            return []
        
        selected = [candidates[0]]
        
        for cand in candidates[1:]:
            if len(selected) >= num_results:
                break
            
            # 检查与已选组合的相似度
            min_similarity = max(
                self._calculate_similarity(cand['red_balls'], s['red_balls'])
                for s in selected
            )
            
            # 相似度低于阈值则选择
            if min_similarity < 0.5:  # 最多 3 个相同号码
                selected.append(cand)
        
        # 如果不够，补充高概率组合
        while len(selected) < num_results and len(selected) < len(candidates):
            selected.append(candidates[len(selected)])
        
        return selected
    
    def _calculate_similarity(self, balls1: List[int], balls2: List[int]) -> float:
        """计算两组号码的相似度（重叠率）"""
        intersection = len(set(balls1) & set(balls2))
        return intersection / max(len(balls1), len(balls2))


# ============================================================================
# 第四部分：集成学习预测器
# ============================================================================

class EnsemblePredictor:
    """
    集成学习预测器
    
    组合多个模型的预测结果：
    1. 深度多头模型
    2. 传统 ML 模型
    3. 统计模型
    """
    
    def __init__(self, lottery_type: str = 'ssq', device: str = 'cpu'):
        self.lottery_type = lottery_type
        self.device = device
        self.models = []
        self.weights = []
        
    def add_model(self, model, weight: float = 1.0):
        """添加模型到集成"""
        self.models.append(model)
        self.weights.append(weight)
    
    def predict_ensemble(self, num_results: int = 5) -> List[Dict]:
        """集成预测"""
        if not self.models:
            return []
        
        # 收集所有模型的预测
        all_predictions = []
        
        for model, weight in zip(self.models, self.weights):
            preds = model.predict(num_results * 2)  # 每个模型多预测一些
            for pred in preds:
                pred['model_weight'] = weight
            all_predictions.extend(preds)
        
        # 加权投票选择最终结果
        return self._weighted_selection(all_predictions, num_results)
    
    def _weighted_selection(self, predictions: List[Dict], num_results: int) -> List[Dict]:
        """加权选择最终结果"""
        # 按权重和概率排序
        predictions.sort(key=lambda x: x.get('probability', 0) * x.get('model_weight', 1), reverse=True)
        
        # 多样性选择
        selected = []
        for pred in predictions:
            if len(selected) >= num_results:
                break
            
            # 检查重复
            is_duplicate = any(
                pred['red_balls'] == s['red_balls'] and pred['blue_balls'] == s['blue_balls']
                for s in selected
            )
            
            if not is_duplicate:
                selected.append(pred)
        
        return selected


# ============================================================================
# 第五部分：完整预测系统
# ============================================================================

class LotteryPredictorV35:
    """
    彩票预测系统 v3.5 完整版本
    
    整合所有模块：
    - 深度多头模型
    - 异常动力学分析
    - 约束优化
    - 蒙特卡洛模拟
    - 集成学习
    """
    
    def __init__(self, lottery_type: str = 'ssq', device: str = 'cpu'):
        self.lottery_type = lottery_type
        self.device = device
        
        # 初始化各模块
        self.deep_model = MultiHeadLotteryPredictor(lottery_type).to(device)
        self.anomaly_analyzer = AnomalyDynamicsAnalyzer(lottery_type)
        self.constraint_optimizer = ConstraintOptimizer(lottery_type)
        self.mc_simulator = MonteCarloSimulator(lottery_type)
        
        # 历史数据
        self.history = []
        
        # 配置
        if lottery_type == 'dlt':
            self.red_max = 35
            self.red_count = 5
            self.blue_max = 12
            self.blue_count = 2
        else:
            self.red_max = 33
            self.red_count = 6
            self.blue_max = 16
            self.blue_count = 1
    
    def load_history(self, history: List[Dict]):
        """加载历史数据"""
        self.history = history
        
        # 更新异常分析器
        for draw in history:
            self.anomaly_analyzer.add_draw(draw['red_balls'], draw.get('blue_balls', []))
        
        # 更新约束优化器
        self.constraint_optimizer.load_history(history)
    
    def train(self, epochs: int = 100, batch_size: int = 32, learning_rate: float = 0.001):
        """训练深度模型"""
        if len(self.history) < 30:
            print("数据不足，跳过训练")
            return
        
        # 准备训练数据
        X, y_red, y_blue = self._prepare_training_data()
        
        if len(X) < 20:
            print("有效训练数据不足")
            return
        
        # 转换为 Tensor
        X_tensor = torch.FloatTensor(X).to(self.device)
        y_red_tensor = torch.FloatTensor(y_red).to(self.device)
        y_blue_tensor = torch.FloatTensor(y_blue).to(self.device)
        
        # 优化器
        optimizer = torch.optim.Adam(self.deep_model.parameters(), lr=learning_rate)
        
        # 训练循环
        self.deep_model.train()
        for epoch in range(epochs):
            optimizer.zero_grad()
            
            # 前向传播
            red_probs, blue_probs = self.deep_model(X_tensor)
            
            # 计算损失
            loss = self.deep_model.joint_loss(red_probs, blue_probs, y_red_tensor, y_blue_tensor)
            
            # 反向传播
            loss.backward()
            optimizer.step()
            
            if (epoch + 1) % 20 == 0:
                print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")
    
    def _prepare_training_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """准备训练数据"""
        seq_length = 10
        
        X, y_red, y_blue = [], [], []
        
        for i in range(seq_length, len(self.history)):
            # 输入：前 seq_length 期，每期 red_count 个球
            # Shape: (seq_length, red_count)
            seq = []
            for j in range(i - seq_length, i):
                balls = self.history[j]['red_balls']
                # 归一化到 [0, 1]
                seq.append([b / self.red_max for b in balls])
            
            X.append(seq)
            
            # 红球标签（multi-label）
            red_label = np.zeros(self.red_max)
            for ball in self.history[i]['red_balls']:
                red_label[ball - 1] = 1
            y_red.append(red_label)
            
            # 蓝球标签
            blue_label = np.zeros(self.blue_max)
            for ball in self.history[i].get('blue_balls', []):
                blue_label[ball - 1] = 1
            y_blue.append(blue_label)
        
        # X shape: (samples, seq_length, red_count)
        return np.array(X), np.array(y_red), np.array(y_blue)
    
    def predict(self, num_results: int = 5, use_mc: bool = True) -> List[Dict]:
        """
        生成预测
        
        Args:
            num_results: 生成注数
            use_mc: 是否使用蒙特卡洛模拟
        
        Returns:
            预测结果列表
        """
        if len(self.history) < 20:
            return self._random_predict(num_results)
        
        # 获取状态调整
        state_adjustment = self.anomaly_analyzer.get_state_adjustment()
        
        # 深度模型预测
        self.deep_model.eval()
        with torch.no_grad():
            # 准备输入（最后 seq_length 期）
            seq_length = 10
            recent = self.history[-seq_length:]
            seq = []
            for draw in recent:
                seq.append([b / self.red_max for b in draw['red_balls']])
            
            # Shape: (1, seq_length, red_count)
            X = torch.FloatTensor(seq).unsqueeze(0).to(self.device)
            
            red_probs, blue_probs = self.deep_model(X)
            red_probs = red_probs.cpu().numpy()[0]
            blue_probs = blue_probs.cpu().numpy()[0]
        
        if use_mc:
            # 蒙特卡洛模拟生成
            predictions = self.mc_simulator.generate_optimal(
                red_probs, blue_probs,
                num_results=num_results,
                num_simulations=10000
            )
        else:
            # 直接采样
            predictions = self._sample_from_probs(red_probs, blue_probs, num_results)
        
        # 应用状态调整
        predictions = self._apply_state_adjustment(predictions, state_adjustment)
        
        return predictions
    
    def _sample_from_probs(self, red_probs: np.ndarray, blue_probs: np.ndarray, 
                           num_results: int) -> List[Dict]:
        """从概率分布采样"""
        predictions = []
        
        for _ in range(num_results):
            red_balls = self.mc_simulator._sample_without_replacement(red_probs, self.red_count)
            blue_balls = self.mc_simulator._sample_without_replacement(blue_probs, self.blue_count)
            
            predictions.append({
                'red_balls': sorted(red_balls),
                'blue_balls': sorted(blue_balls)
            })
        
        return predictions
    
    def _apply_state_adjustment(self, predictions: List[Dict], adjustment: Dict) -> List[Dict]:
        """应用状态调整"""
        # 这里可以根据状态调整预测
        # 例如：高熵状态时增加多样性
        return predictions
    
    def _random_predict(self, num_results: int) -> List[Dict]:
        """随机预测（数据不足时）"""
        predictions = []
        
        for _ in range(num_results):
            red_balls = sorted(np.random.choice(
                range(1, self.red_max + 1),
                size=self.red_count,
                replace=False
            ).tolist())
            
            blue_balls = sorted(np.random.choice(
                range(1, self.blue_max + 1),
                size=self.blue_count,
                replace=False
            ).tolist())
            
            predictions.append({
                'red_balls': red_balls,
                'blue_balls': blue_balls
            })
        
        return predictions
    
    def get_analysis(self) -> Dict:
        """获取综合分析"""
        return {
            'state_analysis': self.anomaly_analyzer.get_current_state(),
            'constraint_info': {
                'sum_range': (self.constraint_optimizer.learned_sum_min, 
                             self.constraint_optimizer.learned_sum_max),
                'span_range': (self.constraint_optimizer.learned_span_min,
                              self.constraint_optimizer.learned_span_max)
            },
            'data_size': len(self.history)
        }


# ============================================================================
# 工具函数
# ============================================================================

def create_predictor_v35(lottery_type: str = 'ssq', device: str = 'cpu') -> LotteryPredictorV35:
    """创建 v3.5 预测器"""
    return LotteryPredictorV35(lottery_type=lottery_type, device=device)


if __name__ == '__main__':
    # 测试
    print("彩票预测系统 v3.5 - 深度多头架构")
    print("=" * 50)
    
    # 创建预测器
    predictor = create_predictor_v35('ssq')
    
    # 生成测试数据
    np.random.seed(42)
    test_history = []
    for i in range(50):
        red_balls = sorted(np.random.choice(range(1, 34), size=6, replace=False).tolist())
        blue_balls = [np.random.randint(1, 17)]
        test_history.append({
            'red_balls': red_balls,
            'blue_balls': blue_balls
        })
    
    # 加载数据
    predictor.load_history(test_history)
    print(f"已加载 {len(test_history)} 期历史数据")
    
    # 训练
    print("\n开始训练...")
    predictor.train(epochs=50, batch_size=16)
    
    # 预测
    print("\n生成预测...")
    predictions = predictor.predict(num_results=5)
    
    for i, pred in enumerate(predictions):
        red_str = ' '.join(f"{n:02d}" for n in pred['red_balls'])
        blue_str = ' '.join(f"{n:02d}" for n in pred['blue_balls'])
        print(f"第 {i+1:02d} 注：红球 {red_str}  蓝球 {blue_str}")
    
    # 分析
    print("\n状态分析:")
    analysis = predictor.get_analysis()
    print(f"当前状态：{analysis['state_analysis']['state']}")
    print(f"和值范围：{analysis['constraint_info']['sum_range']}")
