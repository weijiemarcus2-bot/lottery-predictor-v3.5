"""
彩票预测 - 机器学习版本
使用时序分析和概率模型进行预测
"""

import numpy as np
from collections import Counter
from datetime import datetime
from typing import List, Dict, Tuple


class MLPredictor:
    """机器学习彩票预测器"""
    
    def __init__(self, red_count: int = 6, red_max: int = 33, blue_count: int = 1, blue_max: int = 16):
        self.history = []
        self.red_models = {}
        self.blue_model = None
        self.red_count = red_count      # 红球数量（双色球 6，大乐透 5）
        self.red_max = red_max          # 红球最大值（双色球 33，大乐透 35）
        self.blue_count = blue_count    # 蓝球数量（双色球 1，大乐透 2）
        self.blue_max = blue_max        # 蓝球最大值（双色球 16，大乐透 12）
        
    def load_data(self, history: List[Dict]):
        """加载历史数据"""
        self.history = history
        self._train_models()
        
    def _train_models(self):
        """训练模型（轻量级，无需外部库）"""
        if len(self.history) < 10:
            return
            
        # 提取特征
        red_data = []
        blue_data = []
        
        for draw in self.history:
            red_data.extend(draw['red_balls'])
            if draw.get('blue_balls'):
                blue_data.extend(draw['blue_balls'])
        
        # 1. 频率分析
        self.red_freq = Counter(red_data)
        self.blue_freq = Counter(blue_data) if blue_data else {}
        
        # 2. 遗漏分析
        self.red_missing = self._calculate_missing(red_data)
        
        # 3. 趋势分析（简单移动平均）
        self.red_trend = self._calculate_trend()
        
        # 4. 冷热号分析
        self._analyze_hot_cold()
        
    def _calculate_missing(self, data: List[int]) -> Dict[int, int]:
        """计算遗漏值"""
        missing = {}
        for num in range(1, self.red_max + 1):
            count = 0
            for ball in reversed(data):
                if ball == num:
                    break
                count += 1
            missing[num] = count
        return missing
    
    def _calculate_trend(self) -> Dict[int, float]:
        """计算趋势（最近 10 期 vs 更早）"""
        if len(self.history) < 20:
            return {}
            
        recent = self.history[-10:]
        older = self.history[-20:-10]
        
        recent_freq = Counter()
        older_freq = Counter()
        
        for draw in recent:
            recent_freq.update(draw['red_balls'])
        for draw in older:
            older_freq.update(draw['red_balls'])
        
        trend = {}
        for num in range(1, 34):
            recent_rate = recent_freq.get(num, 0) / 10
            older_rate = older_freq.get(num, 0) / 10
            trend[num] = recent_rate - older_rate  # 正数表示上升
            
        return trend
    
    def _analyze_hot_cold(self):
        """冷热号分析"""
        if not self.red_freq:
            self.hot_nums = []
            self.cold_nums = []
            return
            
        # 热号：频率前 30%
        sorted_by_freq = sorted(self.red_freq.items(), key=lambda x: x[1], reverse=True)
        threshold = len(sorted_by_freq) // 3
        
        self.hot_nums = [num for num, _ in sorted_by_freq[:threshold]]
        self.cold_nums = [num for num, _ in sorted_by_freq[-threshold:]]
        
    def _calculate_score(self, num: int) -> float:
        """综合评分（核心算法）"""
        score = 0.0
        
        # 1. 频率分（权重 0.3）
        if self.red_freq:
            max_freq = max(self.red_freq.values()) if self.red_freq else 1
            freq = self.red_freq.get(num, 0)
            score += 0.3 * (freq / max_freq) * 10
        
        # 2. 遗漏分（权重 0.2）- 遗漏适中的号码更有价值
        if num in self.red_missing:
            missing = self.red_missing[num]
            # 遗漏 5-15 期得分最高
            optimal_missing = self.red_count * 2  # 根据彩种调整
            if optimal_missing - 3 <= missing <= optimal_missing + 7:
                score += 0.2 * 10
            elif missing < optimal_missing - 3:
                score += 0.2 * (missing / optimal_missing) * 10
            else:
                score += 0.2 * max(0, 10 - (missing - optimal_missing - 7) / 10)
        
        # 3. 趋势分（权重 0.3）
        if num in self.red_trend:
            trend = self.red_trend[num]
            score += 0.3 * max(0, trend * 20)  # 上升趋势加分
        
        # 4. 冷热号分（权重 0.2）
        if num in self.hot_nums:
            score += 0.2 * 8  # 热号加分
        if num in self.cold_nums:
            score += 0.2 * 5  # 冷号少量加分（博冷）
        
        return score
    
    def predict(self, num_predictions: int = 1) -> List[Dict]:
        """生成预测"""
        if len(self.history) < 10:
            # 数据不足，返回随机
            return [self._random_predict() for _ in range(num_predictions)]
        
        predictions = []
        
        for _ in range(num_predictions):
            # 计算所有号码的评分
            scores = {num: self._calculate_score(num) for num in range(1, self.red_max + 1)}
            
            # 按评分排序
            sorted_nums = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
            
            # 策略性选择（避免纯贪心）
            red_balls = self._select_with_strategy(sorted_nums, scores)
            
            # 蓝球预测
            blues = self._predict_blue()
            
            predictions.append({
                'red_balls': sorted(red_balls),
                'blue_balls': blues
            })
        
        return predictions
    
    def _select_with_strategy(self, sorted_nums: List[int], scores: Dict[int, float], 
                               select_count: int = None) -> List[int]:
        """策略性选择号码（避免全高分导致的聚集）"""
        if select_count is None:
            select_count = self.red_count
            
        selected = []
        
        # 动态分段选择
        tier_size = max(10, self.red_max // 3)
        tiers = [
            (sorted_nums[:tier_size], select_count // 3 + select_count % 3),
            (sorted_nums[tier_size:tier_size*2], select_count // 3),
            (sorted_nums[tier_size*2:], select_count // 3)
        ]
        
        for tier, count in tiers:
            if not tier or count <= 0:
                continue
                
            # 在 tier 内按概率选择（分数高的概率大）
            tier_scores = [scores[n] + 0.1 for n in tier]  # 避免 0
            total = sum(tier_scores)
            probs = [s / total for s in tier_scores]
            
            # 加权随机选择
            chosen = np.random.choice(tier, size=min(count, len(tier)), 
                                      replace=False, p=probs)
            selected.extend(chosen.tolist())
        
        # 确保足够号码
        while len(selected) < select_count:
            remaining = [n for n in range(1, self.red_max + 1) if n not in selected]
            if remaining:
                selected.append(np.random.choice(remaining))
            else:
                break
        
        return selected[:select_count]
    
    def _predict_blue(self) -> List[int]:
        """预测蓝球"""
        blues = []
        
        if self.blue_freq:
            # 蓝球用频率 + 遗漏
            scores = {}
            for num in range(1, self.blue_max + 1):
                freq_score = self.blue_freq.get(num, 0) / max(self.blue_freq.values()) if self.blue_freq.values() else 0
                scores[num] = freq_score
            
            # 加权随机选择 blue_count 个
            nums = list(scores.keys())
            probs = [scores[n] + 0.01 for n in nums]  # 避免 0
            total = sum(probs)
            probs = [p / total for p in probs]
            
            chosen = np.random.choice(nums, size=min(self.blue_count, len(nums)), replace=False, p=probs)
            blues = sorted(chosen.tolist())
        else:
            blues = sorted(np.random.choice(range(1, self.blue_max + 1), size=self.blue_count, replace=False).tolist())
        
        return blues
    
    def _random_predict(self) -> Dict:
        """随机预测（数据不足时）"""
        red_balls = sorted(np.random.choice(range(1, self.red_max + 1), size=self.red_count, replace=False).tolist())
        blues = sorted(np.random.choice(range(1, self.blue_max + 1), size=self.blue_count, replace=False).tolist())
        return {
            'red_balls': red_balls,
            'blue_balls': blues
        }
    
    def get_statistics(self) -> Dict:
        """获取统计信息"""
        return {
            'total_draws': len(self.history),
            'hot_numbers': self.hot_nums[:5] if hasattr(self, 'hot_nums') else [],
            'cold_numbers': self.cold_nums[:5] if hasattr(self, 'cold_nums') else [],
            'top_trend': sorted(self.red_trend.items(), key=lambda x: x[1], reverse=True)[:5] 
                        if self.red_trend else []
        }


class AdvancedMLPredictor(MLPredictor):
    """高级 ML 预测器（可选：使用 sklearn）"""
    
    def __init__(self, use_sklearn: bool = False):
        super().__init__()
        self.use_sklearn = use_sklearn
        self.model = None
        
    def _train_sklearn_model(self):
        """使用 sklearn 训练模型（如果可用）"""
        try:
            from sklearn.ensemble import RandomForestClassifier
            from sklearn.preprocessing import StandardScaler
            
            if len(self.history) < 50:
                return False
            
            # 构建特征矩阵
            X = []
            y = []
            
            for i in range(10, len(self.history)):
                # 特征：前 10 期的统计
                prev_10 = self.history[i-10:i]
                features = self._extract_features(prev_10)
                X.append(features)
                
                # 标签：下一期的号码（多标签）
                y.append(self.history[i]['red_balls'])
            
            if len(X) < 20:
                return False
            
            # 训练模型
            self.model = RandomForestClassifier(n_estimators=100, random_state=42)
            # 这里简化处理，实际应该做多标签分类
            
            return True
            
        except ImportError:
            return False
    
    def _extract_features(self, draws: List[Dict]) -> List[float]:
        """提取特征"""
        all_balls = []
        for draw in draws:
            all_balls.extend(draw['red_balls'])
        
        features = [
            np.mean(all_balls),
            np.std(all_balls),
            Counter(all_balls).most_common(1)[0][1] if all_balls else 0,
            sum(all_balls) / len(all_balls) if all_balls else 0,
        ]
        
        return features


# 工厂函数
def create_predictor(lottery_type: str = 'ssq', method: str = 'ml'):
    """
    创建预测器
    
    参数:
        lottery_type: 'ssq' (双色球 6+1) 或 'dlt' (大乐透 5+2)
        method: 'ml' (基础) / 'advanced' (高级) / 'deep' (深度学习) / 'lstm' (LSTM)
    """
    # 导入深度学习预测器
    try:
        from deep_predictor import DeepLearningPredictor, LSTMPredictor
        has_deep = True
    except:
        has_deep = False
    
    if lottery_type == 'dlt':
        # 大乐透：5 个红球 (1-35) + 2 个蓝球 (1-12)
        red_count, red_max = 5, 35
        blue_count, blue_max = 2, 12
    else:
        # 双色球：6 个红球 (1-33) + 1 个蓝球 (1-16)
        red_count, red_max = 6, 33
        blue_count, blue_max = 1, 16
    
    if method == 'advanced':
        adv = AdvancedMLPredictor(use_sklearn=True)
        adv.red_count = red_count
        adv.red_max = red_max
        adv.blue_count = blue_count
        adv.blue_max = blue_max
        return adv
    elif method == 'deep' and has_deep:
        return DeepLearningPredictor(
            red_count=red_count, red_max=red_max,
            blue_count=blue_count, blue_max=blue_max,
            use_lstm=True
        )
    elif method == 'lstm' and has_deep:
        return LSTMPredictor(
            red_count=red_count, red_max=red_max,
            blue_count=blue_count, blue_max=blue_max
        )
    
    # 默认 ML 模型
    return MLPredictor(red_count=red_count, red_max=red_max, 
                       blue_count=blue_count, blue_max=blue_max)


if __name__ == '__main__':
    # 测试
    test_data = [
        {'red_balls': [1, 5, 12, 23, 28, 30], 'blue_balls': [7]},
        {'red_balls': [3, 8, 15, 19, 25, 33], 'blue_balls': [12]},
    ] * 10  # 复制多份用于测试
    
    predictor = MLPredictor()
    predictor.load_data(test_data)
    
    result = predictor.predict(1)
    print(f"ML 预测：红球 {result[0]['red_balls']} 蓝球 {result[0]['blue_balls']}")
    
    stats = predictor.get_statistics()
    print(f"统计：热号 {stats['hot_numbers']}")
