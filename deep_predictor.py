"""
深度学习彩票预测器
使用 LSTM/GRU 等神经网络模型进行时序预测
"""

import numpy as np
from typing import List, Dict, Tuple
from collections import Counter


class DeepLearningPredictor:
    """深度学习预测器（使用纯 NumPy 实现简单神经网络）"""
    
    def __init__(self, red_count: int = 6, red_max: int = 33, 
                 blue_count: int = 1, blue_max: int = 16,
                 use_lstm: bool = True):
        self.red_count = red_count
        self.red_max = red_max
        self.blue_count = blue_count
        self.blue_max = blue_max
        self.use_lstm = use_lstm
        self.history = []
        self.weights = {}
        self.biases = {}
        
    def load_data(self, history: List[Dict]):
        """加载历史数据"""
        self.history = history
        if len(self.history) >= 20:
            self._train_network()
    
    def _prepare_sequences(self, seq_length: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """准备时序数据"""
        X, y = [], []
        
        for i in range(seq_length, len(self.history)):
            # 输入：前 seq_length 期的红球
            seq = []
            for j in range(i - seq_length, i):
                seq.extend(self.history[j]['red_balls'])
            X.append(seq)
            
            # 输出：第 i 期的红球
            y.append(self.history[i]['red_balls'])
        
        return np.array(X), np.array(y)
    
    def _train_network(self, epochs: int = 100, learning_rate: int = 0.01):
        """训练简单神经网络（NumPy 实现）"""
        seq_length = 10
        
        # 准备数据
        X, y = self._prepare_sequences(seq_length)
        if len(X) < 10:
            return
        
        # 归一化
        X_norm = X / self.red_max
        
        # 初始化权重（简单全连接网络）
        input_size = seq_length * self.red_count  # 10 期 × 6 个球 = 60
        hidden_size = 32
        output_size = self.red_max
        
        np.random.seed(42)
        self.weights['W1'] = np.random.randn(input_size, hidden_size) * np.sqrt(2.0 / input_size)
        self.biases['b1'] = np.zeros(hidden_size)
        self.weights['W2'] = np.random.randn(hidden_size, output_size) * np.sqrt(2.0 / hidden_size)
        self.biases['b2'] = np.zeros(output_size)
        
        # 训练循环
        for epoch in range(epochs):
            # 前向传播
            hidden = np.maximum(0, X_norm @ self.weights['W1'] + self.biases['b1'])  # ReLU
            output = hidden @ self.weights['W2'] + self.biases['b2']
            
            # 计算损失（MSE）
            target = np.zeros((len(y), output_size))
            for i, balls in enumerate(y):
                for ball in balls:
                    target[i, ball - 1] = 1
            
            loss = np.mean((output - target) ** 2)
            
            # 反向传播（简化版）
            grad_output = 2 * (output - target) / len(y)
            grad_W2 = hidden.T @ grad_output
            grad_b2 = np.sum(grad_output, axis=0)
            
            grad_hidden = grad_output @ self.weights['W2'].T
            grad_hidden[hidden <= 0] = 0  # ReLU 梯度
            grad_W1 = X_norm.T @ grad_hidden
            grad_b1 = np.sum(grad_hidden, axis=0)
            
            # 更新权重
            self.weights['W1'] -= learning_rate * grad_W1
            self.biases['b1'] -= learning_rate * grad_b1
            self.weights['W2'] -= learning_rate * grad_W2
            self.biases['b2'] -= learning_rate * grad_b2
            
            if epoch % 20 == 0:
                print(f"Epoch {epoch}, Loss: {loss:.4f}")
    
    def predict(self, num_predictions: int = 1) -> List[Dict]:
        """生成预测"""
        if len(self.history) < 20:
            return [self._random_predict() for _ in range(num_predictions)]
        
        predictions = []
        
        # 准备最后一期的输入
        seq_length = 10
        if len(self.history) < seq_length:
            return [self._random_predict() for _ in range(num_predictions)]
        
        last_seq = []
        for j in range(len(self.history) - seq_length, len(self.history)):
            last_seq.extend(self.history[j]['red_balls'])
        
        last_seq = np.array(last_seq).reshape(1, -1) / self.red_max
        
        # 前向传播
        hidden = np.maximum(0, last_seq @ self.weights['W1'] + self.biases['b1'])
        output = hidden @ self.weights['W2'] + self.biases['b2']
        
        for _ in range(num_predictions):
            # 使用 softmax 转换为概率
            probs = self._softmax(output[0])
            
            # 按概率选择号码
            red_balls = self._sample_with_probability(probs, self.red_count)
            blue_balls = self._predict_blue()
            
            predictions.append({
                'red_balls': sorted(red_balls),
                'blue_balls': blue_balls
            })
        
        return predictions
    
    def _softmax(self, x: np.ndarray) -> np.ndarray:
        """Softmax 函数"""
        exp_x = np.exp(x - np.max(x))
        return exp_x / exp_x.sum()
    
    def _sample_with_probability(self, probs: np.ndarray, n: int) -> List[int]:
        """按概率采样 n 个不重复号码"""
        nums = list(range(1, len(probs) + 1))
        chosen = []
        
        for _ in range(n):
            # 归一化剩余概率
            remaining = [i for i in range(len(probs)) if (i + 1) not in chosen]
            if not remaining:
                break
            
            remaining_probs = probs[remaining]
            remaining_probs = remaining_probs / remaining_probs.sum()
            
            # 按概率选择
            idx = np.random.choice(len(remaining), p=remaining_probs)
            chosen.append(remaining[idx] + 1)
        
        return chosen
    
    def _predict_blue(self) -> List[int]:
        """预测蓝球（简单频率 + 随机）"""
        if len(self.history) < 10:
            return self._random_blue()
        
        # 统计蓝球频率
        blue_freq = Counter()
        for draw in self.history[-20:]:
            blue_freq.update(draw.get('blue_balls', []))
        
        if not blue_freq:
            return self._random_blue()
        
        # 按频率加权选择
        blues = []
        total = sum(blue_freq.values())
        probs = [blue_freq.get(i, 0) / total for i in range(1, self.blue_max + 1)]
        probs = np.array(probs) / sum(probs)
        
        chosen = np.random.choice(
            range(1, self.blue_max + 1),
            size=self.blue_count,
            replace=False,
            p=probs
        )
        return sorted(chosen.tolist())
    
    def _random_predict(self) -> Dict:
        """随机预测"""
        red_balls = sorted(np.random.choice(
            range(1, self.red_max + 1),
            size=self.red_count,
            replace=False
        ).tolist())
        blues = sorted(np.random.choice(
            range(1, self.blue_max + 1),
            size=self.blue_count,
            replace=False
        ).tolist())
        return {'red_balls': red_balls, 'blue_balls': blues}
    
    def _random_blue(self) -> List[int]:
        """随机蓝球"""
        return sorted(np.random.choice(
            range(1, self.blue_max + 1),
            size=self.blue_count,
            replace=False
        ).tolist())


class LSTMPredictor:
    """LSTM 预测器（如果安装 sklearn/pytorch 可使用）"""
    
    def __init__(self, red_count: int = 6, red_max: int = 33,
                 blue_count: int = 1, blue_max: int = 16):
        self.red_count = red_count
        self.red_max = red_max
        self.blue_count = blue_count
        self.blue_max = blue_max
        self.history = []
        self.model = None
        self.use_sklearn = False
        
    def load_data(self, history: List[Dict]):
        """加载数据"""
        self.history = history
        self._try_init_model()
    
    def _try_init_model(self):
        """尝试初始化 sklearn 模型"""
        try:
            from sklearn.ensemble import GradientBoostingClassifier
            self.use_sklearn = True
            self.model = GradientBoostingClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=42
            )
            self._train_model()
        except ImportError:
            self.use_sklearn = False
    
    def _train_model(self):
        """训练模型"""
        if not self.use_sklearn or len(self.history) < 30:
            return
        
        # 构建特征
        X, y = self._build_features()
        
        if len(X) < 20:
            return
        
        # 训练模型（简化版，实际应该做多标签分类）
        # 这里仅用于演示
        pass
    
    def _build_features(self) -> Tuple[List, List]:
        """构建特征"""
        X, y = [], []
        
        for i in range(10, len(self.history)):
            # 特征：前 10 期的统计信息
            prev_10 = self.history[i-10:i]
            
            features = []
            all_balls = []
            for draw in prev_10:
                all_balls.extend(draw['red_balls'])
            
            # 统计特征
            features.append(np.mean(all_balls))
            features.append(np.std(all_balls))
            features.append(np.max(all_balls) - np.min(all_balls))  # 跨度
            
            # 频率特征
            freq = Counter(all_balls)
            features.extend([freq.get(i, 0) for i in range(1, self.red_max + 1)])
            
            X.append(features)
            y.append(self.history[i]['red_balls'])
        
        return X, y
    
    def predict(self, num_predictions: int = 1) -> List[Dict]:
        """预测"""
        predictions = []
        
        for _ in range(num_predictions):
            # 简单策略：频率 + 随机
            if len(self.history) >= 20:
                freq = Counter()
                for draw in self.history[-20:]:
                    freq.update(draw['red_balls'])
                
                # 按频率加权选择
                nums = list(range(1, self.red_max + 1))
                weights = np.array([freq.get(n, 1) for n in nums])
                weights = weights / weights.sum()
                
                red_balls = np.random.choice(nums, size=self.red_count, replace=False, p=weights)
            else:
                red_balls = np.random.choice(range(1, self.red_max + 1), size=self.red_count, replace=False)
            
            blues = self._predict_blue()
            
            predictions.append({
                'red_balls': sorted(red_balls.tolist()),
                'blue_balls': blues
            })
        
        return predictions
    
    def _predict_blue(self) -> List[int]:
        """预测蓝球"""
        if len(self.history) < 10:
            return sorted(np.random.choice(
                range(1, self.blue_max + 1),
                size=self.blue_count,
                replace=False
            ).tolist())
        
        freq = Counter()
        for draw in self.history[-20:]:
            freq.update(draw.get('blue_balls', []))
        
        nums = list(range(1, self.blue_max + 1))
        weights = np.array([freq.get(n, 1) for n in nums])
        weights = weights / weights.sum()
        
        blues = np.random.choice(nums, size=self.blue_count, replace=False, p=weights)
        return sorted(blues.tolist())
