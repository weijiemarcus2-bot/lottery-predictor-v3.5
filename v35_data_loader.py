"""
彩票预测系统 v3.5 - 数据加载与处理模块
Data Loader and Processor

功能：
1. 支持多种数据格式（CSV, JSON, API）
2. 数据清洗与验证
3. 特征工程
4. 数据增强
"""

import csv
import json
import numpy as np
from typing import List, Dict, Optional, Tuple
from pathlib import Path
from datetime import datetime
import requests


class DataLoader:
    """数据加载器"""
    
    def __init__(self):
        self.supported_formats = ['csv', 'json', 'api']
    
    def load(self, source: str, source_type: str = 'file') -> List[Dict]:
        """
        加载数据
        
        Args:
            source: 文件路径或 API URL
            source_type: 'file' 或 'api'
        
        Returns:
            历史数据列表
        """
        if source_type == 'file':
            return self._load_file(source)
        elif source_type == 'api':
            return self._load_api(source)
        else:
            raise ValueError(f"不支持的数据源类型：{source_type}")
    
    def _load_file(self, file_path: str) -> List[Dict]:
        """加载文件"""
        path = Path(file_path)
        
        if not path.exists():
            raise FileNotFoundError(f"文件不存在：{file_path}")
        
        if path.suffix.lower() == '.csv':
            return self._load_csv(file_path)
        elif path.suffix.lower() == '.json':
            return self._load_json(file_path)
        else:
            raise ValueError(f"不支持的文件格式：{path.suffix}")
    
    def _load_csv(self, file_path: str) -> List[Dict]:
        """加载 CSV 文件"""
        data = []
        
        # 尝试不同编码
        encodings = ['utf-8', 'gbk', 'gb2312', 'utf-8-sig']
        content = None
        
        for enc in encodings:
            try:
                with open(file_path, 'r', encoding=enc) as f:
                    content = f.read()
                break
            except:
                continue
        
        if not content:
            raise ValueError("无法读取文件，请检查编码格式")
        
        lines = content.strip().split('\n')
        if len(lines) < 2:
            return []
        
        # 检测分隔符
        delimiter = '\t' if '\t' in lines[0] else ','
        
        # 解析表头
        headers = [h.strip() for h in lines[0].split(delimiter)]
        
        # 智能识别列
        red_indices = []
        blue_indices = []
        
        for i, h in enumerate(headers):
            h_lower = h.lower()
            if any(k in h_lower for k in ['红', 'red', '前区', 'front']):
                red_indices.append(i)
            elif any(k in h_lower for k in ['蓝', 'blue', '后区', 'back']):
                blue_indices.append(i)
        
        # 解析数据行
        for line in lines[1:]:
            if not line.strip():
                continue
            
            parts = [p.strip() for p in line.split(delimiter)]
            
            try:
                red_balls = []
                blue_balls = []
                
                # 提取红球
                for idx in red_indices:
                    if idx < len(parts):
                        val = parts[idx]
                        # 处理多个号码在同一列的情况
                        for num_str in val.replace(',', ' ').split():
                            try:
                                num = int(num_str)
                                if 1 <= num <= 35:
                                    red_balls.append(num)
                            except:
                                continue
                
                # 提取蓝球
                for idx in blue_indices:
                    if idx < len(parts):
                        val = parts[idx]
                        for num_str in val.replace(',', ' ').split():
                            try:
                                num = int(num_str)
                                if 1 <= num <= 16:
                                    blue_balls.append(num)
                            except:
                                continue
                
                if red_balls:
                    data.append({
                        'red_balls': sorted(list(set(red_balls))),
                        'blue_balls': sorted(list(set(blue_balls))) if blue_balls else []
                    })
            except Exception as e:
                continue
        
        return data
    
    def _load_json(self, file_path: str) -> List[Dict]:
        """加载 JSON 文件"""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 处理嵌套结构
        if isinstance(data, dict):
            if 'history' in data:
                data = data['history']
            elif 'ssq' in data:
                data = data['ssq']
            elif 'dlt' in data:
                data = data['dlt']
        
        if not isinstance(data, list):
            return []
        
        # 标准化格式
        standardized = []
        for item in data:
            if isinstance(item, dict):
                red_balls = item.get('red_balls', item.get('redBalls', item.get('red', [])))
                blue_balls = item.get('blue_balls', item.get('blueBalls', item.get('blue', [])))
                
                if isinstance(red_balls, str):
                    red_balls = [int(x) for x in red_balls.replace(',', ' ').split()]
                if isinstance(blue_balls, str):
                    blue_balls = [int(x) for x in blue_balls.replace(',', ' ').split()]
                
                if red_balls:
                    standardized.append({
                        'red_balls': sorted([int(x) for x in red_balls]),
                        'blue_balls': sorted([int(x) for x in blue_balls]) if blue_balls else []
                    })
        
        return standardized
    
    def _load_api(self, api_url: str) -> List[Dict]:
        """从 API 加载数据"""
        try:
            response = requests.get(api_url, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            # 根据 API 响应格式解析
            # 这里需要根据实际 API 调整
            if isinstance(data, list):
                return data
            elif isinstance(data, dict):
                return data.get('data', data.get('result', []))
            else:
                return []
        except Exception as e:
            print(f"API 加载失败：{e}")
            return []


class DataProcessor:
    """数据处理器"""
    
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
    
    def validate(self, data: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
        """
        验证数据
        
        Returns:
            (有效数据，无效数据)
        """
        valid = []
        invalid = []
        
        for item in data:
            if self._is_valid(item):
                valid.append(item)
            else:
                invalid.append(item)
        
        return valid, invalid
    
    def _is_valid(self, item: Dict) -> bool:
        """检查单条数据是否有效"""
        if 'red_balls' not in item:
            return False
        
        red_balls = item['red_balls']
        blue_balls = item.get('blue_balls', [])
        
        # 检查红球
        if not isinstance(red_balls, (list, tuple)):
            return False
        if len(red_balls) != self.red_count:
            return False
        if any(not isinstance(n, int) or n < 1 or n > self.red_max for n in red_balls):
            return False
        if len(set(red_balls)) != len(red_balls):  # 重复检查
            return False
        
        # 检查蓝球
        if blue_balls:
            if not isinstance(blue_balls, (list, tuple)):
                return False
            if len(blue_balls) != self.blue_count:
                return False
            if any(not isinstance(n, int) or n < 1 or n > self.blue_max for n in blue_balls):
                return False
        
        return True
    
    def clean(self, data: List[Dict]) -> List[Dict]:
        """清洗数据"""
        cleaned = []
        
        for item in data:
            # 排序
            item['red_balls'] = sorted(item['red_balls'])
            if 'blue_balls' in item and item['blue_balls']:
                item['blue_balls'] = sorted(item['blue_balls'])
            
            # 去重
            item['red_balls'] = list(dict.fromkeys(item['red_balls']))
            if 'blue_balls' in item and item['blue_balls']:
                item['blue_balls'] = list(dict.fromkeys(item['blue_balls']))
            
            cleaned.append(item)
        
        return cleaned
    
    def augment(self, data: List[Dict], augmentation_factor: int = 1) -> List[Dict]:
        """
        数据增强（用于深度学习训练）
        
        通过添加统计特征来增强数据
        """
        if len(data) < 10:
            return data
        
        augmented = []
        
        for i, item in enumerate(data):
            augmented_item = item.copy()
            
            # 添加统计特征
            if i >= 10:
                prev_10 = data[i-10:i]
                
                # 前 10 期的平均和值
                avg_sum = np.mean([sum(d['red_balls']) for d in prev_10])
                augmented_item['prev_avg_sum'] = avg_sum
                
                # 前 10 期的平均跨度
                avg_span = np.mean([max(d['red_balls']) - min(d['red_balls']) for d in prev_10])
                augmented_item['prev_avg_span'] = avg_span
                
                # 热号统计
                all_balls = []
                for d in prev_10:
                    all_balls.extend(d['red_balls'])
                from collections import Counter
                freq = Counter(all_balls)
                augmented_item['hot_numbers'] = [n for n, _ in freq.most_common(5)]
            
            augmented.append(augmented_item)
        
        return augmented
    
    def create_sequences(self, data: List[Dict], seq_length: int = 10) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        创建时序数据（用于 LSTM/Transformer）
        
        Returns:
            X: (samples, seq_length, features)
            y_red: (samples, red_max)
            y_blue: (samples, blue_max)
        """
        X, y_red, y_blue = [], [], []
        
        for i in range(seq_length, len(data)):
            # 输入序列
            seq = []
            for j in range(i - seq_length, i):
                # 编码：球的序号归一化
                encoded = [b / self.red_max for b in data[j]['red_balls']]
                # 填充到固定长度
                while len(encoded) < self.red_count:
                    encoded.append(0)
                seq.extend(encoded)
            
            X.append(seq)
            
            # 红球标签（multi-hot）
            red_label = np.zeros(self.red_max)
            for ball in data[i]['red_balls']:
                red_label[ball - 1] = 1
            y_red.append(red_label)
            
            # 蓝球标签
            blue_label = np.zeros(self.blue_max)
            for ball in data[i].get('blue_balls', []):
                blue_label[ball - 1] = 1
            y_blue.append(blue_label)
        
        return np.array(X), np.array(y_red), np.array(y_blue)
    
    def get_statistics(self, data: List[Dict]) -> Dict:
        """获取数据统计信息"""
        if not data:
            return {}
        
        from collections import Counter
        
        # 红球统计
        all_red = []
        for item in data:
            all_red.extend(item['red_balls'])
        
        red_freq = Counter(all_red)
        
        # 蓝球统计
        all_blue = []
        for item in data:
            all_blue.extend(item.get('blue_balls', []))
        
        blue_freq = Counter(all_blue) if all_blue else {}
        
        # 和值统计
        sums = [sum(item['red_balls']) for item in data]
        
        # 跨度统计
        spans = [max(item['red_balls']) - min(item['red_balls']) for item in data]
        
        return {
            'total_draws': len(data),
            'red_frequency': dict(red_freq),
            'blue_frequency': dict(blue_freq),
            'hot_red_numbers': [n for n, _ in red_freq.most_common(10)],
            'cold_red_numbers': [n for n, _ in red_freq.most_common()[:-11:-1]],
            'avg_sum': np.mean(sums),
            'std_sum': np.std(sums),
            'avg_span': np.mean(spans),
            'std_span': np.std(spans),
            'min_sum': min(sums),
            'max_sum': max(sums)
        }


class DataManager:
    """数据管理器（整合加载和处理）"""
    
    def __init__(self, lottery_type: str = 'ssq'):
        self.loader = DataLoader()
        self.processor = DataProcessor(lottery_type)
        self.lottery_type = lottery_type
        self.data = []
    
    def load_and_process(self, source: str, source_type: str = 'file') -> List[Dict]:
        """加载并处理数据"""
        # 加载
        raw_data = self.loader.load(source, source_type)
        
        # 验证
        valid_data, invalid_data = self.processor.validate(raw_data)
        
        if len(invalid_data) > 0:
            print(f"警告：发现 {len(invalid_data)} 条无效数据，已过滤")
        
        # 清洗
        cleaned_data = self.processor.clean(valid_data)
        
        # 排序（按期号，如果有）
        # 这里假设数据已经按期号排序
        
        self.data = cleaned_data
        return cleaned_data
    
    def get_training_data(self, seq_length: int = 10) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """获取训练数据"""
        return self.processor.create_sequences(self.data, seq_length)
    
    def get_statistics(self) -> Dict:
        """获取统计信息"""
        return self.processor.get_statistics(self.data)
    
    def save(self, file_path: str, format: str = 'csv'):
        """保存数据"""
        if format == 'csv':
            self._save_csv(file_path)
        elif format == 'json':
            self._save_json(file_path)
    
    def _save_csv(self, file_path: str):
        """保存为 CSV"""
        with open(file_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['期数', '红球', '蓝球'])
            
            for i, item in enumerate(self.data):
                red_str = ' '.join(f"{n:02d}" for n in item['red_balls'])
                blue_str = ' '.join(f"{n:02d}" for n in item.get('blue_balls', []))
                writer.writerow([i+1, red_str, blue_str])
    
    def _save_json(self, file_path: str):
        """保存为 JSON"""
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    # 测试
    print("数据加载与处理模块测试")
    print("=" * 50)
    
    # 创建测试数据
    test_data = []
    np.random.seed(42)
    for i in range(100):
        red_balls = sorted(np.random.choice(range(1, 34), size=6, replace=False).tolist())
        blue_balls = [np.random.randint(1, 17)]
        test_data.append({
            'red_balls': red_balls,
            'blue_balls': blue_balls
        })
    
    # 保存测试
    manager = DataManager('ssq')
    manager.data = test_data
    manager.save('test_output.csv', 'csv')
    manager.save('test_output.json', 'json')
    
    print(f"测试数据已保存")
    print(f"统计信息：{manager.get_statistics()}")
