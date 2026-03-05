"""
彩票预测系统 v3.5 - 示例数据生成器
Generate sample data for testing
"""

import numpy as np
import csv
import json
from datetime import datetime, timedelta


def generate_ssq_data(num_draws: int = 100, start_date: str = '2025-01-01'):
    """生成双色球示例数据"""
    np.random.seed(42)
    
    data = []
    current_date = datetime.strptime(start_date, '%Y-%m-%d')
    
    for i in range(num_draws):
        # 生成红球（1-33，选 6 个）
        red_balls = sorted(np.random.choice(range(1, 34), size=6, replace=False).tolist())
        
        # 生成蓝球（1-16，选 1 个）
        blue_balls = [np.random.randint(1, 17)]
        
        data.append({
            'issue': f"2025{str(i+1).zfill(3)}",
            'date': current_date.strftime('%Y-%m-%d'),
            'red_balls': red_balls,
            'blue_balls': blue_balls
        })
        
        # 每 3 天一期（模拟真实开奖频率）
        current_date += timedelta(days=3)
    
    return data


def generate_dlt_data(num_draws: int = 100, start_date: str = '2025-01-01'):
    """生成大乐透示例数据"""
    np.random.seed(43)
    
    data = []
    current_date = datetime.strptime(start_date, '%Y-%m-%d')
    
    for i in range(num_draws):
        # 生成前区红球（1-35，选 5 个）
        red_balls = sorted(np.random.choice(range(1, 36), size=5, replace=False).tolist())
        
        # 生成后区蓝球（1-12，选 2 个）
        blue_balls = sorted(np.random.choice(range(1, 13), size=2, replace=False).tolist())
        
        data.append({
            'issue': f"25{str(i+1).zfill(3)}",
            'date': current_date.strftime('%Y-%m-%d'),
            'red_balls': red_balls,
            'blue_balls': blue_balls
        })
        
        # 每 3 天一期
        current_date += timedelta(days=3)
    
    return data


def save_to_csv(data, filename, lottery_type='ssq'):
    """保存为 CSV 格式"""
    with open(filename, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        
        if lottery_type == 'ssq':
            writer.writerow(['期号', '红球', '蓝球'])
            for item in data:
                red_str = ' '.join(f"{n:02d}" for n in item['red_balls'])
                blue_str = ' '.join(f"{n:02d}" for n in item['blue_balls'])
                writer.writerow([item['issue'], red_str, blue_str])
        else:
            writer.writerow(['期号', '前区', '后区'])
            for item in data:
                red_str = ' '.join(f"{n:02d}" for n in item['red_balls'])
                blue_str = ' '.join(f"{n:02d}" for n in item['blue_balls'])
                writer.writerow([item['issue'], red_str, blue_str])
    
    print(f"[OK] 已保存 CSV: {filename}")


def save_to_json(data, filename):
    """保存为 JSON 格式"""
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    print(f"[OK] 已保存 JSON: {filename}")


if __name__ == '__main__':
    print("生成示例数据...")
    
    # 生成双色球数据
    ssq_data = generate_ssq_data(100)
    save_to_csv(ssq_data, 'sample_ssq.csv', 'ssq')
    save_to_json(ssq_data, 'sample_ssq.json')
    
    # 生成大乐透数据
    dlt_data = generate_dlt_data(100)
    save_to_csv(dlt_data, 'sample_dlt.csv', 'dlt')
    save_to_json(dlt_data, 'sample_dlt.json')
    
    print("\n示例数据已生成:")
    print("  - sample_ssq.csv / sample_ssq.json (双色球)")
    print("  - sample_dlt.csv / sample_dlt.json (大乐透)")
