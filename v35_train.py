"""
彩票预测系统 v3.5 - 训练脚本
Training Script

用法:
    python v35_train.py --data data.csv --epochs 100 --lottery ssq
"""

import argparse
import torch
import numpy as np
from pathlib import Path
import json
from datetime import datetime

from v35_predictor import LotteryPredictorV35, create_predictor_v35
from v35_data_loader import DataManager


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='彩票预测系统 v3.5 训练脚本')
    
    parser.add_argument('--data', type=str, required=True, help='历史数据文件路径')
    parser.add_argument('--lottery', type=str, default='ssq', choices=['ssq', 'dlt'], 
                       help='彩种：ssq(双色球) 或 dlt(大乐透)')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--batch-size', type=int, default=32, help='批次大小')
    parser.add_argument('--lr', type=float, default=0.001, help='学习率')
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'], help='计算设备')
    parser.add_argument('--output', type=str, default='models', help='模型输出目录')
    parser.add_argument('--seq-length', type=int, default=10, help='序列长度')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    print("=" * 60)
    print("彩票预测系统 v3.5 - 训练脚本")
    print("=" * 60)
    print(f"彩种：{args.lottery}")
    print(f"数据文件：{args.data}")
    print(f"训练轮数：{args.epochs}")
    print(f"批次大小：{args.batch_size}")
    print(f"学习率：{args.lr}")
    print(f"设备：{args.device}")
    print("=" * 60)
    
    # 检查 CUDA
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("警告：CUDA 不可用，切换到 CPU")
        args.device = 'cpu'
    
    # 加载数据
    print("\n[1/4] 加载数据...")
    manager = DataManager(args.lottery)
    
    try:
        data = manager.load_and_process(args.data)
        print(f"[OK] 成功加载 {len(data)} 期数据")
    except Exception as e:
        print(f"[FAIL] 数据加载失败：{e}")
        return
    
    if len(data) < 30:
        print(f"[FAIL] 数据量不足（需要至少 30 期，当前 {len(data)} 期）")
        return
    
    # 显示统计信息
    stats = manager.get_statistics()
    print(f"\n数据统计:")
    print(f"  - 总期数：{stats['total_draws']}")
    print(f"  - 热号：{stats['hot_red_numbers'][:5]}")
    print(f"  - 冷号：{stats['cold_red_numbers'][:5]}")
    print(f"  - 平均和值：{stats['avg_sum']:.1f} +/- {stats['std_sum']:.1f}")
    print(f"  - 平均跨度：{stats['avg_span']:.1f}")
    
    # 创建预测器
    print("\n[2/4] 创建模型...")
    predictor = create_predictor_v35(args.lottery, args.device)
    predictor.load_history(data)
    print(f"[OK] 模型创建完成")
    print(f"  - 红球：{predictor.red_count} 个 (1-{predictor.red_max})")
    print(f"  - 蓝球：{predictor.blue_count} 个 (1-{predictor.blue_max})")
    
    # 训练
    print(f"\n[3/4] 开始训练 ({args.epochs} epochs)...")
    start_time = datetime.now()
    
    predictor.train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr
    )
    
    end_time = datetime.now()
    training_time = (end_time - start_time).total_seconds()
    print(f"[OK] 训练完成，耗时：{training_time:.1f} 秒")
    
    # 保存模型
    print(f"\n[4/4] 保存模型...")
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    model_path = output_dir / f"v35_{args.lottery}_{timestamp}.pth"
    
    torch.save(predictor.deep_model.state_dict(), model_path)
    print(f"[OK] 模型已保存：{model_path}")
    
    # 保存配置
    config = {
        'lottery_type': args.lottery,
        'red_max': predictor.red_max,
        'red_count': predictor.red_count,
        'blue_max': predictor.blue_max,
        'blue_count': predictor.blue_count,
        'training_epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.lr,
        'training_time': training_time,
        'data_size': len(data),
        'timestamp': timestamp
    }
    
    config_path = output_dir / f"v35_{args.lottery}_{timestamp}.json"
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    print(f"[OK] 配置已保存：{config_path}")
    
    # 生成测试预测
    print(f"\n[测试预测]")
    predictions = predictor.predict(num_results=5)
    
    print(f"\n预测结果 ({args.lottery}):")
    for i, pred in enumerate(predictions):
        red_str = ' '.join(f"{n:02d}" for n in pred['red_balls'])
        blue_str = ' '.join(f"{n:02d}" for n in pred['blue_balls'])
        
        if args.lottery == 'dlt':
            print(f"  第 {i+1:02d} 注：前区 {red_str}  后区 {blue_str}")
        else:
            print(f"  第 {i+1:02d} 注：红球 {red_str}  蓝球 {blue_str}")
    
    # 状态分析
    print(f"\n[状态分析]")
    analysis = predictor.get_analysis()
    print(f"  - 当前状态：{analysis['state_analysis']['state']}")
    print(f"  - 熵值：{analysis['state_analysis']['entropy']:.3f}")
    print(f"  - 均值回归触发：{analysis['state_analysis']['mean_reversion']['triggered']}")
    print(f"  - 推荐和值范围：{analysis['constraint_info']['sum_range']}")
    print(f"  - 推荐跨度范围：{analysis['constraint_info']['span_range']}")
    
    print("\n" + "=" * 60)
    print("训练完成！")
    print("=" * 60)


if __name__ == '__main__':
    main()
