"""
彩票预测系统 v3.5 - 预测脚本
Prediction Script

用法:
    python v35_predict.py --model models/v35_ssq_20260101_120000.pth --data data.csv --num 5
"""

import argparse
import torch
import numpy as np
from pathlib import Path
import json

from v35_predictor import LotteryPredictorV35, create_predictor_v35
from v35_data_loader import DataManager


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='彩票预测系统 v3.5 预测脚本')
    
    parser.add_argument('--model', type=str, required=True, help='训练好的模型文件路径')
    parser.add_argument('--config', type=str, help='模型配置文件路径（可选）')
    parser.add_argument('--data', type=str, required=True, help='历史数据文件路径')
    parser.add_argument('--lottery', type=str, default='ssq', choices=['ssq', 'dlt'], help='彩种')
    parser.add_argument('--num', type=int, default=5, help='预测注数')
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'], help='计算设备')
    parser.add_argument('--mc-simulations', type=int, default=10000, help='蒙特卡洛模拟次数')
    parser.add_argument('--output', type=str, help='输出文件路径（可选）')
    
    return parser.parse_args()


def load_model(model_path: str, lottery_type: str, device: str) -> LotteryPredictorV35:
    """加载训练好的模型"""
    # 创建预测器
    predictor = create_predictor_v35(lottery_type, device)
    
    # 加载权重
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    predictor.deep_model.load_state_dict(state_dict)
    predictor.deep_model.eval()
    
    return predictor


def main():
    args = parse_args()
    
    print("=" * 60)
    print("彩票预测系统 v3.5 - 预测脚本")
    print("=" * 60)
    
    # 检查 CUDA
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("警告：CUDA 不可用，切换到 CPU")
        args.device = 'cpu'
    
    # 加载配置（如果有）
    lottery_type = args.lottery
    if args.config and Path(args.config).exists():
        with open(args.config, 'r', encoding='utf-8') as f:
            config = json.load(f)
        lottery_type = config.get('lottery_type', lottery_type)
        print(f"从配置加载：彩种={lottery_type}")
    
    # 加载模型
    print(f"\n[1/4] 加载模型...")
    try:
        predictor = load_model(args.model, lottery_type, args.device)
        print(f"[OK] 模型加载成功：{args.model}")
    except Exception as e:
        print(f"[FAIL] 模型加载失败：{e}")
        return
    
    # 加载数据
    print(f"\n[2/4] 加载历史数据...")
    manager = DataManager(lottery_type)
    
    try:
        data = manager.load_and_process(args.data)
        print(f"[OK] 成功加载 {len(data)} 期数据")
    except Exception as e:
        print(f"[FAIL] 数据加载失败：{e}")
        return
    
    if len(data) < 20:
        print(f"[WARN] 数据量较少（{len(data)} 期），预测质量可能受影响")
    
    # 更新预测器历史数据
    predictor.load_history(data)
    
    # 显示统计信息
    stats = manager.get_statistics()
    print(f"\n数据统计:")
    print(f"  - 热号：{stats['hot_red_numbers'][:5]}")
    print(f"  - 冷号：{stats['cold_red_numbers'][:5]}")
    print(f"  - 平均和值：{stats['avg_sum']:.1f}")
    
    # 生成预测
    print(f"\n[3/4] 生成预测 ({args.num} 注，{args.mc_simulations} 次模拟)...")
    predictions = predictor.predict(
        num_results=args.num,
        use_mc=True
    )
    
    # 显示结果
    print(f"\n[4/4] 预测结果:")
    print("=" * 60)
    
    for i, pred in enumerate(predictions):
        red_str = ' '.join(f"{n:02d}" for n in pred['red_balls'])
        blue_str = ' '.join(f"{n:02d}" for n in pred['blue_balls'])
        
        if lottery_type == 'dlt':
            print(f"  第 {i+1:02d} 注：前区 {red_str}  后区 {blue_str}")
        else:
            print(f"  第 {i+1:02d} 注：红球 {red_str}  蓝球 {blue_str}")
    
    print("=" * 60)
    
    # 状态分析
    print(f"\n[状态分析]")
    analysis = predictor.get_analysis()
    print(f"  - 当前状态：{analysis['state_analysis']['state']}")
    print(f"  - 熵值：{analysis['state_analysis']['entropy']:.3f}")
    
    if analysis['state_analysis']['mean_reversion']['triggered']:
        print(f"  - [WARN] 均值回归触发：")
        for signal in analysis['state_analysis']['mean_reversion']['signals']:
            print(f"    * {signal['type']}: Z={signal['z_score']:.2f}, 方向={signal['direction']}")
    
    print(f"  - 推荐和值范围：{int(analysis['constraint_info']['sum_range'][0])}-{int(analysis['constraint_info']['sum_range'][1])}")
    print(f"  - 推荐跨度范围：{int(analysis['constraint_info']['span_range'][0])}-{int(analysis['constraint_info']['span_range'][1])}")
    
    # 保存结果（如果指定）
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        result = {
            'timestamp': str(np.datetime64('now')),
            'lottery_type': lottery_type,
            'model': args.model,
            'predictions': predictions,
            'analysis': analysis
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        
        print(f"\n[OK] 结果已保存：{output_path}")
    
    # 免责声明
    print(f"\n[WARN] 重要声明:")
    print(f"  彩票是随机游戏，本预测仅供学习参考。")
    print(f"  请理性购彩，量力而行！")
    
    print("\n" + "=" * 60)


if __name__ == '__main__':
    main()
