"""
彩票预测系统 v3.5 - 快速测试脚本
Quick Test Script

用于验证系统是否正常工作
"""

import torch
import numpy as np
from v35_predictor import create_predictor_v35
from v35_data_loader import DataManager


def test_basic():
    """基础功能测试"""
    print("=" * 60)
    print("彩票预测系统 v3.5 - 快速测试")
    print("=" * 60)
    
    # 1. 测试模型创建
    print("\n[1/5] 测试模型创建...")
    try:
        predictor = create_predictor_v35('ssq', 'cpu')
        print("[OK] 双色球模型创建成功")
    except Exception as e:
        print(f"[FAIL] 模型创建失败：{e}")
        return False
    
    try:
        predictor_dlt = create_predictor_v35('dlt', 'cpu')
        print("[OK] 大乐透模型创建成功")
    except Exception as e:
        print(f"[FAIL] 大乐透模型创建失败：{e}")
        return False
    
    # 2. 测试数据生成
    print("\n[2/5] 生成测试数据...")
    np.random.seed(42)
    test_data = []
    for i in range(50):
        red_balls = sorted(np.random.choice(range(1, 34), size=6, replace=False).tolist())
        blue_balls = [np.random.randint(1, 17)]
        test_data.append({
            'red_balls': red_balls,
            'blue_balls': blue_balls
        })
    print(f"[OK] 生成 {len(test_data)} 期测试数据")
    
    # 3. 测试数据加载
    print("\n[3/5] 测试数据加载...")
    try:
        predictor.load_history(test_data)
        print("[OK] 数据加载成功")
    except Exception as e:
        print(f"[FAIL] 数据加载失败：{e}")
        return False
    
    # 4. 测试训练
    print("\n[4/5] 测试模型训练 (10 epochs)...")
    try:
        predictor.train(epochs=10, batch_size=16, learning_rate=0.01)
        print("[OK] 训练完成")
    except Exception as e:
        print(f"[FAIL] 训练失败：{e}")
        return False
    
    # 5. 测试预测
    print("\n[5/5] 测试预测生成...")
    try:
        predictions = predictor.predict(num_results=5, use_mc=True)
        print(f"[OK] 生成 {len(predictions)} 注预测")
        
        print("\n预测结果:")
        for i, pred in enumerate(predictions):
            red_str = ' '.join(f"{n:02d}" for n in pred['red_balls'])
            blue_str = ' '.join(f"{n:02d}" for n in pred['blue_balls'])
            print(f"  第 {i+1:02d} 注：红球 {red_str}  蓝球 {blue_str}")
    except Exception as e:
        print(f"[FAIL] 预测失败：{e}")
        return False
    
    # 6. 测试状态分析
    print("\n[6/5] 测试状态分析...")
    try:
        analysis = predictor.get_analysis()
        print(f"[OK] 状态分析完成")
        print(f"  - 当前状态：{analysis['state_analysis']['state']}")
        print(f"  - 熵值：{analysis['state_analysis']['entropy']:.3f}")
        print(f"  - 均值回归触发：{analysis['state_analysis']['mean_reversion']['triggered']}")
    except Exception as e:
        print(f"[FAIL] 状态分析失败：{e}")
        return False
    
    print("\n" + "=" * 60)
    print("[OK] 所有测试通过！系统运行正常")
    print("=" * 60)
    
    return True


def test_cuda():
    """CUDA 测试（如果有 GPU）"""
    print("\n" + "=" * 60)
    print("CUDA 测试")
    print("=" * 60)
    
    if torch.cuda.is_available():
        print(f"[OK] CUDA 可用")
        print(f"  - GPU: {torch.cuda.get_device_name(0)}")
        print(f"  - CUDA 版本：{torch.version.cuda}")
        
        try:
            predictor = create_predictor_v35('ssq', 'cuda')
            print("[OK] GPU 模型创建成功")
        except Exception as e:
            print(f"[FAIL] GPU 模型创建失败：{e}")
    else:
        print("[INFO] CUDA 不可用，使用 CPU")
    
    return True


if __name__ == '__main__':
    success = test_basic()
    test_cuda()
    
    if success:
        print("\n[OK] 系统已准备就绪，可以开始使用！")
        print("\n下一步:")
        print("  1. 准备历史数据文件 (CSV 或 JSON 格式)")
        print("  2. 运行训练：python v35_train.py --data your_data.csv --epochs 100")
        print("  3. 生成预测：python v35_predict.py --model models/xxx.pth --data your_data.csv")
    else:
        print("\n[FAIL] 测试失败，请检查错误信息")
