"""
测试深度学习预测器
"""

from deep_predictor import DeepLearningPredictor, LSTMPredictor

# 生成测试数据（模拟 30 期双色球）
import random
random.seed(42)

test_data = []
for i in range(30):
    red_balls = sorted(random.sample(range(1, 34), 6))
    blue_ball = random.sample(range(1, 17), 1)
    test_data.append({
        'red_balls': red_balls,
        'blue_balls': blue_ball
    })

print("=" * 50)
print("🧬 深度学习预测器测试")
print("=" * 50)

# 测试神经网络模型
print("\n【神经网络模型】")
dl_predictor = DeepLearningPredictor(
    red_count=6, red_max=33,
    blue_count=1, blue_max=16,
    use_lstm=True
)
dl_predictor.load_data(test_data)

predictions = dl_predictor.predict(5)
for i, pred in enumerate(predictions, 1):
    red_str = ' '.join(f'{n:02d}' for n in pred['red_balls'])
    blue_str = ' '.join(f'{n:02d}' for n in pred['blue_balls'])
    print(f"第 {i:02d} 注：红球 {red_str}  蓝球 {blue_str}")

# 测试 LSTM 模型
print("\n【LSTM 时序模型】")
lstm_predictor = LSTMPredictor(
    red_count=6, red_max=33,
    blue_count=1, blue_max=16
)
lstm_predictor.load_data(test_data)

predictions = lstm_predictor.predict(5)
for i, pred in enumerate(predictions, 1):
    red_str = ' '.join(f'{n:02d}' for n in pred['red_balls'])
    blue_str = ' '.join(f'{n:02d}' for n in pred['blue_balls'])
    print(f"第 {i:02d} 注：红球 {red_str}  蓝球 {blue_str}")

print("\n" + "=" * 50)
print("✅ 测试完成！")
print("=" * 50)
