# 彩票预测系统 v3.5 - 快速开始指南

## 1. 安装依赖

```bash
pip install torch numpy requests
```

## 2. 准备数据

### 格式 1: CSV（推荐）
```csv
期号，红球，蓝球
2026001,05 12 19 23 28 31,07
2026002,03 08 15 21 27 33,12
```

### 格式 2: JSON
```json
[
  {"red_balls": [5, 12, 19, 23, 28, 31], "blue_balls": [7]},
  {"red_balls": [3, 8, 15, 21, 27, 33], "blue_balls": [12]}
]
```

## 3. 快速测试

```bash
# 运行测试
python v35_test.py
```

## 4. 训练模型

### 双色球
```bash
python v35_train.py --data your_data.csv --lottery ssq --epochs 100
```

### 大乐透
```bash
python v35_train.py --data your_data.csv --lottery dlt --epochs 100
```

## 5. 生成预测

```bash
python v35_predict.py --model models/v35_ssq_xxx.pth --data your_data.csv --num 5
```

## 6. 参数说明

### 训练参数
- `--data`: 历史数据文件（必需）
- `--lottery`: 彩种 ssq/dlt（默认 ssq）
- `--epochs`: 训练轮数（默认 100）
- `--batch-size`: 批次大小（默认 32）
- `--lr`: 学习率（默认 0.001）
- `--device`: cpu/cuda（默认 cpu）
- `--output`: 模型输出目录（默认 models）

### 预测参数
- `--model`: 模型文件（必需）
- `--data`: 历史数据（必需）
- `--num`: 预测注数（默认 5）
- `--device`: cpu/cuda（默认 cpu）
- `--output`: 保存结果文件（可选）

## 7. 示例

```bash
# 使用示例数据训练
python v35_train.py --data sample_ssq.csv --epochs 50

# 使用训练好的模型预测
python v35_predict.py --model models/v35_ssq_20260305_xxx.pth --data sample_ssq.csv --num 10
```

## 8. 输出示例

```
第 01 注：红球 05 12 15 21 23 28  蓝球 07
第 02 注：红球 08 12 19 23 28 33  蓝球 12
第 03 注：红球 05 15 21 25 28 30  蓝球 05
```

## 9. 重要提示

- 最少需要 30 期历史数据
- 推荐 100+ 期数据以获得更好效果
- 彩票是随机游戏，预测仅供学习参考
- 请理性购彩，量力而行

## 10. 文件结构

```
lottery-predictor/
├── v35_predictor.py        # 核心预测器
├── v35_data_loader.py      # 数据加载
├── v35_train.py            # 训练脚本
├── v35_predict.py          # 预测脚本
├── v35_test.py             # 测试脚本
├── sample_ssq.csv          # 双色球示例数据
├── sample_dlt.csv          # 大乐透示例数据
└── models/                 # 训练好的模型
```
