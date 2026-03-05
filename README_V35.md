# 🎯 彩票预测系统 v3.5 - 深度多头架构

> **基于 PyTorch 的深度学习彩票预测系统**  
> 支持双色球和大乐透，引入异常动力学分析与蒙特卡洛模拟优化

---

## 📋 目录

- [核心特性](#-核心特性)
- [系统架构](#-系统架构)
- [快速开始](#-快速开始)
- [详细使用指南](#-详细使用指南)
- [算法原理](#-算法原理)
- [API 参考](#-api-参考)
- [常见问题](#-常见问题)
- [免责声明](#-免责声明)

---

## ✨ 核心特性

### 🧠 深度多头解耦架构
- **共享特征层**：使用 Self-Attention 捕捉全局依赖关系
- **红球分支**：独立处理红球特征，输出概率分布
- **蓝球分支**：独立处理蓝球特征，输出概率分布
- **联合损失函数**：α*红球损失 + β*蓝球损失，平衡优化

### 🔍 异常动力学分析
- **组合熵值计算**：衡量号码分布的均匀程度
- **均值回归触发器**：检测和值、跨度、奇偶比的异常偏离
- **状态标签分类**：高熵/低熵/正常状态识别

### 🎲 约束优化与蒙特卡洛模拟
- **动态约束过滤**：和值、跨度、奇偶比、连号约束
- **大数模拟生成**：10000+ 次模拟生成候选组合
- **多样性选择**：避免预测结果过于相似

### 🚀 技术栈
- **PyTorch**：深度学习框架
- **Self-Attention**：捕捉长程依赖
- **集成学习**：多模型融合预测

---

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                      输入层 (历史数据)                        │
│                  前 10 期开奖号码序列                          │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                  共享特征提取层 (Shared Feature)              │
│  ┌─────────────────────────────────────────────────────┐    │
│  │  Input Embedding → LayerNorm → ReLU → Dropout      │    │
│  │                      ↓                              │    │
│  │  Multi-Head Self-Attention (4 heads)                │    │
│  │                      ↓                              │    │
│  │  Feed Forward (GELU) → LayerNorm → Dropout         │    │
│  └─────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────┘
                              ↓
                    ┌─────────┴─────────┐
                    ↓                   ↓
        ┌───────────────────┐   ┌───────────────────┐
        │   红球分支 (Red)   │   │   蓝球分支 (Blue)  │
        │  Linear(128→256)  │   │  Linear(128→64)   │
        │  GELU → LayerNorm │   │  GELU → LayerNorm │
        │  Linear(256→128)  │   │  Linear(64→32)    │
        │  GELU → LayerNorm │   │  GELU → LayerNorm │
        │  Linear(128→33)   │   │  Linear(32→16)    │
        │  Softmax          │   │  Softmax          │
        └───────────────────┘   └───────────────────┘
                    ↓                   ↓
        ┌───────────────────┐   ┌───────────────────┐
        │  红球概率分布      │   │  蓝球概率分布      │
        │  (33 个号码概率)    │   │  (16 个号码概率)    │
        └───────────────────┘   └───────────────────┘
                    ↓                   ↓
                    └─────────┬─────────┘
                              ↓
        ┌─────────────────────────────────────────────────┐
        │          蒙特卡洛模拟 (10000 次)                  │
        │  - 基于概率分布采样                              │
        │  - 约束过滤（和值/跨度/奇偶/连号）                │
        │  - 多样性选择                                    │
        └─────────────────────────────────────────────────┘
                              ↓
                    ┌─────────────────┐
                    │   最终预测结果   │
                    └─────────────────┘
```

---

## 🚀 快速开始

### 1. 环境准备

```bash
# 创建虚拟环境（推荐）
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# 安装依赖
pip install torch numpy requests
```

### 2. 准备数据

创建历史数据文件 `data.csv`：

```csv
期号，红球，蓝球
2026001,05 12 19 23 28 31,07
2026002,03 08 15 21 27 33,12
2026003,07 14 20 25 29 32,05
...
```

### 3. 训练模型

```bash
# 双色球训练
python v35_train.py --data data.csv --lottery ssq --epochs 100

# 大乐透训练
python v35_train.py --data data.csv --lottery dlt --epochs 100
```

### 4. 生成预测

```bash
# 使用训练好的模型预测
python v35_predict.py --model models/v35_ssq_20260101_120000.pth --data data.csv --num 5
```

---

## 📖 详细使用指南

### 训练脚本参数

```bash
python v35_train.py \
  --data data.csv              # 必需：历史数据文件
  --lottery ssq                # 可选：彩种 (ssq/dlt)，默认 ssq
  --epochs 100                 # 可选：训练轮数，默认 100
  --batch-size 32              # 可选：批次大小，默认 32
  --lr 0.001                   # 可选：学习率，默认 0.001
  --device cpu                 # 可选：计算设备 (cpu/cuda)
  --output models              # 可选：模型输出目录
  --seq-length 10              # 可选：序列长度，默认 10
```

### 预测脚本参数

```bash
python v35_predict.py \
  --model models/v35_ssq_xxx.pth   # 必需：模型文件
  --data data.csv                   # 必需：历史数据
  --lottery ssq                     # 可选：彩种
  --num 5                           # 可选：预测注数，默认 5
  --device cpu                      # 可选：计算设备
  --mc-simulations 10000            # 可选：蒙特卡洛模拟次数
  --output result.json              # 可选：保存结果
```

### 编程接口使用

```python
from v35_predictor import create_predictor_v35
from v35_data_loader import DataManager

# 1. 加载数据
manager = DataManager('ssq')
data = manager.load_and_process('data.csv')

# 2. 创建预测器
predictor = create_predictor_v35('ssq', device='cpu')
predictor.load_history(data)

# 3. 训练模型
predictor.train(epochs=100, batch_size=32, learning_rate=0.001)

# 4. 生成预测
predictions = predictor.predict(num_results=5, use_mc=True)

for i, pred in enumerate(predictions):
    red_str = ' '.join(f"{n:02d}" for n in pred['red_balls'])
    blue_str = ' '.join(f"{n:02d}" for n in pred['blue_balls'])
    print(f"第 {i+1:02d} 注：红球 {red_str}  蓝球 {blue_str}")

# 5. 获取状态分析
analysis = predictor.get_analysis()
print(f"当前状态：{analysis['state_analysis']['state']}")
print(f"熵值：{analysis['state_analysis']['entropy']:.3f}")
```

---

## 🔬 算法原理

### 1. 深度多头架构

#### 共享特征提取层
使用 Transformer 的 Self-Attention 机制：
- **多头注意力**：4 个注意力头并行处理不同子空间特征
- **位置编码**：隐式学习时间序列依赖
- **LayerNorm + Dropout**：稳定训练，防止过拟合

#### 红球/蓝球分支解耦
- **独立优化**：红球和蓝球使用不同网络分支
- **参数共享**：共享底层特征提取，减少参数量
- **联合损失**：L = 0.7*L_red + 0.3*L_blue

### 2. 异常动力学分析

#### 组合熵值计算
```python
熵值 = -Σ(p_i * log2(p_i))
```
衡量号码在数轴上的分布均匀程度：
- **高熵**：号码分散（如 5, 12, 19, 23, 28, 31）
- **低熵**：号码集中（如 5, 6, 7, 8, 9, 10）

#### 均值回归触发器
检测统计指标的 Z-score 偏离：
- **和值回归**：Z > 2.0 时触发
- **跨度回归**：Z > 2.0 时触发
- **奇偶比回归**：Z > 2.0 时触发

### 3. 约束优化

#### 动态约束学习
从历史数据学习合理范围（10%-90% 分位数）：
- **和值约束**：双色球 70-140，大乐透 50-130
- **跨度约束**：双色球 18-30，大乐透 15-32
- **奇偶比**：0.3-0.7（避免极端）
- **连号**：最多 2 组

#### 蒙特卡洛模拟
```python
for _ in range(10000):
    # 按概率采样
    red_balls = sample_without_replacement(red_probs)
    blue_balls = sample_without_replacement(blue_probs)
    
    # 约束过滤
    if check_constraints(red_balls):
        candidates.append(...)
```

### 4. 多样性选择

避免预测结果过于相似：
```python
相似度 = |A ∩ B| / max(|A|, |B|)
if 相似度 < 0.5:  # 最多 3 个相同号码
    选择该组合
```

---

## 📡 API 参考

### LotteryPredictorV35

#### 初始化
```python
predictor = LotteryPredictorV35(
    lottery_type='ssq',  # 'ssq' 或 'dlt'
    device='cpu'         # 'cpu' 或 'cuda'
)
```

#### 方法

| 方法 | 参数 | 返回值 | 说明 |
|------|------|--------|------|
| `load_history(history)` | history: List[Dict] | None | 加载历史数据 |
| `train(epochs, batch_size, lr)` | epochs: int, batch_size: int, lr: float | None | 训练模型 |
| `predict(num_results, use_mc)` | num_results: int, use_mc: bool | List[Dict] | 生成预测 |
| `get_analysis()` | None | Dict | 获取状态分析 |

### DataManager

#### 初始化
```python
manager = DataManager(lottery_type='ssq')
```

#### 方法

| 方法 | 参数 | 返回值 | 说明 |
|------|------|--------|------|
| `load_and_process(source, source_type)` | source: str, source_type: str | List[Dict] | 加载并处理数据 |
| `get_training_data(seq_length)` | seq_length: int | Tuple | 获取训练数据 |
| `get_statistics()` | None | Dict | 获取统计信息 |
| `save(file_path, format)` | file_path: str, format: str | None | 保存数据 |

---

## ❓ 常见问题

### Q1: 需要多少历史数据？
**A**: 最少 30 期，推荐 100+ 期。数据越多，模型学习效果越好。

### Q2: 训练需要多长时间？
**A**: 
- CPU: 100 epochs ≈ 1-2 分钟
- GPU: 100 epochs ≈ 10-20 秒

### Q3: 预测准确率如何？
**A**: ⚠️ **彩票是随机游戏，不存在准确预测**。本系统仅发现历史统计模式，无法预测未来。

### Q4: 支持哪些彩种？
**A**: 目前支持：
- 双色球（6 红球 1-33 + 1 蓝球 1-16）
- 大乐透（5 红球 1-35 + 2 蓝球 1-12）

### Q5: 如何使用 GPU 加速？
**A**: 
```bash
# 确保安装 CUDA 版 PyTorch
pip install torch --index-url https://download.pytorch.org/whl/cu118

# 训练时指定 --device cuda
python v35_train.py --data data.csv --device cuda
```

### Q6: 如何调整模型参数？
**A**: 修改 `v35_predictor.py` 中的：
- `SharedFeatureExtractor`: hidden_dim, num_heads
- `RedBallBranch`/`BlueBallBranch`: 网络层结构
- `MultiHeadLotteryPredictor.joint_loss`: alpha, beta 权重

---

## ⚠️ 免责声明

**本软件仅供娱乐和学术研究！**

- 彩票本质是**独立随机事件**
- 深度学习模型只能发现**历史统计模式**
- **无法预测未来**，不存在必中算法
- 过往表现不代表未来结果
- 请**理性购彩**，量力而行
- 切勿沉迷或投入超出承受能力的资金

**使用本软件即表示您同意以上声明。**

---

## 📝 更新日志

### v3.5.0 (2026-01)
- 🆕 深度多头解耦架构（共享特征层 + 红球/蓝球分支）
- 🆕 Self-Attention 机制捕捉全局依赖
- 🆕 异常动力学分析（熵值计算、均值回归）
- 🆕 约束优化与蒙特卡洛模拟
- 🆕 联合损失函数
- 🆕 多样性选择算法

### v2.x (历史版本)
- 基础 ML 模型（频率/遗漏/趋势分析）
- 简单深度学习模型（NumPy 实现）
- GUI 界面

---

## 📧 联系与反馈

如有问题或建议，请提交 Issue 或 Pull Request。

---

**理性购彩，娱乐为主** 🎲  
**Created with ❤️ using PyTorch**
