# 深度学习象棋游戏

这是一个具有深度学习能力的象棋游戏项目，使用TensorFlow实现神经网络，并结合蒙特卡洛树搜索（MCTS）算法，让AI能够通过自我对弈不断学习和提高棋力。

## 功能特点

- **深度学习模型**：使用策略-价值网络架构，同时预测最佳移动和胜率
- **蒙特卡洛树搜索**：结合MCTS算法进行高效决策
- **自我对弈训练**：AI可以通过自我对弈不断提升棋力
- **图形界面**：提供直观的棋盘界面，支持人类与AI对战
- **多种运行模式**：支持训练、对战、自我对弈演示和模型评估

## 项目结构

```
PythonProject2/
├── chess_game.py        # 象棋游戏核心逻辑
├── chess_model.py       # 深度学习模型实现
├── chess_mcts.py        # 蒙特卡洛树搜索算法
├── chess_trainer.py     # AI训练器
├── chess_gui.py         # 图形用户界面
├── main.py              # 主程序入口
├── requirements.txt     # 依赖项列表
└── README.md            # 项目说明文档
```

## 安装依赖

1. 确保已安装Python 3.7或更高版本
2. 安装所需的Python包：

```bash
pip install -r requirements.txt
```

主要依赖项包括：
- numpy
- pandas
- tensorflow
- torch
- chess
- matplotlib
- pygame
- scikit-learn
- cairosvg (用于绘制棋子)

## 使用方法

### 1. 启动游戏（与AI对战）

```bash
python main.py play
```

也可以指定预训练的模型：

```bash
python main.py play --model models/chess_model.h5
```

### 2. 训练AI模型

```bash
python main.py train --cycles 10 --games-per-cycle 10 --simulations 100
```

参数说明：
- `--cycles`: 训练周期数量
- `--games-per-cycle`: 每个周期的自我对弈游戏数
- `--simulations`: 每次移动的MCTS模拟次数
- `--load-model`: 加载现有模型继续训练
- `--save-dir`: 模型保存目录

### 3. 观看AI自我对弈

```bash
python main.py self-play --model models/chess_model.h5
```

### 4. 评估模型性能

```bash
python main.py eval --model models/chess_model.h5 --games 10
```

## 游戏控制

在GUI模式下：
- 点击棋子选择，再次点击目标位置移动
- 按R键重新开始游戏
- 按U键撤销上一步

## 技术原理

### 1. 神经网络架构

使用卷积神经网络（CNN）提取棋盘特征，然后分成两个头：
- **策略头**：预测所有可能移动的概率分布
- **价值头**：预测当前局面的胜率

### 2. 蒙特卡洛树搜索

MCTS结合了神经网络的先验知识，通过有限次数的模拟来评估每个可能的移动，包括四个步骤：
- 选择（Selection）
- 扩展（Expansion）
- 模拟（Simulation）
- 反向传播（Backpropagation）

### 3. 自我对弈训练

AI通过不断与自己对弈生成训练数据，然后用这些数据更新模型参数，形成闭环学习系统。

## 注意事项

1. **训练资源需求**：完整训练AI模型需要大量计算资源和时间，可以调整参数减少模拟次数加快训练
2. **首次运行**：如果没有预训练模型，AI会比较弱，需要经过多次自我对弈才能提高棋力
3. **GUI绘制**：棋子绘制依赖cairosvg库，如果出现绘制问题，可以尝试其他SVG渲染方法

## 扩展可能性

1. 改进神经网络架构，增加更多残差块
2. 实现更高效的MCTS搜索策略
3. 添加学习率调度和早停机制
4. 增加更多评估指标和可视化工具
5. 实现模型剪枝和量化，提高推理速度

## 许可证

本项目仅供学习和研究使用。