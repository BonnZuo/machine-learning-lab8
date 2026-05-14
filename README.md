# 机器学习实验 8：逻辑回归损失函数与正则化

## 项目简介

本项目实现逻辑回归（Logistic Regression）中两种常用损失函数的几何性质分析，以及 L2 正则化对线性可分数据下发散问题的抑制效果。

## 实验内容

### 实验 1：损失函数的几何性质分析

- 使用 Sigmoid 激活函数，在非线性可分数据上计算并对比 **MSE Loss** 与 **Cross-Entropy Loss**
- 遍历权重参数 w，观察两种损失函数曲线的几何形态差异

### 实验 2：线性可分数据下的发散问题与 L2 正则化

- 在线性可分数据集上，观察无正则化时 Cross-Entropy Loss 的发散趋势
- 引入 L2 正则化并对比不同正则化强度（λ = 0, 0.01, 0.1, 1, 10）对损失函数最小值位置的影响

## 运行方式

```bash
# 安装依赖
pip install numpy matplotlib

# 运行实验
python exp8_code.py
```

## 项目结构

```
.
├── exp8_code.py       # 实验代码
├── plots/             # 生成的图表
│   ├── Figure_1.png   # 实验 1：MSE vs CE 损失曲线
│   ├── Figure_2.png   # 实验 2：无正则化的发散曲线
│   └── Figure_3.png   # 实验 2：不同 L2 正则化强度对比
└── exp8_report.pdf    # 实验报告
```

## 关键实现

| 函数 | 说明 |
|------|------|
| `sigmoid(z)` | Sigmoid 激活函数 |
| `mse_loss(y, y_hat)` | 均方误差损失 |
| `cross_entropy_loss(y, y_hat)` | 交叉熵损失（含数值稳定性处理） |

损失函数通过 J(w) = CrossEntropy(y, y_hat) + (λ/2) * w² 加入 L2 正则化项。
