import numpy as np
import matplotlib.pyplot as plt


# ---------------- 基础函数定义 ----------------
def sigmoid(z):
    """Sigmoid 激活函数"""
    return 1 / (1 + np.exp(-z))


def mse_loss(y, y_hat):
    """计算 MSE 损失"""
    return 0.5 * np.sum((y - y_hat) ** 2)


def cross_entropy_loss(y, y_hat):
    """计算 Cross-Entropy 损失，添加微小值避免 log(0)"""
    eps = 1e-15
    y_hat = np.clip(y_hat, eps, 1 - eps)
    return -np.sum(y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat))


def run_experiment_1():
    """实验环节 1: 损失函数的几何性质分析"""
    print("运行实验1: 损失函数的几何性质分析...")
    # 任务A: 基础数据
    x = np.array([-4.0, -2.0, -0.5, 1.0, 3.0, 5.0])
    y = np.array([0, 0, 1, 0, 1, 1])

    # 任务C: 参数范围，遍历 100 个 w
    w_vals = np.linspace(-10, 10, 100)
    mse_vals = []
    ce_vals = []

    # 任务B: 计算两类损失
    for w in w_vals:
        y_hat = sigmoid(w * x)
        mse_vals.append(mse_loss(y, y_hat))
        ce_vals.append(cross_entropy_loss(y, y_hat))

    # 绘制 Loss 曲线
    plt.figure(figsize=(10, 5))
    plt.plot(w_vals, mse_vals, label='MSE Loss', color='blue')
    plt.plot(w_vals, ce_vals, label='Cross-Entropy Loss', color='red')
    plt.title("Task 1: Geometric Properties of Loss Functions (MSE vs CE)")
    plt.xlabel("Weight (w)")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    # 建议取消注释以保存图片到本地
    # plt.savefig('plots/loss_comparison.png')
    plt.show()


def run_experiment_2():
    """实验环节 2: 线性可分数据下的发散问题与正则化"""
    print("运行实验2: 发散问题与L2正则化分析...")
    # 任务A: 构造线性可分数据
    x = np.array([-4, -3, -2, 1, 2, 5])
    y = np.array([0, 0, 0, 1, 1, 1])

    # ---------------- 任务B: 无正则化损失发散观察 ----------------
    w_vals_diverge = np.linspace(-10, 5, 100)
    ce_diverge_vals = []

    for w in w_vals_diverge:
        y_hat = sigmoid(w * x)
        ce_diverge_vals.append(cross_entropy_loss(y, y_hat))

    plt.figure(figsize=(8, 5))
    plt.plot(w_vals_diverge, ce_diverge_vals, label='No Regularization (CE)', color='red')
    plt.title("Task 2B: Divergence without Regularization")
    plt.xlabel("Weight (w)")
    plt.ylabel("Loss J(w)")
    plt.grid(True)
    plt.legend()
    # plt.savefig('plots/divergence.png')
    plt.show()

    # ---------------- 任务C & D: 引入L2正则化与不同强度对比 ----------------
    lambdas = [0, 0.01, 0.1, 1, 10]
    w_vals_reg = np.linspace(-5, 10, 200)  # 扩大了一点范围以便更好地观察正数区间的极小值

    plt.figure(figsize=(10, 6))
    for lambd in lambdas:
        losses = []
        for w in w_vals_reg:
            y_hat = sigmoid(w * x)
            # J(w) = CE + (lambda/2) * w^2
            loss = cross_entropy_loss(y, y_hat) + (lambd / 2) * (w ** 2)
            losses.append(loss)

        plt.plot(w_vals_reg, losses, label=f'λ = {lambd}')

        # 任务D: 标记最小值
        min_loss_idx = np.argmin(losses)
        min_w = w_vals_reg[min_loss_idx]
        min_loss = losses[min_loss_idx]

        # 用散点标记出每个曲线的最低点 (无正则化 lambda=0 时最低点在无穷远，此处标记的是绘制范围内的最低点)
        plt.scatter(min_w, min_loss, color='black', zorder=5)
        # 在图上加上极小值的文本标注（除了 lambda=0 的发散情况）
        if lambd != 0:
            plt.text(min_w, min_loss, f' w={min_w:.2f}', fontsize=9, verticalalignment='bottom')

    plt.title("Task 2D & 2E: Effect of L2 Regularization Strengths")
    plt.xlabel("Weight (w)")
    plt.ylabel("Regularized Loss J(w)")
    plt.legend()
    plt.grid(True)
    # plt.savefig('plots/regularization.png')
    plt.show()


if __name__ == "__main__":
    run_experiment_1()
    run_experiment_2()