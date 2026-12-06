
"""
完成四个可视化任务，绘图与模型训练分开进行。
"""

import numpy as np
from matplotlib.colors import ListedColormap


# Task 1A：二维决策区域
def plot_regions(ax, xx, yy, region, X, y):
    colors = ["red", "green", "blue"]
    names = ["Setosa", "Versicolor", "Virginica"]

    cmap = ListedColormap(colors)

    # 绘制模型预测区域
    ax.contourf(
        xx, yy, region,
        levels=[-0.5, 0.5, 1.5, 2.5],
        cmap=cmap,
        alpha=0.2
    )

    # 绘制真实样本
    for i in range(3):
        ax.scatter(
            X[y == i, 0],
            X[y == i, 1],
            c=colors[i],
            label=names[i],
            edgecolors="black",
            s=35
        )

    ax.set_xlabel("Petal length (cm)")
    ax.set_ylabel("Petal width (cm)")
    ax.set_title("Observed Flowers and Decision Regions")
    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())
    ax.legend()


# Task 1B：二维分类概率图
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    levels = np.linspace(0, 1, 11)

    for i, ax in enumerate(axes):
        # 提取当前类别的概率
        prob = probabilities[..., i].reshape(xx.shape)

        cf = ax.contourf(
            xx, yy, prob,
            levels=levels,
            cmap="viridis",
            vmin=0,
            vmax=1
        )

        ax.set_title(f"P({class_names[i]})")
        ax.set_xlabel("Petal length (cm)")
        ax.set_ylabel("Petal width (cm)")
        ax.set_xlim(xx.min(), xx.max())
        ax.set_ylim(yy.min(), yy.max())

        ax.figure.colorbar(
            cf,
            ax=ax,
            label="Probability"
        )


# Task 2：三维二分类决策平面
def plot_boundary_3d(ax, model, X, y):
    if X.ndim != 2 or X.shape[1] != 3:
        raise ValueError("Task 2 需要三个输入特征")

    if len(y) != len(X):
        raise ValueError("X 和 y 的样本数量不一致")

    if len(model.classes_) != 2:
        raise ValueError("Task 2 需要二分类模型")

    colors = ["green", "blue"]
    names = ["Versicolor", "Virginica"]

    # 绘制真实样本
    for i, cls in enumerate(model.classes_):
        ax.scatter(
            X[y == cls, 0],
            X[y == cls, 1],
            X[y == cls, 2],
            c=colors[i],
            label=names[i],
            s=35,
            edgecolors="black",
            linewidths=0.5
        )

    # 获取模型权重和偏置
    w = model.coef_[0]
    b = model.intercept_[0]

    if abs(w[2]) < 1e-12:
        raise ValueError("第三个特征的权重过小，无法计算决策平面")

    # 创建前两个特征的坐标网格
    x2_values = np.linspace(
        X[:, 0].min(),
        X[:, 0].max(),
        50
    )

    x3_values = np.linspace(
        X[:, 1].min(),
        X[:, 1].max(),
        50
    )

    x2_grid, x3_grid = np.meshgrid(
        x2_values,
        x3_values
    )

    # 根据决策边界公式计算第三个特征
    x4_grid = -(
        w[0] * x2_grid +
        w[1] * x3_grid +
        b
    ) / w[2]

    # 只保留真实数据范围内的决策平面
    x4_min = X[:, 2].min()
    x4_max = X[:, 2].max()

    x4_grid = np.where(
        (x4_grid >= x4_min) & (x4_grid <= x4_max),
        x4_grid,
        np.nan
    )

    # 绘制三维决策平面
    ax.plot_surface(
        x2_grid,
        x3_grid,
        x4_grid,
        color="gray",
        alpha=0.3,
        edgecolor="none"
    )

    ax.set_xlabel("Sepal width (cm)")
    ax.set_ylabel("Petal length (cm)")
    ax.set_zlabel("Petal width (cm)")
    ax.set_title("3D Decision Boundary")
    ax.legend()


# Task 3：三维分类概率图
def plot_probability_3d(ax, model, X, y):
    # 创建三个特征的探测坐标
    x2_values = np.linspace(
        X[:, 0].min(),
        X[:, 0].max(),
        11
    )

    x3_values = np.linspace(
        X[:, 1].min(),
        X[:, 1].max(),
        15
    )

    x4_values = np.linspace(
        X[:, 2].min(),
        X[:, 2].max(),
        11
    )

    # 生成三维网格
    xx, yy, zz = np.meshgrid(
        x2_values,
        x3_values,
        x4_values,
        indexing="ij"
    )

    # 整理探测点坐标
    probes = np.column_stack([
        xx.ravel(),
        yy.ravel(),
        zz.ravel()
    ])

    # 找到 Virginica 对应的概率列
    class_index = np.where(model.classes_ == 2)[0]

    if len(class_index) == 0:
        raise ValueError("模型中没有 Virginica 类别")

    # 计算探测点的分类概率
    probabilities = model.predict_proba(probes)[:, class_index[0]]

    # 绘制概率分布
    sc = ax.scatter(
        probes[:, 0],
        probes[:, 1],
        probes[:, 2],
        c=probabilities,
        cmap="viridis",
        vmin=0,
        vmax=1,
        s=10,
        alpha=0.45
    )

    # 用空心圆表示真实样本
    ax.scatter(
        X[:, 0],
        X[:, 1],
        X[:, 2],
        facecolors="none",
        edgecolors="black",
        linewidths=0.8,
        s=35,
        label="Observed flowers"
    )

    ax.figure.colorbar(
        sc,
        ax=ax,
        label="P(Virginica)",
        shrink=0.7,
        pad=0.12
    )

    ax.set_xlabel("Sepal width (cm)")
    ax.set_ylabel("Petal length (cm)")
    ax.set_zlabel("Petal width (cm)")
    ax.set_title("3D Probability View")
    ax.legend()


# Task 4：绘制训练过程中的决策区域
def draw_frame(ax, state, grid, shape, X, y, scaler=None):
    # 获取当前阶段的权重和偏置
    W, b = state

    # 使用训练时的标准化参数处理探测点
    if scaler is not None:
        grid_input = scaler.transform(grid)
    else:
        grid_input = grid

    # 计算分类得分和预测类别
    scores = grid_input @ W + b
    region = np.argmax(scores, axis=1).reshape(shape)

    # 恢复坐标网格
    xx = grid[:, 0].reshape(shape)
    yy = grid[:, 1].reshape(shape)

    ax.clear()

    # 绘制当前阶段的分类区域
    plot_regions(ax, xx, yy, region, X, y)

    ax.set_title("Learning Process")

