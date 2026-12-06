import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from matplotlib.animation import FuncAnimation, PillowWriter

from tasks import draw_frame


# ==============================
# 1. 设置项目文件路径
# ==============================

# 获取当前文件所在的项目目录
PROJECT_DIR = Path(__file__).resolve().parent

# 设置训练状态文件和动画输出路径
DATA_FILE = PROJECT_DIR / "data" / "learning_states.npz"
OUTPUT_DIR = PROJECT_DIR / "outputs"
GIF_FILE = OUTPUT_DIR / "learning_animation.gif"


# ==============================
# 2. 读取数据集
# ==============================

# 加载 Iris 鸢尾花数据集
iris = load_iris()

# 选取花瓣长度和花瓣宽度两个特征
X = iris.data[:, 2:4]
y = iris.target

# 获取类别名称
class_names = iris.target_names

print("数据集形状：", X.shape)
print("类别数量：", len(class_names))


# ==============================
# 3. 检查并读取训练状态
# ==============================

# 检查训练状态文件是否存在
if not DATA_FILE.exists():
    raise FileNotFoundError(
        f"找不到训练状态文件：{DATA_FILE}"
    )

# 读取保存的权重和偏置
with np.load(DATA_FILE) as data:
    weights = data["weights"].copy()
    biases = data["biases"].copy()

# 检查数组维度
if weights.ndim != 3:
    raise ValueError("weights 必须是三维数组")

if biases.ndim != 2:
    raise ValueError("biases 必须是二维数组")

# 检查训练阶段数量是否一致
if weights.shape[0] != biases.shape[0]:
    raise ValueError("权重和偏置的训练阶段数量不一致")

# 检查特征数量和类别数量
if weights.shape[1:] != (X.shape[1], len(class_names)):
    raise ValueError("权重数组的特征数量或类别数量不正确")

if biases.shape[1] != len(class_names):
    raise ValueError("偏置数组的类别数量不正确")

# 检查是否存在无效数值
if not np.all(np.isfinite(weights)):
    raise ValueError("权重中存在无效数值")

if not np.all(np.isfinite(biases)):
    raise ValueError("偏置中存在无效数值")

# 输出训练参数信息
print("权重数组形状：", weights.shape)
print("偏置数组形状：", biases.shape)
print("训练阶段数量：", len(weights))


# ==============================
# 4. 准备标准化参数
# ==============================

# 按照 main.py 中相同的方式划分数据集
train, val = train_test_split(
    np.arange(len(y)),
    test_size=0.3,
    stratify=y,
    random_state=42
)

# 使用训练集拟合标准化器
scaler = StandardScaler().fit(X[train])

# 输出标准化参数
print("标准化均值：", scaler.mean_)
print("标准化标准差：", scaler.scale_)


# ==============================
# 5. 创建二维坐标网格
# ==============================

# 根据真实数据范围设置绘图边界
x_min = X[:, 0].min() - 0.5
x_max = X[:, 0].max() + 0.5

y_min = X[:, 1].min() - 0.5
y_max = X[:, 1].max() + 0.5

# 创建二维坐标网格
xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 160),
    np.linspace(y_min, y_max, 120)
)

# 将网格整理为模型输入格式
grid = np.column_stack([
    xx.ravel(),
    yy.ravel()
])

# 保存网格形状
shape = xx.shape

print("绘图网格形状：", shape)
print("探测点数量：", len(grid))


# ==============================
# 6. 创建动画画布
# ==============================

fig, ax = plt.subplots(figsize=(8, 6))


# ==============================
# 7. 定义动画更新函数
# ==============================

def update(frame):

    # 读取当前训练阶段的权重和偏置
    state = (
        weights[frame],
        biases[frame]
    )

    # 绘制当前阶段的决策区域
    draw_frame(
        ax,
        state,
        grid,
        shape,
        X,
        y,
        scaler=scaler
    )

    # 显示当前训练阶段
    ax.set_title(
        f"Learning Process - Epoch {frame}"
    )

    return []


# ==============================
# 8. 选择动画帧
# ==============================

# 每隔5个训练阶段选取一帧
frames = list(range(0, len(weights), 5))

# 确保最后一个训练阶段也被展示
if frames[-1] != len(weights) - 1:
    frames.append(len(weights) - 1)

print("动画帧数：", len(frames))
print("第一帧：", frames[0])
print("最后一帧：", frames[-1])


# ==============================
# 9. 创建动画
# ==============================

ani = FuncAnimation(
    fig,
    update,
    frames=frames,
    interval=150,
    repeat=True,
    blit=False
)


# ==============================
# 10. 保存动画
# ==============================

# 创建输出文件夹
OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# 保存为 GIF 文件
ani.save(
    str(GIF_FILE),
    writer=PillowWriter(fps=7),
    dpi=100
)

# 关闭绘图窗口
plt.close(fig)


# ==============================
# 11. 输出运行结果
# ==============================

print("--------------------------------")
print("学习过程动画生成成功！")
print("保存位置：", GIF_FILE)
print("总训练阶段：", len(weights))
print("动画总帧数：", len(frames))
print("Unfinished animation tasks: 0")
print("--------------------------------")
