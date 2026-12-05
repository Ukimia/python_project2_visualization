
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.datasets import load_iris
from matplotlib.animation import FuncAnimation, PillowWriter

from tasks import draw_frame


# Load Iris dataset
iris = load_iris()
X = iris.data[:, 2:4]
y = iris.target


# Load saved training states
data = np.load("data/learning_states.npz")
weights = data["weights"]
biases = data["biases"]


# Create coordinate grids
x_min = X[:, 0].min() - 0.5
x_max = X[:, 0].max() + 0.5

y_min = X[:, 1].min() - 0.5
y_max = X[:, 1].max() + 0.5

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 160),
    np.linspace(y_min, y_max, 120)
)

grid = np.column_stack([
    xx.ravel(),
    yy.ravel()
])

shape = xx.shape


# Create figure
fig, ax = plt.subplots(figsize=(8, 6))


# Update each animation frame
def update(frame):
    state = (weights[frame], biases[frame])

    draw_frame(ax, state, grid, shape, X, y)

    ax.set_title(f"Learning Process - Epoch {frame}")


# Select animation frames
frames = range(0, len(weights), 5)


# Create animation
ani = FuncAnimation(
    fig,
    update,
    frames=frames,
    interval=150,
    repeat=True
)


# Create output directory
Path("outputs").mkdir(exist_ok=True)


# Save animation
ani.save(
    "outputs/learning_animation.gif",
    writer=PillowWriter(fps=7),
    dpi=100
)

plt.close(fig)

print("Animation saved: outputs/learning_animation.gif")
