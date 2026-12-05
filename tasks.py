
"""Complete the four original visualization tasks.
Keep plotting separate from fitting.
"""

import numpy as np
from matplotlib.colors import ListedColormap


# Task #1 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    colors = ["red", "green", "blue"]
    names = ["Setosa", "Versicolor", "Virginica"]

    cmap = ListedColormap(colors)

    # Draw predicted decision regions
    ax.contourf(
        xx, yy, region,
        levels=[-0.5, 0.5, 1.5, 2.5],
        cmap=cmap,
        alpha=0.2
    )

    # Draw observed samples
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


# Task #1 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    levels = np.linspace(0, 1, 11)

    for i, ax in enumerate(axes):
        prob = probabilities[..., i].reshape(xx.shape)

        cf = ax.contourf(
            xx, yy, prob,
            levels=levels,
            cmap="viridis",
            vmin=0,
            vmax=1
        )

        ax.set_title(class_names[i])
        ax.set_xlabel("Petal length (cm)")
        ax.set_ylabel("Petal width (cm)")

        ax.set_xlim(xx.min(), xx.max())
        ax.set_ylim(yy.min(), yy.max())

        ax.figure.colorbar(
            cf,
            ax=ax,
            label="Probability"
        )


# Task #2 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    colors = ["green", "blue"]
    names = ["Versicolor", "Virginica"]

    # Draw observed samples
    for i, cls in enumerate(model.classes_):
        ax.scatter(
            X[y == cls, 0],
            X[y == cls, 1],
            X[y == cls, 2],
            c=colors[i],
            label=names[i],
            s=35
        )

    # Get model coefficients and intercept
    w = model.coef_[0]
    b = model.intercept_[0]

    # Solve the plane along the strongest coefficient
    k = np.argmax(np.abs(w))
    dims = [i for i in range(3) if i != k]

    u = np.linspace(
        X[:, dims[0]].min(),
        X[:, dims[0]].max(),
        50
    )

    v = np.linspace(
        X[:, dims[1]].min(),
        X[:, dims[1]].max(),
        50
    )

    uu, vv = np.meshgrid(u, v)

    coords = [None, None, None]
    coords[dims[0]] = uu
    coords[dims[1]] = vv

    coords[k] = -(
        w[dims[0]] * uu +
        w[dims[1]] * vv + b
    ) / w[k]

    # Draw the decision plane
    ax.plot_surface(
        coords[0],
        coords[1],
        coords[2],
        color="gray",
        alpha=0.3,
        edgecolor="none"
    )

    ax.set_xlabel("Sepal width (cm)")
    ax.set_ylabel("Petal length (cm)")
    ax.set_zlabel("Petal width (cm)")
    ax.set_title("3D Decision Boundary")

    ax.legend()


# Task #3 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    # Create a 3D coordinate grid
    x_grid = np.linspace(
        X[:, 0].min(), X[:, 0].max(), 20
    )

    y_grid = np.linspace(
        X[:, 1].min(), X[:, 1].max(), 20
    )

    z_grid = np.linspace(
        X[:, 2].min(), X[:, 2].max(), 20
    )

    xx, yy, zz = np.meshgrid(
        x_grid, y_grid, z_grid
    )

    # Combine the coordinates
    grid = np.column_stack([
        xx.ravel(),
        yy.ravel(),
        zz.ravel()
    ])

    # Calculate the probability of Virginica
    probabilities = model.predict_proba(grid)[:, 1]

    # Draw probability points
    sc = ax.scatter(
        grid[:, 0],
        grid[:, 1],
        grid[:, 2],
        c=probabilities,
        cmap="viridis",
        vmin=0,
        vmax=1,
        s=10,
        alpha=0.6
    )

    # Add probability colorbar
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


# Task #4 — saved-state learning animation
def draw_frame(ax, state, grid, shape, X, y):
    # Unpack the saved model parameters
    W, b = state

    # Reproduce the original training split and scaler
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    train, val = train_test_split(
        np.arange(len(y)),
        test_size=0.3,
        stratify=y,
        random_state=42
    )

    scaler = StandardScaler().fit(X[train])

    # Standardize probe coordinates
    grid_scaled = scaler.transform(grid)

    # Calculate classification scores
    scores = grid_scaled @ W + b

    # Get predicted classes
    region = np.argmax(
        scores, axis=1
    ).reshape(shape)

    # Restore raw coordinate grids
    xx = grid[:, 0].reshape(shape)
    yy = grid[:, 1].reshape(shape)

    # Clear the previous frame
    ax.clear()

    # Draw current decision regions
    plot_regions(ax, xx, yy, region, X, y)

    ax.set_title("Learning Process")
