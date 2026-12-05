import matplotlib.pyplot as plt

x = [1, 2, 3, 4, 5]
y = [2, 4, 3, 6, 5]

plt.figure(figsize=(6, 4))

plt.scatter(x, y, c='blue', s=80)

plt.title("My First Scatter Plot")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True)

plt.show()