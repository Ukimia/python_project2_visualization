# Iris 数据集分类结果可视化

## 1. 项目简介

本项目是深圳大学《Python程序设计》课程的实验项目，主要使用 NumPy、Matplotlib 和 Scikit-learn，对 Iris（鸢尾花）数据集进行分类及结果可视化。

项目使用逻辑回归（Logistic Regression）和随机森林（Random Forest）两种分类模型，通过二维决策区域、分类概率分布、三维决策平面和学习过程动画等方式展示模型的分类结果。

项目共完成四项主要任务：

- Task 1：二维决策区域与分类概率可视化
- Task 2：三维分类决策平面
- Task 3：三维分类概率可视化
- Task 4：模型学习过程动画

## 2. 实验环境

| 项目 | 版本 |
|---|---|
| 操作系统 | Windows 11 |
| Python | 3.13.6 |
| NumPy | 2.3.5 |
| Matplotlib | 3.10.8 |
| Scikit-learn | 1.8.0 |

## 3. 项目结构

```text
python_project2_visualization/
│
├── main.py
├── tasks.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── learning_states.npz
│   └── accuracy_history.csv
│
└── outputs/
    ├── logistic_regions.png
    ├── logistic_probabilities.png
    ├── forest_regions.png
    ├── forest_probabilities.png
    ├── boundary_3d.png
    ├── probability_3d.png
    └── learning_animation.gif
```

其中，main.py 负责数据加载、模型训练及各项任务的调用；tasks.py 实现主要绘图功能；data 文件夹保存学习过程所需的模型参数；outputs 文件夹用于保存实验生成的图片和动画。

## 4. 安装与运行

### 4.1 安装依赖

在项目根目录打开终端，执行：

```bash
python -m pip install -r requirements.txt
```

### 4.2 运行项目

执行以下命令：

```bash
python main.py --completed
```

程序将加载 Iris 数据集，完成模型训练、分类结果计算及相应的可视化任务。

实验所需的学习状态数据应提前放置在 data 文件夹中。

## 5. 实验任务与实现

### Task 1：二维决策区域与分类概率可视化

选取 Iris 数据集中的花瓣长度（Petal Length）和花瓣宽度（Petal Width）作为输入特征，将数据划分为训练集和验证集，其中验证集占30%。

分别训练逻辑回归和随机森林模型，并计算验证集准确率。

使用 Matplotlib 绘制两种模型的二维决策区域图，以及三个类别各自的分类概率分布图。

生成文件：

- logistic_regions.png
- forest_regions.png
- logistic_probabilities.png
- forest_probabilities.png

### Task 2：三维分类决策平面

选取 Versicolor 和 Virginica 两个类别，使用萼片宽度（Sepal Width）、花瓣长度和花瓣宽度三个特征训练二分类逻辑回归模型。

根据模型权重和偏置计算决策边界，并使用三维图形展示两个类别的样本分布及分类平面。

生成文件：

- boundary_3d.png

### Task 3：三维分类概率可视化

使用 Task 2 中训练的二分类模型，在三个特征构成的三维空间中生成预测网格。

通过 predict_proba() 计算各网格位置属于 Virginica 类别的概率，并使用颜色映射展示概率变化。

生成文件：

- probability_3d.png

### Task 4：模型学习过程动画

读取 data 文件夹中保存的模型权重和偏置参数，按照不同训练阶段计算分类结果。

通过 Matplotlib 的 FuncAnimation() 生成连续图像帧，展示训练过程中二维分类区域的变化，并使用 PillowWriter 保存为 GIF 动画。

生成文件：

- learning_animation.gif

## 6. 实验结果

### 6.1 模型准确率

两种模型在验证集上的分类准确率如下：

| 模型 | 验证集准确率 |
|---|---:|
| 逻辑回归 | 0.9111 |
| 随机森林 | 0.9556 |

在本次实验的数据划分和参数设置下，随机森林的验证集准确率比逻辑回归高约4.45个百分点。

### 6.2 可视化结果

Task 1 展示了两种模型在二维特征空间中的分类区域及预测概率。

Task 2 和 Task 3 从三维角度展示了二分类模型的决策边界和概率变化。

Task 4 通过动画展示了模型在不同训练阶段的分类区域变化。

所有实验图片和动画均保存在 outputs 文件夹中。

## 7. 实验分析

逻辑回归通过线性决策边界完成分类，其二维分类区域相对平滑；随机森林通过多棵决策树进行预测，形成的决策区域具有较明显的阶梯状特征。

在本次实验中，随机森林取得了更高的验证集准确率，但这一结果仅反映当前数据划分和模型参数下的表现。

三维可视化进一步展示了两个类别在不同特征组合下的分布情况。概率图则反映了模型在不同位置的预测置信程度，为观察类别交界区域提供了另一种方式。

## 8. 实验说明

本项目基于课程提供的实验框架完成，并在此基础上实现和调试相关绘图函数及学习过程动画。

实验过程中使用 AI 工具辅助理解代码、分析报错和检查实现结果，最终结果以实际运行程序生成的输出为准。

