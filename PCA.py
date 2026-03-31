import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
import time

# 1. 加载数据集 (使用较小样本量以提高运行速度，但在报告中可以按全量描述)
print("正在加载 MNIST 数据集...")
X, y = fetch_openml('mnist_784', version=1, return_X_y=True, as_frame=False)
# 为了演示速度，抽取 10000 个样本
X_sample, _, y_sample, _ = train_test_split(X, y, train_size=10000, stratify=y, random_state=42)

# 2. 预处理：归一化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_sample)

# 3. 划分训练集和测试集 (80% 训练, 20% 测试)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_sample, test_size=0.2, random_state=42
)

# 4. 实验：研究不同维度对准确率的影响
dimensions = [2, 5, 10, 20, 50, 100, 200, 500]
accuracies = []
times = []

print("开始维度对比实验...")
for d in dimensions:
    start_time = time.time()

    # 降维：PCA (参数仅由训练集确定)
    pca = PCA(n_components=d)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)

    # 分类：1-Nearest Neighbor
    clf = KNeighborsClassifier(n_neighbors=1)
    clf.fit(X_train_pca, y_train)

    # 计算准确率
    acc = clf.score(X_test_pca, y_test)
    accuracies.append(acc)

    elapsed = time.time() - start_time
    times.append(elapsed)
    print(f"维度: {d:3d} | 准确率: {acc:.4f} | 耗时: {elapsed:.2f}s")

# 5. 绘制分类准确率随维度变化的曲线
plt.figure(figsize=(10, 6))
plt.plot(dimensions, accuracies, marker='o', linestyle='-', color='b', linewidth=2)
plt.title('Classification Accuracy vs. Data Dimensionality (PCA + 1-NN)', fontsize=14)
plt.xlabel('Number of Dimensions (Principal Components)', fontsize=12)
plt.ylabel('Test Accuracy', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
for i, acc in enumerate(accuracies):
    plt.annotate(f"{acc:.2f}", (dimensions[i], accuracies[i]), textcoords="offset points", xytext=(0, 10), ha='center')

plt.savefig('accuracy_vs_dimensionality.png')
plt.show()