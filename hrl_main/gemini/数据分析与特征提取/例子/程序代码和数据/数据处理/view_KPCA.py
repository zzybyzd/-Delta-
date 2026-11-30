import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
import matplotlib.pyplot as plt

# 设置中文字体为黑体，并正常显示负号
plt.rcParams['font.sans-serif'] = ['SimHei']  # 或者 'Microsoft YaHei'
plt.rcParams['axes.unicode_minus'] = False
# 1. 数据生成（示例数据为非线性可分的双月形）
X, y = make_moons(n_samples=100, noise=0.05, random_state=42)


# 2. RBF核函数定义
def rbf_kernel(X, gamma=15):
    sq_dists = -2 * np.dot(X, X.T) + np.sum(X ** 2, axis=1)[:, np.newaxis] + np.sum(X ** 2, axis=1)
    K = np.exp(-gamma * sq_dists)
    return K


# 3. 对核矩阵进行中心化
def center_kernel(K):
    N = K.shape[0]
    one_n = np.ones((N, N)) / N
    K_centered = K - one_n @ K - K @ one_n + one_n @ K @ one_n
    return K_centered


# 4. 执行KPCA步骤：特征值分解
def kernel_pca(X, n_components=2, gamma=15):
    K = rbf_kernel(X, gamma)
    K_centered = center_kernel(K)

    # 特征值分解
    eigvals, eigvecs = np.linalg.eigh(K_centered)

    # 降序排列特征值和特征向量
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]

    # 选取前n个主成分，归一化每个特征向量
    alphas = eigvecs[:, :n_components]
    lambdas = eigvals[:n_components]

    return alphas * np.sqrt(1 / lambdas), lambdas


# 5. 执行KPCA
X_kpca, eigvals = kernel_pca(X, n_components=2, gamma=15)

# 6. 可视化
plt.figure(figsize=(8, 4))
plt.subplot(1, 2, 1)
plt.title("Original Input Space")
plt.scatter(X[:, 0], X[:, 1], c=y)
plt.xlabel("X1");
plt.ylabel("X2")

plt.subplot(1, 2, 2)
plt.title("KPCA Output Space (PC1-PC2)")
plt.scatter(X_kpca[:, 0], X_kpca[:, 1], c=y)
plt.xlabel("PC1");
plt.ylabel("PC2")
plt.tight_layout()
plt.show()
