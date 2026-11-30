import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def weighted_nearest_neighbor_normalization(X, k=800):
    """
    加权-近邻标准化

    参数:
    X : ndarray, shape (n_samples, n_features)
    k : int, 近邻数量

    返回:
    X_norm, X_mean, X_std
    """
    n_samples, n_features = X.shape
    X_norm = np.zeros_like(X)
    X_mean = np.zeros_like(X)
    X_std = np.zeros_like(X)

    for i in range(n_samples):
        distances = np.linalg.norm(X - X[i], axis=1)
        idx = np.argsort(distances)
        neighbors = X[idx[1:k + 1]]

        weights = np.exp(-distances[idx[1:k + 1]])
        weights /= np.sum(weights)

        mean_w = np.sum(weights[:, None] * neighbors, axis=0)
        std_w = np.sqrt(np.sum(weights[:, None] * (neighbors - mean_w) ** 2, axis=0))
        std_w = np.where(std_w == 0, 1e-8, std_w)

        X_norm[i] = (X[i] - mean_w) / std_w
        X_mean[i] = mean_w
        X_std[i] = std_w

    return X_norm, X_mean, X_std


def remove_large_values(X, threshold=2):
    """
    移除数据中大于指定阈值的异常值

    参数:
    X : ndarray, shape (n_samples, n_features)
    threshold : float, 超过该阈值的值将被删除

    返回:
    X_cleaned : ndarray, 清理后的数据
    """
    mask = np.all(np.abs(X) <= threshold, axis=1)
    return X[mask]


# ================================
# ✅ 加载数据、标准化、清理、导出
# ================================
file_path = "multi_model.xlsx"  # 替换为你的文件路径
sheet_name = 0  # 默认读取第一个sheet

# 读取 Excel 数据
df = pd.read_excel(file_path, sheet_name=sheet_name)
data = df.values

# 执行 WNN 标准化
k = 800
X_norm, X_mean, X_std = weighted_nearest_neighbor_normalization(data, k=k)

# 清理异常值（±30范围内保留）
X_norm_cleaned = remove_large_values(X_norm, threshold=2)

# 构建 DataFrame 保存结果
df_norm = pd.DataFrame(X_norm_cleaned, columns=[f"{col}_norm" for col in df.columns[:X_norm.shape[1]]])

# 保存为 Excel 文件
output_file = "standardized_Multi_model.xlsx"
df_norm.to_excel(output_file, index=False)

print(f"✅ 标准化并清理完成，结果已保存为 {output_file}")
