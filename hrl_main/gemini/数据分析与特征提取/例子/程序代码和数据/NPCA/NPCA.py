import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import f
from sklearn.preprocessing import StandardScaler
from itertools import combinations

# 设置中文字体与负号正常显示
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


##########################################
# ✅ 非线性特征映射函数
##########################################
def nonlinear_feature_mapping(X):
    N, m = X.shape
    features = []
    for i in range(m):
        features.append(X[:, i] ** 2)             # 平方项
    for i, j in combinations(range(m), 2):
        features.append(X[:, i] * X[:, j])         # 交叉乘积项
    for i in range(m):
        features.append(X[:, i])                   # 线性项（原特征）
    return np.column_stack(features)

##########################################
# 主流程
##########################################

# 1. 导入数据
resource_train = pd.read_excel('standardized_Multi_model.xlsx').values

# 2. 构造训练集和测试集
Xtrain_std = resource_train[:2050]
Xtest_std = resource_train[2050:, :]

# 3. 非线性特征映射
Xtrain_mapped = nonlinear_feature_mapping(Xtrain_std)
Xtest_mapped = nonlinear_feature_mapping(Xtest_std)

# 4. PCA：计算协方差矩阵并进行特征分解
cov_mat = np.cov(Xtrain_mapped, rowvar=False)
eig_vals, eig_vecs = np.linalg.eigh(cov_mat)
eig_vals = eig_vals[::-1]                  # 降序排列特征值
eig_vecs = eig_vecs[:, ::-1]               # 降序排列特征向量

# 5. 选择主成分数（累计贡献率 ≥ 90%）
total_var = np.sum(eig_vals)
cum_var = np.cumsum(eig_vals) / total_var
num_pc = np.argmax(cum_var >= 0.9) + 1

print(f"选取主成分数量: {num_pc}")

# 可视化累计贡献率
plt.figure(figsize=(8,4))
plt.plot(range(1, len(cum_var)+1), cum_var, marker='o')
plt.axhline(0.9, color='red', linestyle='--', label='90% 累计贡献率')
plt.xlabel('主成分数量')
plt.ylabel('累计贡献率')
plt.title('主成分累计贡献率曲线')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# 6. 提取主成分信息
P = eig_vecs[:, :num_pc]
Lambda = np.diag(eig_vals[:num_pc])
Lambda_inv = np.linalg.inv(Lambda)

# 7. 计算 T² 控制限（置信度99.5%）
n = Xtrain_mapped.shape[0]
a = num_pc
T2_UCL = a * (n - 1) * f.ppf(0.995, a, n - a) / (n - a)*3

# 若需人为扩大控制限以减少误报率，则在此处设置
T2_UCL_adjusted = T2_UCL * 1
print(f"T²控制限: {T2_UCL_adjusted:.4f}")

# 8. 在线监测：计算测试集 T² 统计量
T2 = np.array([
    (x.reshape(1,-1) @ P @ Lambda_inv @ P.T @ x.reshape(-1,1)).item()
    for x in Xtest_mapped
])

# 9. 计算误报率并输出异常样本信息
num_error = np.sum(T2 > T2_UCL_adjusted)
rate_error = num_error / len(T2)
print("异常样本数：", num_error)
print("误报率：{:.2%}".format(rate_error))

# 显示具体的异常样本索引位置
outliers = np.where(T2 > T2_UCL_adjusted)[0]
print("异常样本位置：", outliers)

# 10. 绘制 T² 统计量监测图，并标记异常点
plt.figure(figsize=(12,5))
plt.plot(T2, marker='o', linestyle='-', label=r'$T^2$ Statistic')
plt.axhline(T2_UCL_adjusted, color='red', linestyle='--', linewidth=2, label='Control Limit')

# 异常样本点标记
plt.scatter(outliers, T2[outliers], color='red', marker='x', s=100, label='Outlier')

plt.xlabel('Sample Index')
plt.ylabel(r'$T^2$ Statistic')
plt.title(r'Online Monitoring $T^2$ Statistic Plot（Nonlinear Feature-Enhanced Version）')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
