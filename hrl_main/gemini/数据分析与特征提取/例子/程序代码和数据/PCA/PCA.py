import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import f
from sklearn.preprocessing import StandardScaler

# 设置中文字体与负号正常显示
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ✅ 标准化函数
def preprocess_data(X):
    scaler = StandardScaler()
    X_norm = scaler.fit_transform(X)
    return X_norm, scaler

# 1. 导入数据
resource_train = pd.read_excel('single_model4.xlsx').values
resource_test = pd.read_excel('single_model4.xlsx').values

# 2. 构造训练集和测试集
Xtrain = resource_train[:528]
Xtest = resource_test[528:, :]


# 3. 标准化处理
Xtrain_std, scaler = preprocess_data(Xtrain)
Xtest_std = scaler.transform(Xtest)

# 4. PCA：计算协方差矩阵并进行特征分解
cov_mat = np.cov(Xtrain_std, rowvar=False)
eig_vals, eig_vecs = np.linalg.eigh(cov_mat)
eig_vals = eig_vals[::-1]
eig_vecs = eig_vecs[:, ::-1]

# 5. 选择主成分数（累计贡献率 ≥ 90%）
total_var = np.sum(eig_vals)
cum_var = np.cumsum(eig_vals) / total_var
num_pc = np.argmax(cum_var >= 0.9) + 1
print(f"选取主成分数量: {num_pc}")

# 可视化累计贡献率
plt.figure(figsize=(8, 4))
plt.plot(range(1, len(cum_var)+1), cum_var, marker='o')
plt.axhline(0.9, color='red', linestyle='--', label='90% 累计贡献率')
plt.xlabel('主成分数量', fontsize=12)
plt.ylabel('累计贡献率', fontsize=12)
plt.title('主成分累计贡献率曲线', fontsize=14)
plt.xticks(fontsize=10)
plt.yticks(fontsize=10)
plt.legend(loc='best', fontsize=10)
plt.grid(True)
plt.tight_layout()
plt.show()

# 6. 提取主成分信息
P = eig_vecs[:, :num_pc]
Lambda = np.diag(eig_vals[:num_pc])
Lambda_inv = np.linalg.pinv(Lambda)  # 更稳健的逆

# 7. 计算 T² 控制限（置信度99.5%）
n = Xtrain.shape[0]
a = num_pc
T2_UCL = a * (n - 1) * f.ppf(0.995, a, n - a) / (n - a)
T2_UCL_adjusted = T2_UCL
print(f"T²控制限: {T2_UCL_adjusted:.4f}")

# 8. 在线监测：计算测试集 T² 统计量
T2 = np.array([
    (x.reshape(1, -1) @ P @ Lambda_inv @ P.T @ x.reshape(-1, 1)).item()
    for x in Xtest_std
])

# 9. 计算误报率与异常点
num_error = np.sum(T2 > T2_UCL_adjusted)
rate_error = num_error / len(T2)
outliers = np.where(T2 > T2_UCL_adjusted)[0]

print("异常样本数：", num_error)
print("误报率：{:.2%}".format(rate_error))
print("异常样本位置：", outliers)

# 10. 绘制 T² 统计量监测图（优化图例位置与字体）
# 10. 绘制 T² 统计量监测图（图例放在图内右上角）
plt.figure(figsize=(12, 5))
plt.plot(T2, marker='o', linestyle='-', label=r'$T^2$Statistic', linewidth=1.5, markersize=5)
plt.axhline(T2_UCL_adjusted, color='red', linestyle='--', linewidth=2, label='Control Limit')
plt.scatter(outliers, T2[outliers], color='red', marker='x', s=100, label='Outlier ')

plt.xlabel('Sample Index', fontsize=12)
plt.ylabel(r'$T^2$Statistic ', fontsize=12)
plt.title(r'Online Monitoring $T^2$Statistic Plot', fontsize=14)

plt.legend(loc='upper right', fontsize=10, frameon=True)  # ✅ 图内右上角
plt.xticks(fontsize=10)
plt.yticks(fontsize=10)
plt.grid(True)
plt.tight_layout()
plt.show()


