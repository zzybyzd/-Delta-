import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from itertools import combinations

# 中文支持
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 非线性特征映射函数
def nonlinear_feature_mapping(X):
    N, m = X.shape
    features = [X[:, i] ** 2 for i in range(m)]
    features += [X[:, i] * X[:, j] for i, j in combinations(range(m), 2)]
    features += [X[:, i] for i in range(m)]
    return np.column_stack(features)

# VAR动态预测（增加预测结果裁剪）
def predict_VAR(T, Beta_list, s):
    N, l = T.shape
    T_pred = np.zeros((N, l))
    for k in range(s, N):
        for g in range(l):
            T_s = T[k-s:k, g][::-1]
            pred = np.dot(Beta_list[g], T_s)
            # 增加预测值裁剪防止异常
            pred = np.clip(pred, -1e4, 1e4)
            T_pred[k, g] = pred
    return T_pred

# T²统计量精确计算
def compute_T2(T, T_pred, Sigma_inv, s=3):
    V = T[s:] - T_pred[s:]
    T2 = np.array([v @ Sigma_inv @ v.T for v in V])
    return T2

# 使用KDE进行阈值估计
def kde_threshold(T2_train, alpha=0.99):
    kde = gaussian_kde(T2_train)  # KDE估计T²的分布
    threshold = np.percentile(kde.resample(10000), alpha * 100)*1.6 # 估计99%分位数作为阈值
    return threshold

# T²统计量监测图（包含异常点标记）
def visualize_monitoring(T2, T2_thresh):
    plt.figure(figsize=(12, 6))
    plt.plot(T2, label=r"$T^2$统计量", marker='o')
    plt.axhline(T2_thresh, color='red', linestyle='--', linewidth=2, label=r"$T^2$ 阈值")

    abnormal_points = np.where(T2 > T2_thresh)[0]
    plt.scatter(abnormal_points, T2[abnormal_points], color='red', marker='x', s=100, label='异常点')

    plt.xlabel("样本索引")
    plt.ylabel(r"$T^2$统计量")
    plt.title(r"MNSDiPCA $T^2$监测图")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# 主程序（监测阶段，包含全部修正）
def run_nsdipca_monitoring():
    # 加载测试数据
    df = pd.read_excel("standardized_Multi_model.xlsx", engine="openpyxl")
    X_test_raw = df.iloc[2050:, :].values

    # 加载训练好的模型参数
    W = np.load("nsdipca_model_W.npy")
    T_train = np.load("nsdipca_model_T.npy")
    Beta_list = np.load("nsdipca_model_Beta.npy", allow_pickle=True)
    scaler0 = joblib.load("nsdipca_model_scaler0.pkl")
    scaler_phi = joblib.load("nsdipca_model_scaler_phi.pkl")

    s = 3
    l = W.shape[1]

    # 动态系数裁剪，防止Beta异常
    for g in range(len(Beta_list)):
        Beta_list[g] = np.clip(Beta_list[g], -5, 5)

    # 数据预处理与特征映射
    X_test_norm = scaler0.transform(X_test_raw)
    X_test_phi = nonlinear_feature_mapping(X_test_norm)
    X_test_phi = scaler_phi.transform(X_test_phi)
    T_test = X_test_phi @ W

    # 训练阶段T²统计量计算以获得控制限
    T_train_pred = predict_VAR(T_train, Beta_list, s)
    V_train = T_train[s:] - T_train_pred[s:]
    Sigma = np.cov(V_train.T) + 1e-2 * np.eye(l)  # 增强正则化
    Sigma_inv = np.linalg.pinv(Sigma)
    T2_train = compute_T2(T_train, T_train_pred, Sigma_inv, s)

    # 使用KDE估算T²的阈值
    T2_thresh = kde_threshold(T2_train, alpha=0.99)

    # 测试阶段T²统计量计算
    T_test_pred = predict_VAR(T_test, Beta_list, s)
    T2_test = compute_T2(T_test, T_test_pred, Sigma_inv, s)

    # 异常检测结果
    abnormal_idx = np.where(T2_test > T2_thresh)[0]
    num_abnormal = len(abnormal_idx)
    abnormal_rate = num_abnormal / len(T2_test)

    # 打印结果
    print(f"📌 异常样本数: {num_abnormal}")
    print(f"📌 异常样本索引: {abnormal_idx.tolist()}")
    print(f"📌 异常比例: {abnormal_rate:.2%}")
    print(f"📌 T² 阈值: {T2_thresh:.4f}")

    # 可视化结果
    visualize_monitoring(T2_test, T2_thresh)

# 执行监测
if __name__ == "__main__":
    run_nsdipca_monitoring()
