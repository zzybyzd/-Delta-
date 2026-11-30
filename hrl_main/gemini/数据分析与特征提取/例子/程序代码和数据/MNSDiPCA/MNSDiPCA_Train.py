import numpy as np
import pandas as pd
from itertools import combinations
from sklearn.preprocessing import StandardScaler
import joblib
import matplotlib.pyplot as plt
import os
plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置支持中文字体：黑体 SimHei
plt.rcParams['axes.unicode_minus'] = False    # 正常显示负号

##########################################
# 0️⃣ 第一次归一化
##########################################
def preprocess_data(X):
    scaler = StandardScaler()
    X_norm = scaler.fit_transform(X)
    return X_norm, scaler

##########################################
# 1️⃣ 非线性特征映射
##########################################
def nonlinear_feature_mapping(X):
    N, m = X.shape
    features = []
    for i in range(m):
        features.append(X[:, i] ** 2)
    for i, j in combinations(range(m), 2):
        features.append(X[:, i] * X[:, j])
    for i in range(m):
        features.append(X[:, i])
    return np.column_stack(features)

##########################################
# 2️⃣ 动态潜变量矩阵 Z
##########################################
def compute_dynamic_latent_variables(X_phi, s):
    N, M = X_phi.shape
    Z_list = []
    for j in range(1, s + 1):
        Z_list.append(X_phi[j:N - s + j, :])
    return np.hstack(Z_list)

##########################################
# 3️⃣ ADMM 优化求解
##########################################
def compute_Z(X_phi, s):
    N, M = X_phi.shape
    Z = np.hstack([X_phi[j:N - s + j, :] for j in range(1, s + 1)])  # Z ∈ ℝ^{N-s × M*s}
    X_target = X_phi[s:, :]  # X_phi^{(s+1)}
    return Z, X_target

def kronecker(beta, w):
    """计算 beta ⊗ w ∈ ℝ^{Ms}"""
    return np.concatenate([beta[i] * w for i in range(len(beta))], axis=0).reshape(-1, 1)

def compute_objective(X_target, Z, w, beta, D, lambda_1):
    beta_kron_w = np.concatenate([beta[i] * w for i in range(len(beta))], axis=0).reshape(-1, 1)
    term1 = -w.T @ (X_target.T @ (Z @ beta_kron_w))
    term2 = lambda_1 * (beta.T @ D @ beta)
    return (term1 + term2).item()

def nsdipca_admm(X_phi, s=3, lambda_1=0.1, rho_w=1.0, rho_beta=1.0, max_iter=500, tol=1e-5, eps=1e-6, show_curve=True):
    N, M = X_phi.shape
    Z, X_target = compute_Z(X_phi, s)
    Ms = M * s

    w = np.random.randn(M, 1)
    beta = np.random.randn(s, 1)
    z_w = w.copy(); u_w = np.zeros_like(w)
    z_beta = beta.copy(); u_beta = np.zeros_like(beta)
    D = np.eye(s)

    obj_vals = []

    for it in range(max_iter):
        # Step 1: update w
        G_beta = np.zeros((M, M))
        for j in range(s):
            X_j = X_phi[(s - j - 1):(N - j - 1), :]
            G_beta += beta[j, 0] * (X_target.T @ X_j)

        A_w = 2 * (G_beta + G_beta.T) - 2 * rho_w * np.eye(M)
        b_w = 2 * rho_w * (u_w - z_w)

        # 使用伪逆来处理奇异矩阵
        w_new = np.linalg.pinv(A_w + 1e-6 * np.eye(M)) @ b_w  # 正则化

        z_w_new = w_new + u_w
        norm_z_w = np.linalg.norm(z_w_new)
        z_w_new /= norm_z_w if norm_z_w > 1e-12 else 1.0
        u_w_new = u_w + w_new - z_w_new

        # Step 2: update beta
        kron_block = np.vstack([w_new for _ in range(s)])
        vec = (X_target.T @ Z).T @ w_new
        gradient_beta = 0.5 * (kron_block.T @ vec).reshape(-1, 1)
        A_beta = lambda_1 * D + rho_beta * np.eye(s)
        b_beta = gradient_beta + rho_beta * (z_beta - u_beta)
        beta_new = np.linalg.solve(A_beta, b_beta)

        z_beta_new = beta_new + u_beta
        norm_z_beta = np.linalg.norm(z_beta_new)
        z_beta_new /= norm_z_beta if norm_z_beta > 1e-12 else 1.0
        u_beta_new = u_beta + beta_new - z_beta_new

        # Step 3: update D
        D_new = np.diag(1 / (np.abs(beta_new.flatten()) + eps))

        # Step 4: 记录目标函数值
        obj_val = compute_objective(X_target, Z, w_new, beta_new, D, lambda_1)
        obj_vals.append(obj_val)

        # 收敛判断
        if np.linalg.norm(w_new - w) < tol and np.linalg.norm(beta_new - beta) < tol:
            break

        # 变量更新
        w, beta = w_new, beta_new
        z_w, u_w = z_w_new, u_w_new
        z_beta, u_beta = z_beta_new, u_beta_new
        D = D_new
    if show_curve:
        iterations_to_show = 400
        if len(obj_vals) > iterations_to_show:
            display_vals = obj_vals[-iterations_to_show:]
            iterations = np.arange(len(obj_vals) - iterations_to_show, len(obj_vals))
        else:
            display_vals = obj_vals
            iterations = np.arange(len(obj_vals))
        plt.figure(figsize=(6, 4))
        plt.plot(iterations, display_vals, marker='o')
        plt.title("ADMM Objective Convergence (Last 400 Iterations)")
        plt.xlabel("Iteration")
        plt.ylabel("Objective Value")
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    return w.flatten(), beta.flatten()


##########################################
# 4️⃣ 计算加载向量 p_g
##########################################
def compute_loading_vector(X_phi, w_g):
    w_g = w_g.reshape(-1, 1)
    numerator = X_phi.T @ (X_phi @ w_g)
    denominator = (w_g.T @ (X_phi.T @ (X_phi @ w_g)))[0, 0]
    if abs(denominator) < 1e-12:
        denominator = 1e-12
    p_g = numerator / denominator
    return p_g.flatten()

##########################################
# 5️⃣ 正交化
##########################################
def orthogonalize_X_phi(X_phi, t_g, p_g):
    return X_phi - t_g @ p_g.reshape(1, -1)

##########################################
# 6️⃣ 提取多个动态潜变量
##########################################
def extract_dynamic_components(X_phi, s, l):
    W_list, P_list, T_list, Beta_list = [], [], [], []
    X_phi_current = X_phi.copy()

    for g in range(l):
        w_g, beta_g = nsdipca_admm(X_phi_current, s)
        M = X_phi_current.shape[1]
        if w_g.size != M:
            w_g_agg = np.mean(w_g.reshape(s, M), axis=0)
        else:
            w_g_agg = w_g
        W_list.append(w_g_agg)
        Beta_list.append(beta_g[:s].flatten())  # 仅保留每个主成分的 s 个动态系数
        p_g = compute_loading_vector(X_phi_current, w_g_agg)
        P_list.append(p_g)
        t_g = X_phi_current @ w_g_agg.reshape(-1, 1)
        T_list.append(t_g.flatten())
        X_phi_current = orthogonalize_X_phi(X_phi_current, t_g, p_g)

    W = np.column_stack(W_list)
    P = np.column_stack(P_list)
    T = np.column_stack(T_list)
    return W, P, T, Beta_list

##########################################
# 7️⃣ 主函数：NSDiPCA 训练主入口
##########################################
def nsdipca_main_auto_l(X, s=3, max_l=6, threshold=0.99, show_var_plot=True):
    """
    自动选择主成分个数 l，使累计方差贡献率 ≥ threshold（默认 0.9）
    :param X: 原始数据
    :param s: 动态阶数
    :param max_l: 最大主成分数搜索上限
    :param threshold: 累计贡献率阈值（如0.9）
    :param show_var_plot: 是否绘制累计贡献率曲线
    :return: W, P, T, scaler_phi, Beta_list, 最佳主成分数 l
    """
    X_phi = nonlinear_feature_mapping(X)
    scaler_phi = StandardScaler()
    X_phi = scaler_phi.fit_transform(X_phi)
    X_phi = np.clip(X_phi, -1e4, 1e4)

    # 提取最大主成分数量
    W, P, T, Beta_list = extract_dynamic_components(X_phi, s, max_l)

    # 计算主成分方差
    eigen_vals = np.var(T, axis=0)
    cum_var_ratio = np.cumsum(eigen_vals) / np.sum(eigen_vals)

    # 自动确定 l
    l_opt = np.argmax(cum_var_ratio >= threshold) + 1

    if show_var_plot:
        plt.figure(figsize=(6, 4))
        plt.plot(cum_var_ratio, marker='o', label='累计贡献率')
        plt.axhline(threshold, color='r', linestyle='--', label=f'{int(threshold*100)}% 阈值')
        plt.xlabel('主成分数')
        plt.ylabel('累计贡献率')
        plt.title('累计贡献率 vs 主成分数')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    # 截取前 l_opt 个主成分
    W = W[:, :l_opt]
    P = P[:, :l_opt]
    T = T[:, :l_opt]
    Beta_list = Beta_list[:l_opt]

    return W, P, T, scaler_phi, Beta_list, l_opt

##########################################
# 8️⃣ 保存模型
##########################################
def save_model(W, P, T, Beta_list, scaler0, scaler_phi, prefix="nsdipca_model"):
    np.save(f"{prefix}_W.npy", W)
    np.save(f"{prefix}_P.npy", P)
    np.save(f"{prefix}_T.npy", T)
    np.save(f"{prefix}_Beta.npy", np.array(Beta_list))
    joblib.dump(scaler0, f"{prefix}_scaler0.pkl")
    joblib.dump(scaler_phi, f"{prefix}_scaler_phi.pkl")
    print("✅ 模型参数和归一化器已保存。")

##########################################
# 9️⃣ 主流程测试入口
##########################################
if __name__ == "__main__":
    np.random.seed(42)
    excel_file = "standardized_Multi_model.xlsx"
    df = pd.read_excel(excel_file, engine="openpyxl")
    X_raw = df.iloc[:2050, :].values  # 原始数据 (N, m)

    # 第一次归一化
    X_norm, scaler0 = preprocess_data(X_raw)

    # 自动选择 l
    s = 3
    W, P, T, scaler_phi, Beta_list, l_opt = nsdipca_main_auto_l(X_norm, s=s)

    print(f"最优 l = {l_opt}")
    print("W shape:", W.shape)
    print("P shape:", P.shape)
    print("T shape:", T.shape)

    # 保存模型
    save_model(W, P, T, Beta_list, scaler0, scaler_phi)
