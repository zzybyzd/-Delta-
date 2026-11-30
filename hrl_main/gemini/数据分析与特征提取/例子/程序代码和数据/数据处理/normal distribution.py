import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import skew, kurtosis, shapiro

# 中文支持
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 1. 读取 Excel 数据
file_path = "Multi_model.xlsx"
df = pd.read_excel(file_path)

# 2. 绘制所有特征的直方图在一张图上
features = df.columns
n_features = len(features)
n_cols = 2  # 每行放几个图
n_rows = (n_features + n_cols - 1) // n_cols  # 自动行数计算

fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
axes = axes.flatten()  # 展平，方便索引

for i, feature in enumerate(features):
    axes[i].hist(df[feature].dropna(), bins=50, edgecolor='black')
    axes[i].set_title(f'{feature} Distribution Histogram')
    axes[i].set_xlabel(feature)
    axes[i].set_ylabel('Frequency')
    axes[i].grid(True)

# 多余的子图隐藏
for j in range(i + 1, len(axes)):
    fig.delaxes(axes[j])

plt.tight_layout()
plt.show()

# 3. 计算分布统计量
distribution_stats = []
for feature in df.columns:
    data = df[feature].dropna()
    mean_val = data.mean()
    std_val = data.std()
    skewness = skew(data)
    kurt = kurtosis(data)
    shapiro_stat, shapiro_p = shapiro(data.sample(500) if len(data) > 500 else data)

    distribution_stats.append({
        "特征": feature,
        "均值": mean_val,
        "标准差": std_val,
        "偏度": skewness,
        "峰度": kurt,
        "Shapiro检验p值": shapiro_p,
        "正态性判断": "可能为正态分布" if shapiro_p > 0.05 else "不符合正态分布"
    })

