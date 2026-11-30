import pandas as pd
import matplotlib.pyplot as plt
from itertools import combinations

# 中文支持
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 重新加载Excel文件
file_path = 'standardized_Multi_model.xlsx'
data = pd.read_excel(file_path)

# 绘制每一列的数据可视化图
plt.figure(figsize=(12, 10))

# 遍历数据集的每一列，逐一绘制图表
for i, column in enumerate(data.columns):
    plt.subplot(len(data.columns), 1, i+1)
    plt.plot(data[column], label=column, color='b')
    plt.title(f'{column} 数据可视化')
    plt.xlabel('样本索引')
    plt.ylabel(f'{column} 值')
    plt.grid(True)
    plt.legend()

plt.tight_layout()
plt.show()
