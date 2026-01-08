import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 1. データの読み込み (CSVファイルを想定。ヘッダあり)
df_1 = pd.read_csv(r'data\vid_output\output_vid_C_v1.csv') 

# サンプルデータの生成 (実際は上記のread_csvなどを使用)
import numpy as np
data = np.random.normal(loc=[10, 12, 10, 11, 20, 10, 11], 
                        scale=[1, 2, 1, 1.5, 5, 1, 1.2], 
                        size=(9000, 7))
df = pd.DataFrame(data, columns=[f'Col_{i+1}' for i in range(7)])

# 2. 基本統計量の確認 (平均、標準偏差、中央値、最小/最大など)
print("--- 基本統計量 ---")
print(df.describe())

# 3. 可視化の準備
plt.figure(figsize=(15, 10))
sns.set_theme(style="whitegrid")

# (A) 箱ひげ図 (Box Plot): 中央値や散らばり(IQR)の比較に最適
plt.subplot(2, 1, 1)
sns.boxplot(data=df)
plt.title('Column-wise Distribution (Box Plot)')

# (B) カーネル密度推定 (KDE Plot): 分布の形状の重なりを視覚化
plt.subplot(2, 1, 2)
for col in df.columns:
    sns.kdeplot(df[col], label=col, fill=True, alpha=0.3)
plt.title('Probability Density Comparison (KDE Plot)')
plt.legend()

plt.tight_layout()
plt.show()
