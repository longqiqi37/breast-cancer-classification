# src/data_visualization.py

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from matplotlib import font_manager


# =========================
# 1. 设置路径
# =========================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
IMAGES_DIR = BASE_DIR / "images"

IMAGES_DIR.mkdir(exist_ok=True)


# =========================
# 2. 读取数据
# =========================
df = pd.read_csv(DATA_DIR / "breast_cancer.csv")

print("数据读取成功！")
print("数据形状：", df.shape)
print("标签分布：")
print(df["label"].value_counts())


# =========================
# 3. 设置中文字体
# =========================
font_path = r"C:\Windows\Fonts\msyh.ttc"
my_font = font_manager.FontProperties(fname=font_path)

plt.rcParams["font.family"] = my_font.get_name()
plt.rcParams["axes.unicode_minus"] = False

sns.set_theme(style="whitegrid", font=my_font.get_name())


# =========================
# 4. 类别分布图
# =========================
plt.figure(figsize=(6, 4))

ax = sns.countplot(
    data=df,
    x="label"
)

plt.title("乳腺癌数据集类别分布", fontproperties=my_font)
plt.xlabel("类别", fontproperties=my_font)
plt.ylabel("样本数量", fontproperties=my_font)

for p in ax.patches:
    height = p.get_height()
    ax.text(
        p.get_x() + p.get_width() / 2,
        height + 5,
        int(height),
        ha="center",
        fontsize=11
    )

plt.tight_layout()
plt.savefig(IMAGES_DIR / "class_distribution.png", dpi=300)
plt.close()

print("类别分布图已保存：images/class_distribution.png")


# =========================
# 5. 特征相关性热力图
# =========================
feature_df = df.drop(columns=["target", "label"])

plt.figure(figsize=(14, 12))

corr = feature_df.corr()

sns.heatmap(
    corr,
    cmap="coolwarm",
    linewidths=0.2,
    annot=False
)

plt.title("乳腺癌数据集特征相关性热力图", fontproperties=my_font)
plt.tight_layout()
plt.savefig(IMAGES_DIR / "correlation_heatmap.png", dpi=300)
plt.close()

print("相关性热力图已保存：images/correlation_heatmap.png")


# =========================
# 6. 重要特征箱线图
# =========================
important_features = [
    "mean radius",
    "mean texture",
    "mean perimeter",
    "mean area",
    "mean concavity",
    "mean concave points"
]

for feature in important_features:
    plt.figure(figsize=(6, 4))

    sns.boxplot(
        data=df,
        x="label",
        y=feature
    )

    plt.title(f"{feature} 在良性与恶性样本中的分布", fontproperties=my_font)
    plt.xlabel("类别", fontproperties=my_font)
    plt.ylabel(feature)

    plt.tight_layout()

    save_name = feature.replace(" ", "_") + "_boxplot.png"
    plt.savefig(IMAGES_DIR / save_name, dpi=300)
    plt.close()

    print(f"{feature} 箱线图已保存：images/{save_name}")


# =========================
# 7. 关键特征散点图
# =========================
plt.figure(figsize=(7, 5))

sns.scatterplot(
    data=df,
    x="mean radius",
    y="mean texture",
    hue="label",
    alpha=0.8
)

plt.title("mean radius 与 mean texture 的样本分布", fontproperties=my_font)
plt.xlabel("mean radius")
plt.ylabel("mean texture")
plt.legend(title="类别", prop=my_font)

plt.tight_layout()
plt.savefig(IMAGES_DIR / "radius_texture_scatter.png", dpi=300)
plt.close()

print("散点图已保存：images/radius_texture_scatter.png")


print("\n数据可视化完成！")