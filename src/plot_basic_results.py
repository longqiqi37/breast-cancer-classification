# src/plot_basic_results.py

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
# 2. 读取基础模型结果
# =========================
results_path = DATA_DIR / "basic_model_results.csv"
df = pd.read_csv(results_path)

print("基础模型结果读取成功：")
print(df)


# =========================
# 3. 设置中文字体
# =========================
font_path = r"C:\Windows\Fonts\msyh.ttc"
my_font = font_manager.FontProperties(fname=font_path)

plt.rcParams["font.family"] = my_font.get_name()
plt.rcParams["axes.unicode_minus"] = False

sns.set_theme(style="whitegrid", font=my_font.get_name())


# =========================
# 4. 转换成长表格式
# =========================
plot_df = df.melt(
    id_vars="model",
    value_vars=["accuracy", "precision", "recall", "f1_score"],
    var_name="metric",
    value_name="score"
)


# =========================
# 5. 绘制模型指标对比图
# =========================
plt.figure(figsize=(9, 5))

ax = sns.barplot(
    data=plot_df,
    x="model",
    y="score",
    hue="metric"
)

plt.title("基础模型分类性能对比", fontproperties=my_font)
plt.xlabel("模型", fontproperties=my_font)
plt.ylabel("指标得分", fontproperties=my_font)
plt.ylim(0.90, 1.00)
plt.legend(title="评价指标", loc="lower right", prop=my_font)

for container in ax.containers:
    ax.bar_label(container, fmt="%.3f", fontsize=8)

plt.tight_layout()
plt.savefig(IMAGES_DIR / "basic_model_comparison.png", dpi=300)
plt.close()

print("基础模型性能对比图已保存：images/basic_model_comparison.png")


# =========================
# 6. 单独绘制 Accuracy 对比图
# =========================
plt.figure(figsize=(6, 4))

ax = sns.barplot(
    data=df,
    x="model",
    y="accuracy"
)

plt.title("基础模型准确率对比", fontproperties=my_font)
plt.xlabel("模型", fontproperties=my_font)
plt.ylabel("Accuracy")
plt.ylim(0.90, 1.00)

for p in ax.patches:
    height = p.get_height()
    ax.text(
        p.get_x() + p.get_width() / 2,
        height + 0.003,
        f"{height:.4f}",
        ha="center",
        fontsize=10
    )

plt.tight_layout()
plt.savefig(IMAGES_DIR / "basic_accuracy_comparison.png", dpi=300)
plt.close()

print("基础模型准确率对比图已保存：images/basic_accuracy_comparison.png")

print("\n基础模型结果可视化完成！")