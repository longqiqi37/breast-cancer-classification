# src/train_models.py

import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from matplotlib import font_manager

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# =========================
# 1. 设置路径
# =========================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
IMAGES_DIR = BASE_DIR / "images"

MODELS_DIR.mkdir(exist_ok=True)
IMAGES_DIR.mkdir(exist_ok=True)


# =========================
# 2. 设置中文字体
# =========================
font_path = r"C:\Windows\Fonts\msyh.ttc"
my_font = font_manager.FontProperties(fname=font_path)

plt.rcParams["font.family"] = my_font.get_name()
plt.rcParams["axes.unicode_minus"] = False
sns.set_theme(style="whitegrid", font=my_font.get_name())


# =========================
# 3. 读取训练集和测试集
# =========================
train_df = pd.read_csv(DATA_DIR / "train.csv")
test_df = pd.read_csv(DATA_DIR / "test.csv")

X_train = train_df.drop(columns=["target"])
y_train = train_df["target"]

X_test = test_df.drop(columns=["target"])
y_test = test_df["target"]

print("训练集大小：", X_train.shape)
print("测试集大小：", X_test.shape)


# =========================
# 4. 定义多个模型
# =========================
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM": SVC(kernel="rbf", probability=True, random_state=42)
}


# =========================
# 5. 训练与评估
# =========================
results = []
best_model = None
best_model_name = None
best_f1 = 0
best_y_pred = None

for model_name, model in models.items():
    print("\n" + "=" * 60)
    print("当前模型：", model_name)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print("Accuracy 准确率：", round(accuracy, 4))
    print("Precision 精确率：", round(precision, 4))
    print("Recall 召回率：", round(recall, 4))
    print("F1-score：", round(f1, 4))

    print("\n分类报告：")
    print(classification_report(
        y_test,
        y_pred,
        target_names=["malignant", "benign"]
    ))

    print("混淆矩阵：")
    print(confusion_matrix(y_test, y_pred))

    model_file_name = model_name.lower().replace(" ", "_") + ".pkl"
    model_path = MODELS_DIR / model_file_name
    joblib.dump(model, model_path)
    print("模型已保存到：", model_path)

    results.append({
        "model": model_name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    })

    if f1 > best_f1:
        best_f1 = f1
        best_model = model
        best_model_name = model_name
        best_y_pred = y_pred


# =========================
# 6. 保存综合结果
# =========================
results_df = pd.DataFrame(results)
results_path = DATA_DIR / "model_results.csv"
results_df.to_csv(results_path, index=False, encoding="utf-8-sig")

print("\n综合模型结果已保存到：", results_path)
print(results_df)


# =========================
# 7. 保存最佳模型
# =========================
best_model_path = MODELS_DIR / "best_model.pkl"
joblib.dump(best_model, best_model_path)

print("\n最佳模型：", best_model_name)
print("最佳 F1-score：", round(best_f1, 4))
print("最佳模型已保存到：", best_model_path)


# =========================
# 8. 绘制所有模型对比图
# =========================
plot_df = results_df.melt(
    id_vars="model",
    value_vars=["accuracy", "precision", "recall", "f1_score"],
    var_name="metric",
    value_name="score"
)

plt.figure(figsize=(11, 6))

ax = sns.barplot(
    data=plot_df,
    x="model",
    y="score",
    hue="metric"
)

plt.title("不同机器学习模型分类性能对比", fontproperties=my_font)
plt.xlabel("模型", fontproperties=my_font)
plt.ylabel("指标得分", fontproperties=my_font)
plt.ylim(0.85, 1.00)
plt.xticks(rotation=15)
plt.legend(title="评价指标", loc="lower right", prop=my_font)

for container in ax.containers:
    ax.bar_label(container, fmt="%.3f", fontsize=8)

plt.tight_layout()
plt.savefig(IMAGES_DIR / "all_model_comparison.png", dpi=300)
plt.close()

print("综合模型对比图已保存：images/all_model_comparison.png")


# =========================
# 9. 绘制最佳模型混淆矩阵
# =========================
cm = confusion_matrix(y_test, best_y_pred)

plt.figure(figsize=(5, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["malignant", "benign"],
    yticklabels=["malignant", "benign"]
)

plt.title(f"最佳模型混淆矩阵：{best_model_name}", fontproperties=my_font)
plt.xlabel("预测类别", fontproperties=my_font)
plt.ylabel("真实类别", fontproperties=my_font)

plt.tight_layout()
plt.savefig(IMAGES_DIR / "best_model_confusion_matrix.png", dpi=300)
plt.close()

print("最佳模型混淆矩阵已保存：images/best_model_confusion_matrix.png")


print("\n全部模型训练与评估完成！")