# src/train_basic_models.py

import pandas as pd
import joblib
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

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

MODELS_DIR.mkdir(exist_ok=True)


# =========================
# 2. 读取训练集和测试集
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
# 3. 定义两个基础模型
# =========================
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5)
}


# =========================
# 4. 训练与评估
# =========================
results = []

for model_name, model in models.items():
    print("\n" + "=" * 50)
    print("当前模型：", model_name)

    # 训练模型
    model.fit(X_train, y_train)

    # 预测
    y_pred = model.predict(X_test)

    # 计算指标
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

    # 保存模型
    model_file_name = model_name.lower().replace(" ", "_") + ".pkl"
    model_path = MODELS_DIR / model_file_name
    joblib.dump(model, model_path)
    print("模型已保存到：", model_path)

    # 保存结果
    results.append({
        "model": model_name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    })


# =========================
# 5. 保存模型结果
# =========================
results_df = pd.DataFrame(results)

results_path = DATA_DIR / "basic_model_results.csv"
results_df.to_csv(results_path, index=False, encoding="utf-8-sig")

print("\n基础模型结果已保存到：", results_path)
print(results_df)

print("\n基础模型训练完成！")