# src/data_preprocess.py

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
from pathlib import Path


# =========================
# 1. 设置项目路径
# =========================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

DATA_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)


# =========================
# 2. 加载乳腺癌数据集
# =========================
data = load_breast_cancer()

# 特征数据
X = pd.DataFrame(data.data, columns=data.feature_names)

# 标签数据
# sklearn 中 target: 0 = malignant 恶性, 1 = benign 良性
y = pd.Series(data.target, name="target")

# 合并成完整数据表
df = pd.concat([X, y], axis=1)

# 增加一个文字标签列，方便报告和可视化解释
df["label"] = df["target"].map({
    0: "malignant",
    1: "benign"
})


# =========================
# 3. 保存原始 CSV 数据
# =========================
csv_path = DATA_DIR / "breast_cancer.csv"
df.to_csv(csv_path, index=False, encoding="utf-8-sig")

print("乳腺癌数据集已保存到：", csv_path)
print("数据集形状：", df.shape)
print("前 5 行数据：")
print(df.head())


# =========================
# 4. 基本数据检查
# =========================
print("\n数据基本信息：")
print(df.info())

print("\n缺失值统计：")
print(df.isnull().sum())

print("\n标签分布：")
print(df["label"].value_counts())


# =========================
# 5. 划分特征和标签
# =========================
X = df.drop(columns=["target", "label"])
y = df["target"]


# =========================
# 6. 划分训练集和测试集
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n训练集大小：", X_train.shape)
print("测试集大小：", X_test.shape)


# =========================
# 7. 数据标准化
# =========================
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 转回 DataFrame，方便后续查看和保存
X_train_scaled = pd.DataFrame(X_train_scaled, columns=X.columns)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=X.columns)


# =========================
# 8. 保存处理后的训练集和测试集
# =========================
train_df = X_train_scaled.copy()
train_df["target"] = y_train.reset_index(drop=True)

test_df = X_test_scaled.copy()
test_df["target"] = y_test.reset_index(drop=True)

train_path = DATA_DIR / "train.csv"
test_path = DATA_DIR / "test.csv"

train_df.to_csv(train_path, index=False, encoding="utf-8-sig")
test_df.to_csv(test_path, index=False, encoding="utf-8-sig")

print("\n训练集已保存到：", train_path)
print("测试集已保存到：", test_path)


# =========================
# 9. 保存标准化器
# =========================
scaler_path = MODELS_DIR / "scaler.pkl"
joblib.dump(scaler, scaler_path)

print("标准化器已保存到：", scaler_path)

print("\n数据预处理完成！")