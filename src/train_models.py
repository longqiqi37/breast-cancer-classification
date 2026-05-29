# -*- coding: utf-8 -*-
"""训练多种分类模型并保存最佳模型与标准化器。"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from paths import (
    ALL_MODELS_FILE,
    BEST_MODEL_FILE,
    BEST_MODEL_NAME_FILE,
    DATA_DIR,
    DATA_FILE,
    FEATURE_NAMES_FILE,
    METRICS_FILE,
    MODELS_DIR,
    SCALER_FILE,
    TEST_DATA_FILE,
)


RANDOM_STATE = 42
TEST_SIZE = 0.2


def ensure_directories() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)


def load_dataset() -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """加载 A 部分整理后的 CSV；若不存在则使用 sklearn 内置数据集作为备用。"""
    if DATA_FILE.exists():
        df = pd.read_csv(DATA_FILE)
        print(f"已加载数据文件: {DATA_FILE}")

        drop_cols = [col for col in ["id", "Unnamed: 0"] if col in df.columns]
        if drop_cols:
            df = df.drop(columns=drop_cols)

        if "diagnosis" in df.columns:
            y = df["diagnosis"].map({"M": 1, "B": 0, "malignant": 1, "benign": 0})
            if y.isna().any():
                y = pd.to_numeric(df["diagnosis"], errors="coerce")
            X = df.drop(columns=["diagnosis"])
        elif "target" in df.columns:
            y = df["target"]
            X = df.drop(columns=["target"])
        else:
            y = df.iloc[:, -1]
            X = df.iloc[:, :-1]

        feature_names = X.columns.astype(str).tolist()
        return X, y.astype(int), feature_names

    print("未找到 data/breast_cancer.csv，使用 sklearn 内置威斯康星乳腺癌数据集。")
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["diagnosis"] = data.target
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_FILE, index=False)
    print(f"已生成备用数据文件: {DATA_FILE}")

    y = df["diagnosis"].astype(int)
    X = df.drop(columns=["diagnosis"])
    return X, y, data.feature_names.tolist()


def build_models() -> dict[str, Any]:
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE, max_depth=6),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=RANDOM_STATE, max_depth=8
        ),
        "SVM": SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE),
    }


def train_and_save() -> dict[str, Any]:
    ensure_directories()

    X, y, feature_names = load_dataset()
    X = X.apply(pd.to_numeric, errors="coerce").fillna(X.mean(numeric_only=True))

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = build_models()
    trained_models: dict[str, Any] = {}
    metrics_summary: dict[str, dict[str, float]] = {}

    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        trained_models[name] = model
        metrics_summary[name] = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        }
        print(
            f"{name}: "
            f"Acc={metrics_summary[name]['accuracy']:.4f}, "
            f"F1={metrics_summary[name]['f1']:.4f}"
        )

    best_name = max(metrics_summary, key=lambda k: metrics_summary[k]["f1"])
    best_model = trained_models[best_name]

    joblib.dump(best_model, BEST_MODEL_FILE)
    joblib.dump(scaler, SCALER_FILE)
    joblib.dump(trained_models, ALL_MODELS_FILE)
    joblib.dump(feature_names, FEATURE_NAMES_FILE)
    joblib.dump(
        {
            "X_test": X_test_scaled,
            "y_test": np.asarray(y_test),
            "feature_names": feature_names,
        },
        TEST_DATA_FILE,
    )

    BEST_MODEL_NAME_FILE.write_text(best_name, encoding="utf-8")

    result = {
        "best_model_name": best_name,
        "metrics": metrics_summary,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "feature_count": len(feature_names),
    }
    METRICS_FILE.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n最佳模型: {best_name}")
    print(f"模型已保存至: {BEST_MODEL_FILE}")
    print(f"标准化器已保存至: {SCALER_FILE}")
    return result


if __name__ == "__main__":
    train_and_save()
