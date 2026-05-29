# -*- coding: utf-8 -*-
"""评估模型性能，生成混淆矩阵与模型对比图。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from paths import (
    ALL_MODELS_FILE,
    BEST_MODEL_NAME_FILE,
    CONFUSION_MATRIX_IMG,
    IMAGES_DIR,
    METRICS_FILE,
    MODEL_COMPARISON_IMG,
    TEST_DATA_FILE,
)


plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_artifacts() -> tuple[dict, np.ndarray, np.ndarray, str]:
    if not ALL_MODELS_FILE.exists() or not TEST_DATA_FILE.exists():
        raise FileNotFoundError("请先运行 train_models.py 完成模型训练。")

    models = joblib.load(ALL_MODELS_FILE)
    test_data = joblib.load(TEST_DATA_FILE)
    X_test = test_data["X_test"]
    y_test = test_data["y_test"]
    best_name = BEST_MODEL_NAME_FILE.read_text(encoding="utf-8").strip()
    return models, X_test, y_test, best_name


def compute_metrics(models: dict, X_test: np.ndarray, y_test: np.ndarray) -> pd.DataFrame:
    rows = []
    for name, model in models.items():
        y_pred = model.predict(X_test)
        rows.append(
            {
                "模型": name,
                "准确率": accuracy_score(y_test, y_pred),
                "精确率": precision_score(y_test, y_pred, zero_division=0),
                "召回率": recall_score(y_test, y_pred, zero_division=0),
                "F1值": f1_score(y_test, y_pred, zero_division=0),
            }
        )
    return pd.DataFrame(rows)


def plot_confusion_matrix(y_test: np.ndarray, y_pred: np.ndarray, best_name: str) -> None:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["良性 (0)", "恶性 (1)"],
        yticklabels=["良性 (0)", "恶性 (1)"],
        ax=ax,
    )
    ax.set_xlabel("预测标签")
    ax.set_ylabel("真实标签")
    ax.set_title(f"最佳模型混淆矩阵 - {best_name}")
    plt.tight_layout()
    fig.savefig(CONFUSION_MATRIX_IMG, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"混淆矩阵已保存: {CONFUSION_MATRIX_IMG}")


def plot_model_comparison(metrics_df: pd.DataFrame) -> None:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    plot_df = metrics_df.set_index("模型")
    metric_cols = ["准确率", "精确率", "召回率", "F1值"]

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(plot_df.index))
    width = 0.18

    for i, col in enumerate(metric_cols):
        ax.bar(x + (i - 1.5) * width, plot_df[col], width=width, label=col)

    ax.set_xticks(x)
    ax.set_xticklabels(plot_df.index, rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("分数")
    ax.set_title("各分类模型性能对比")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(MODEL_COMPARISON_IMG, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"模型对比图已保存: {MODEL_COMPARISON_IMG}")


def evaluate_models() -> pd.DataFrame:
    models, X_test, y_test, best_name = load_artifacts()
    metrics_df = compute_metrics(models, X_test, y_test)

    print("\n模型评估结果：")
    print(metrics_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    best_model = models[best_name]
    y_pred = best_model.predict(X_test)
    print(f"\n最佳模型 ({best_name}) 分类报告：")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=["良性 (0)", "恶性 (1)"],
            digits=4,
        )
    )

    plot_confusion_matrix(y_test, y_pred, best_name)
    plot_model_comparison(metrics_df)

    if METRICS_FILE.exists():
        payload = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
        payload["comparison_table"] = metrics_df.to_dict(orient="records")
        METRICS_FILE.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return metrics_df


if __name__ == "__main__":
    evaluate_models()
