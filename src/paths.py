# -*- coding: utf-8 -*-
"""项目路径配置，供各模块统一引用。"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
IMAGES_DIR = PROJECT_ROOT / "images"
MODELS_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "report"
SRC_DIR = PROJECT_ROOT / "src"

DATA_FILE = DATA_DIR / "breast_cancer.csv"
BEST_MODEL_FILE = MODELS_DIR / "best_model.pkl"
SCALER_FILE = MODELS_DIR / "scaler.pkl"
ALL_MODELS_FILE = MODELS_DIR / "all_models.pkl"
FEATURE_NAMES_FILE = MODELS_DIR / "feature_names.pkl"
TEST_DATA_FILE = MODELS_DIR / "test_data.pkl"
METRICS_FILE = MODELS_DIR / "metrics.json"
BEST_MODEL_NAME_FILE = MODELS_DIR / "best_model_name.txt"

CONFUSION_MATRIX_IMG = IMAGES_DIR / "confusion_matrix.png"
MODEL_COMPARISON_IMG = IMAGES_DIR / "model_comparison.png"
MODEL_REPORT_DOCX = REPORT_DIR / "工程报告_模型部分.docx"
