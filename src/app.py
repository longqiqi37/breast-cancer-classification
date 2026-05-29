# -*- coding: utf-8 -*-
"""Streamlit 乳腺癌良恶性预测界面。"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from paths import BEST_MODEL_FILE, BEST_MODEL_NAME_FILE, FEATURE_NAMES_FILE, SCALER_FILE


LABEL_MAP = {0: "良性 (Benign)", 1: "恶性 (Malignant)"}


@st.cache_resource
def load_resources():
    if not BEST_MODEL_FILE.exists() or not SCALER_FILE.exists():
        st.error("未找到模型文件，请先运行 `python src/train_models.py`。")
        st.stop()

    model = joblib.load(BEST_MODEL_FILE)
    scaler = joblib.load(SCALER_FILE)
    feature_names = joblib.load(FEATURE_NAMES_FILE)
    best_name = (
        BEST_MODEL_NAME_FILE.read_text(encoding="utf-8").strip()
        if BEST_MODEL_NAME_FILE.exists()
        else "未知模型"
    )
    return model, scaler, feature_names, best_name


def render_header(best_name: str) -> None:
    st.title("乳腺癌良恶性分类预测系统")
    st.markdown(
        """
        本系统基于威斯康星乳腺癌数据集训练的多分类模型，
        输入细胞特征数值后，可预测肿瘤为**良性**或**恶性**。
        """
    )
    st.info(f"当前加载的最佳模型：**{best_name}**")


def get_default_features(feature_names: list[str]) -> dict[str, float]:
    defaults: dict[str, float] = {}
    for name in feature_names:
        if "radius" in name and "mean" in name:
            defaults[name] = 14.0
        elif "texture" in name and "mean" in name:
            defaults[name] = 19.0
        elif "perimeter" in name and "mean" in name:
            defaults[name] = 92.0
        elif "area" in name and "mean" in name:
            defaults[name] = 650.0
        elif "smoothness" in name and "mean" in name:
            defaults[name] = 0.10
        elif "compactness" in name and "mean" in name:
            defaults[name] = 0.10
        elif "concavity" in name and "mean" in name and "points" not in name:
            defaults[name] = 0.08
        elif "concave points" in name and "mean" in name:
            defaults[name] = 0.05
        elif "symmetry" in name and "mean" in name:
            defaults[name] = 0.18
        elif "fractal_dimension" in name and "mean" in name:
            defaults[name] = 0.06
        else:
            defaults[name] = 0.0
    return defaults


def apply_sample(feature_names: list[str], sample_type: str) -> None:
    base = get_default_features(feature_names)
    if sample_type == "malignant":
        for name in feature_names:
            if "radius" in name:
                base[name] = 20.0
            elif "texture" in name:
                base[name] = 25.0
            elif "area" in name:
                base[name] = 1000.0
            elif "concavity" in name or "compactness" in name:
                base[name] = 0.20
    for name, value in base.items():
        st.session_state[f"feature_{name}"] = value


def render_inputs(feature_names: list[str]) -> pd.DataFrame:
    st.subheader("特征输入")
    st.caption("请填写各细胞特征数值；也可使用下方示例数据快速体验。")

    defaults = get_default_features(feature_names)
    for name in feature_names:
        key = f"feature_{name}"
        if key not in st.session_state:
            st.session_state[key] = defaults[name]

    col1, col2 = st.columns(2)
    values: dict[str, float] = {}
    for idx, name in enumerate(feature_names):
        container = col1 if idx % 2 == 0 else col2
        with container:
            values[name] = st.number_input(
                label=name,
                format="%.6f",
                key=f"feature_{name}",
            )

    return pd.DataFrame([values], columns=feature_names)


def main() -> None:
    st.set_page_config(
        page_title="乳腺癌分类预测",
        page_icon="🎗️",
        layout="wide",
    )

    model, scaler, feature_names, best_name = load_resources()
    render_header(best_name)

    with st.expander("使用说明", expanded=False):
        st.markdown(
            """
            1. 在左侧/右侧输入框中填写细胞特征数值；
            2. 点击 **开始预测** 按钮；
            3. 系统将输出预测类别及恶性概率（若模型支持概率输出）。

            > 标签说明：`0 = 良性`，`1 = 恶性`
            """
        )

    sample_col1, sample_col2 = st.columns([1, 1])
    with sample_col1:
        if st.button("填入良性示例数据"):
            apply_sample(feature_names, "benign")
            st.rerun()
    with sample_col2:
        if st.button("填入恶性示例数据"):
            apply_sample(feature_names, "malignant")
            st.rerun()

    input_df = render_inputs(feature_names)

    if st.button("开始预测", type="primary"):
        scaled = scaler.transform(input_df.values)
        prediction = int(model.predict(scaled)[0])

        st.subheader("预测结果")
        if prediction == 0:
            st.success(f"预测结果：{LABEL_MAP[prediction]}")
        else:
            st.error(f"预测结果：{LABEL_MAP[prediction]}")

        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(scaled)[0]
            st.write("预测概率：")
            prob_df = pd.DataFrame(
                {
                    "类别": [LABEL_MAP[0], LABEL_MAP[1]],
                    "概率": proba,
                }
            )
            st.bar_chart(prob_df.set_index("类别"))

        st.warning(
            "本系统仅用于课程实验演示，不能替代专业医学诊断。"
        )


if __name__ == "__main__":
    main()
