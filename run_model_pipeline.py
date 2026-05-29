# -*- coding: utf-8 -*-
"""一键运行 B 部分：训练 -> 评估 -> 生成报告。"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from build_model_report import build_report
from evaluate_models import evaluate_models
from train_models import train_and_save


def main() -> None:
    print("=" * 60)
    print("步骤 1/3: 训练模型")
    print("=" * 60)
    train_and_save()

    print("\n" + "=" * 60)
    print("步骤 2/3: 评估模型并生成图表")
    print("=" * 60)
    evaluate_models()

    print("\n" + "=" * 60)
    print("步骤 3/3: 生成工程报告（模型部分）")
    print("=" * 60)
    build_report()

    print("\n全部完成！")
    print("启动预测界面: streamlit run src/app.py")


if __name__ == "__main__":
    main()
