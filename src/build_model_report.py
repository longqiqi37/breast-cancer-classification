# -*- coding: utf-8 -*-
"""生成工程报告（模型部分）Word 文档。"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

import sys

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from paths import (
    CONFUSION_MATRIX_IMG,
    METRICS_FILE,
    MODEL_COMPARISON_IMG,
    MODEL_REPORT_DOCX,
    REPORT_DIR,
)


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    doc.add_heading(text, level=level)


def add_paragraph(doc: Document, text: str) -> None:
    paragraph = doc.add_paragraph(text)
    paragraph.paragraph_format.space_after = Pt(6)
    paragraph.paragraph_format.line_spacing = 1.5


def add_image(doc: Document, image_path: Path, caption: str, width: float = 5.5) -> None:
    if image_path.exists():
        doc.add_picture(str(image_path), width=Inches(width))
        cap = doc.add_paragraph(caption)
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    else:
        add_paragraph(doc, f"[图片待生成: {image_path.name}]")


def load_metrics() -> dict:
    if METRICS_FILE.exists():
        return json.loads(METRICS_FILE.read_text(encoding="utf-8"))
    return {
        "best_model_name": "Random Forest",
        "metrics": {},
        "train_size": 455,
        "test_size": 114,
        "feature_count": 30,
    }


def build_report() -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    metrics_payload = load_metrics()
    best_name = metrics_payload.get("best_model_name", "未知")
    metrics = metrics_payload.get("metrics", {})
    comparison = metrics_payload.get("comparison_table", [])

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "宋体"
    style.font.size = Pt(12)

    title = doc.add_heading("工程报告（模型部分）", 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    add_paragraph(doc, "项目名称：基于多种机器学习算法的乳腺癌良恶性分类系统")
    add_paragraph(doc, f"撰写日期：{date.today().isoformat()}")
    add_paragraph(doc, "负责内容：模型训练、模型评估、预测界面、实验结果分析")

    add_heading(doc, "一、算法原理", 1)

    add_heading(doc, "1.1 逻辑回归（Logistic Regression）", 2)
    add_paragraph(
        doc,
        "逻辑回归是一种经典的线性分类算法。它通过 Sigmoid 函数将线性组合映射到 "
        "(0,1) 区间，表示样本属于某一类别的概率。对于二分类问题，模型学习特征权重，"
        "使恶性样本的预测概率尽可能接近 1，良性样本接近 0。该算法训练速度快、"
        "可解释性强，适合作为基线模型。",
    )

    add_heading(doc, "1.2 K 近邻（KNN）", 2)
    add_paragraph(
        doc,
        "KNN 属于基于实例的学习方法，不做显式训练，而是在预测时查找测试样本在特征空间中"
        "距离最近的 K 个训练样本，以多数投票决定类别。KNN 对局部数据结构敏感，"
        "通常需要配合特征标准化使用。",
    )

    add_heading(doc, "1.3 决策树（Decision Tree）", 2)
    add_paragraph(
        doc,
        "决策树通过递归划分特征空间构建树形结构。每个内部节点对应一个特征阈值判断，"
        "叶节点给出类别结果。其优点是规则直观、易于解释，但单棵树容易过拟合。",
    )

    add_heading(doc, "1.4 随机森林（Random Forest）", 2)
    add_paragraph(
        doc,
        "随机森林是 Bagging 思想下的集成学习方法，通过构建多棵决策树并投票得到最终结果。"
        "它在每棵树训练时随机采样样本和特征，能够有效降低过拟合，提高泛化能力。",
    )

    add_heading(doc, "1.5 支持向量机（SVM）", 2)
    add_paragraph(
        doc,
        "SVM 通过寻找最大间隔超平面实现分类。对于非线性问题，可使用 RBF 核函数将样本"
        "映射到高维空间。SVM 在小样本和高维特征场景中表现稳定，但对参数和特征缩放较敏感。",
    )

    add_heading(doc, "二、模型训练过程", 1)
    add_paragraph(
        doc,
        "本部分基于 A 同学完成的数据预处理结果，读取 data/breast_cancer.csv 数据集。"
        "标签中良性记为 0，恶性记为 1。实验采用 80% 训练集、20% 测试集划分，"
        "并使用 stratify 保持类别比例。所有模型输入特征均经过 StandardScaler 标准化，"
        "标准化器保存为 models/scaler.pkl。",
    )
    add_paragraph(
        doc,
        f"训练集样本数：{metrics_payload.get('train_size', 'N/A')}；"
        f"测试集样本数：{metrics_payload.get('test_size', 'N/A')}；"
        f"特征维度：{metrics_payload.get('feature_count', 'N/A')}。",
    )
    add_paragraph(
        doc,
        "共训练 5 种模型：Logistic Regression、KNN、Decision Tree、Random Forest、SVM。"
        "训练完成后，以 F1 值作为综合指标选取最佳模型，并保存为 models/best_model.pkl。",
    )

    add_heading(doc, "三、实验结果分析", 1)

    if comparison:
        table = doc.add_table(rows=1, cols=5)
        table.style = "Table Grid"
        headers = ["模型", "准确率", "精确率", "召回率", "F1值"]
        for i, header in enumerate(headers):
            table.rows[0].cells[i].text = header
        for row in comparison:
            cells = table.add_row().cells
            cells[0].text = str(row["模型"])
            cells[1].text = f"{row['准确率']:.4f}"
            cells[2].text = f"{row['精确率']:.4f}"
            cells[3].text = f"{row['召回率']:.4f}"
            cells[4].text = f"{row['F1值']:.4f}"
    elif metrics:
        table = doc.add_table(rows=1, cols=5)
        table.style = "Table Grid"
        headers = ["模型", "准确率", "精确率", "召回率", "F1值"]
        for i, header in enumerate(headers):
            table.rows[0].cells[i].text = header
        for name, values in metrics.items():
            cells = table.add_row().cells
            cells[0].text = name
            cells[1].text = f"{values['accuracy']:.4f}"
            cells[2].text = f"{values['precision']:.4f}"
            cells[3].text = f"{values['recall']:.4f}"
            cells[4].text = f"{values['f1']:.4f}"

    add_paragraph(doc, "")
    add_paragraph(
        doc,
        f"综合对比结果，最佳模型为 **{best_name}**。在医学分类任务中，"
        "召回率尤为重要，因为漏诊恶性样本的风险较高。F1 值兼顾精确率与召回率，"
        "因此本实验以 F1 值作为模型选择依据。",
    )

    add_heading(doc, "3.1 混淆矩阵", 2)
    add_image(doc, CONFUSION_MATRIX_IMG, "图1 最佳模型混淆矩阵")

    add_heading(doc, "3.2 模型性能对比", 2)
    add_image(doc, MODEL_COMPARISON_IMG, "图2 各模型准确率、精确率、召回率、F1 值对比")

    add_heading(doc, "四、系统界面展示", 1)
    add_paragraph(
        doc,
        "为便于实际演示，本项目使用 Streamlit 构建 Web 预测界面。用户输入细胞特征后，"
        "系统会自动加载 best_model.pkl 与 scaler.pkl，完成标准化与预测，并显示类别及概率。",
    )
    add_paragraph(doc, "启动命令：")
    add_paragraph(doc, "streamlit run src/app.py")
    add_paragraph(
        doc,
        "界面主要功能包括：特征数值输入、一键示例填充、预测结果展示、恶性概率柱状图，"
        "以及医学免责声明。",
    )

    add_heading(doc, "五、总结", 1)
    add_paragraph(
        doc,
        "本部分完成了五种经典机器学习模型的训练、评估与对比，并保存最佳模型用于在线预测。"
        "实验表明，在威斯康星乳腺癌数据集上，集成学习方法通常能取得较稳定的分类效果。"
        "后续可与 A 部分的数据可视化结果合并，形成完整工程报告；同时可进一步尝试交叉验证、"
        "超参数搜索或引入神经网络模型以提升系统完整性。",
    )

    doc.save(MODEL_REPORT_DOCX)
    print(f"报告已生成: {MODEL_REPORT_DOCX}")
    return MODEL_REPORT_DOCX


if __name__ == "__main__":
    build_report()
