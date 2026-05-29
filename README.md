# 乳腺癌良恶性分类系统（B 部分：模型训练 + 评估 + 界面）

## 负责内容

- 训练 5 种分类模型：Logistic Regression、KNN、Decision Tree、Random Forest、SVM
- 模型评估与对比（准确率、精确率、召回率、F1）
- 混淆矩阵与模型对比图
- 保存最佳模型与标准化器
- Streamlit 预测界面
- 工程报告（模型部分）

## 环境安装

```bash
pip install -r requirements.txt
```

## 一键运行

```bash
python run_model_pipeline.py
```

将自动生成：

- `models/best_model.pkl`
- `models/scaler.pkl`
- `images/confusion_matrix.png`
- `images/model_comparison.png`
- `report/工程报告_模型部分.docx`

## 启动预测界面

```bash
streamlit run src/app.py
```

## 与 A 部分对接

A 部分需提供 `data/breast_cancer.csv`（含 `diagnosis` 列，M/B 或 0/1）。

若该文件尚未就绪，程序会自动使用 sklearn 内置威斯康星数据集生成备用 CSV，便于先行开发与测试。

## 文件说明

| 文件 | 说明 |
|------|------|
| `src/train_models.py` | 训练模型并保存 |
| `src/evaluate_models.py` | 评估与可视化 |
| `src/app.py` | Streamlit 界面 |
| `src/build_model_report.py` | 生成 Word 报告 |
| `run_model_pipeline.py` | 一键流水线 |
