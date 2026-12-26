# 宁夏枸杞病害检测 YOLO11 实验

基于 Ultralytics YOLO11 的宁夏枸杞叶片/果实病害目标检测课程实验（极简调用脚本 `train.py` 33 行 + `predict.py` 18 行，保留 10 epoch 训练曲线与指标）。

> **English Overview**: Course experiment using Ultralytics YOLO11 for Ningxia Goji berry disease detection (compact training/prediction scripts with 10-epoch logs and curves). Raw images and `.pt` weights are excluded.

## 实测训练结果（10 epochs，`Goji_Project/exp_result4/results.csv` 第 10 轮）

| 指标 | 数值 |
| --- | :---: |
| Precision | `0.748` |
| Recall | `0.728` |
| mAP@0.5 | `0.763` |
| mAP@0.5:0.95 | `0.582` |

| 训练曲线 | 归一化混淆矩阵 |
| :---: | :---: |
| ![Goji Results](Goji_Project/exp_result4/results.png) | ![Goji Confusion Matrix](Goji_Project/exp_result4/confusion_matrix_normalized.png) |

## 环境与复现提示

```bash
pip install -r requirements.txt
python train.py
```

## 已知局限与后续展望

- 代码为极简 Ultralytics API 封装（51 SLOC），不含自研网络结构改动；仅训练 10 epochs，数据集与 `.pt` 权重未随仓分发。
- **后续展望**：扩充训练轮次、对比 YOLOv8/YOLO11/RT-DETR 等不同模型基线，并补充参数化推理脚本。
