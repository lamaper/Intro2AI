# Intro2AI

AI-SEC 教学实验平台「基础题」解题代码（17 题）。

- 每题目录：`basic/<题号>/`
- 主实现：`student.py`（单文件，按题目模板补全 TODO；保留题目要求的顶层符号/模型结构）
- 额外脚本：个别题附带的本地训练辅助脚本（如 `train_fast.py`、`train_subset.py`）
- 题目配套的 `dataset.py`、`data/`、`local_train_basic.py`、`export_weights.py` 由课程题目包提供，不在此仓库内。

## 当前平台成绩（基础题，2026-12-21 最终）

| 题号 | 题目 | 得分 | 题号 | 题目 | 得分 |
|---|---|---|---|---|---|
| B01 | 前馈神经网络实现 | 100 | B10 | DQN CartPole | 100 |
| B02 | 激活函数对比可视化 | 100 | B11 | GCN 节点分类 | 98.90 |
| B03 | LeNet 手写数字识别 | 100 | B12 | Transformer 编码器 | 99.92 |
| B04 | 预训练目标检测模型推理 | 100 | B13 | 多头注意力可视化 | 100 |
| B05 | 基础 RNN 实现 | 100 | B14 | PyTorch 训练流程与 TensorBoard | 100 |
| B06 | LSTM 文本生成 | 94.37 | B15 | 数据增强对比 | 100 |
| B07 | DCGAN 图像生成 | 49.75 | B16 | 经典 CNN 图像分类架构对比 | 99.98 |
| B08 | GAN 训练稳定性对比 | 53.07 | B17 | 预训练 BERT 微调 | 92.87 |
| B09 | Q-Learning 走迷宫 | 100 | | | |

平均分：93.46 / 100

## 题目列表

| 题号 | 题目 | 文件 |
|---|---|---|
| B01 | 前馈神经网络实现 | `basic/B01/student.py` |
| B02 | 激活函数对比可视化 | `basic/B02/student.py` |
| B03 | LeNet 手写数字识别 | `basic/B03/student.py` |
| B04 | 预训练目标检测模型推理 | `basic/B04/student.py` |
| B05 | 基础 RNN 实现 | `basic/B05/student.py` |
| B06 | LSTM 文本生成 | `basic/B06/student.py`  (`train_fast.py`) |
| B07 | DCGAN 图像生成 | `basic/B07/student.py` |
| B08 | GAN 训练稳定性对比 | `basic/B08/student.py` |
| B09 | Q-Learning 走迷宫 | `basic/B09/student.py` |
| B10 | DQN CartPole | `basic/B10/student.py` |
| B11 | GCN 节点分类 | `basic/B11/student.py` |
| B12 | Transformer 编码器 | `basic/B12/student.py`  (`train_subset.py`) |
| B13 | 多头注意力可视化 | `basic/B13/student.py` |
| B14 | PyTorch 训练流程与 TensorBoard | `basic/B14/student.py` |
| B15 | 数据增强对比 | `basic/B15/student.py` |
| B16 | 经典 CNN 图像分类架构对比 | `basic/B16/student.py` |
| B17 | 预训练 BERT 微调 | `basic/B17/student.py` |

## 本地训练/提交说明

1. 把对应题目的课程包（`dataset.py`、`data/`、`local_train_basic.py`、`export_weights.py` 等）与 `student.py` 放在同一目录；
2. 按需运行 `python student.py`（或附带的训练脚本）训练，模型权重写入 `results/`；
3. `python local_train_basic.py --problem <Bxx> --out ../submission/model.pt` 导出 `model.pt`；
4. 将 `student.py` 与 `model.pt` 提交到平台（权重和数据集不纳入 git）。

依赖：`torch`、`torchvision`、`numpy`、`pandas`、`matplotlib`、`scikit-learn`、`transformers`（仅 B17）、`gymnasium`（仅 B10）。

## 说明

- 本仓库只保存解题代码，不包含数据集与模型权重。
- 后续题目代码更新后直接同步到本仓库。
