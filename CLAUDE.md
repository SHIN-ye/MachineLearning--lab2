# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目概述

机器学习课程实验二：二分类任务。约 100 万条数据（70万训练 / 20万验证 / 10万测试），每条 285 维特征，训练 4 个模型并比较性能。

## 运行方式

```powershell
pip install -r requirements.txt   # 安装依赖（numpy, pandas, scikit-learn, torch, matplotlib）
python main.py                    # 一键运行整个实验流水线
```

## 架构

```
main.py          — 总调度：加载数据 → 超参数搜索（MLP/SVM）→ 测试集评估 → 画ROC → 保存结果
models.py        — 定义 MLP 网络结构：create_mlp2 / create_mlp3 / create_mlp4，均含早停用的 state_dict
train_mlp.py     — MLP 训练/验证/测试，含 GPU 优化路径（直接切片 + 延迟同步）和 CPU 回退路径
train_svm.py     — LinearSVC 训练 + 概率校准（CalibratedClassifierCV）+ 测试
utils.py         — 数据加载（pandas → numpy → StandardScaler → torch tensor）、画 ROC 曲线、实验日志
```

## 关键设计

- **数据预处理**：`utils.py` 中 `load_and_preprocess_data()` 对三个 CSV 文件分别 fit/transform StandardScaler（对 train fit，对 val/test 仅 transform）。`create_dataloaders()` 默认 `num_workers=8` + `persistent_workers` + `prefetch_factor=2`
- **超参数搜索**：`main.py` 中 `MLP_CONFIGS`（每类模型的隐藏层维度候选）、`MLP_SHARED_CONFIGS`（activation/dropout/use_bn/lr/batch_size/epochs 的笛卡尔积组合）、`SVM_C_CANDIDATES`（C 值候选）。每组组合训练后取验证集 F1 最高者
- **早停机制**：`train_mlp.py` 中 `patience=5`，验证集 F1 连续 5 轮不涨即停止训练
- **SVM 概率校准**：LinearSVC 本身无 predict_proba，通过 `CalibratedClassifierCV(method='sigmoid', cv=5)` 校准后用于画 ROC
- **结果输出**：`experiment_log.csv`（每组超参数的详细记录）、`final_results.json`（最终测试集 F1/AUC）、`roc_curves.png`（四模型 ROC 曲线对比图）

### GPU 训练优化（`train_mlp.py` 双路径设计）

`train_mlp()` / `test_mlp()` 根据 `device.type` 自动选择路径：

| | GPU 路径 | CPU 路径 |
|---|---|---|
| 数据准备 | numpy → GPU tensor 一次性预加载（~800MB） | DataLoader + num_workers=4 |
| batch 迭代 | `train_epoch_gpu`：`torch.randperm` + GPU 直接切片 | `train_epoch`：传统 DataLoader 迭代 |
| 预测累积 | GPU tensor 列表 → epoch 末 `torch.cat` → 一次 `.cpu().numpy()` | 每 batch `.cpu().numpy()`（CPU 端无传输开销） |
| 验证 | `evaluate_gpu`：顺序切片，无 shuffle | `evaluate`：DataLoader |
| 消除的开销 | ① 每 batch 的 CPU→GPU 数据传输 ② 每 batch 的 GPU→CPU 预测同步 ③ DataLoader 的索引/线程开销 | — |

核心优化点：
- **直接切片**：跳过 DataLoader/TensorDataset，对 GPU tensor 直接 `X[idx]` 索引，零开销
- **延迟同步**：每 epoch 只在结束时调用一次 `.cpu().numpy()`，而不是每 batch 同步一次（原来 171 次/epoch）
- **shuffle 在 GPU 上**：`torch.randperm(N, device=X.device)` 在 GPU 上生成随机排列，无需 CPU 参与

## 实验结论（已知）

此数据集存在信息天花板（F1≈0.76, AUC≈0.845）。所有 MLP 超参数调整（深度、宽度、dropout、BN、学习率）对验证集 F1 的影响均 < 0.005，唯一显著影响的是 dropout=0 时深层网络会过拟合。SVM 不同 C 值结果完全一致（train_f1=0.7506, val_f1=0.7513）。
