"""
MLP 训练模块
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
import time
from utils import MLPDataset


def train_epoch(model, loader, optimizer, criterion, device):
    """训练一个 epoch（CPU DataLoader 路径）"""
    model.train()
    total_loss = 0.0
    all_preds = []
    all_targets = []
    all_probs = []

    for X, y in loader:
        X, y = X.to(device), y.to(device).float()

        optimizer.zero_grad()
        preds = model(X)
        loss = criterion(preds, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * X.size(0)
        all_probs.append(preds.detach().cpu().numpy())
        all_preds.append((preds.detach().cpu().numpy() > 0.5).astype(int))
        all_targets.append(y.cpu().numpy().astype(int))

    avg_loss = total_loss / len(loader.dataset)
    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    y_prob = np.concatenate(all_probs)
    f1 = f1_score(y_true, y_pred, average='binary')
    auc = roc_auc_score(y_true, y_prob)
    return avg_loss, f1, auc


def evaluate(model, loader, criterion, device):
    """评估（CPU DataLoader 路径）"""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []
    all_probs = []

    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device).float()
            preds = model(X)
            loss = criterion(preds, y)

            total_loss += loss.item() * X.size(0)
            all_probs.append(preds.cpu().numpy())
            all_preds.append((preds.cpu().numpy() > 0.5).astype(int))
            all_targets.append(y.cpu().numpy().astype(int))

    avg_loss = total_loss / len(loader.dataset)
    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    y_prob = np.concatenate(all_probs)
    f1 = f1_score(y_true, y_pred, average='binary')
    auc = roc_auc_score(y_true, y_prob)
    return avg_loss, f1, auc, y_true, y_pred, y_prob


# ====== GPU 优化路径：直接切片 GPU tensor + epoch 末一次 CPU 同步 ======

def _to_numpy(t):
    """GPU tensor → numpy，统一转换入口"""
    return t.cpu().numpy()


def train_epoch_gpu(model, X, y, batch_size, optimizer, criterion, rng=None):
    """GPU 优化版训练：直接切片 GPU tensor，所有预测留在 GPU 上累积，epoch 末一次同步"""
    model.train()
    total_loss = 0.0
    all_probs = []
    all_targets = []
    N = X.shape[0]
    indices = torch.randperm(N, device=X.device) if rng is None else rng

    for start in range(0, N, batch_size):
        idx = indices[start:start + batch_size]
        Xb, yb = X[idx], y[idx].float()

        optimizer.zero_grad()
        preds = model(Xb)
        loss = criterion(preds, yb)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(idx)
        all_probs.append(preds.detach())
        all_targets.append(yb)

    avg_loss = total_loss / N
    y_prob = _to_numpy(torch.cat(all_probs))
    y_true = _to_numpy(torch.cat(all_targets)).astype(int)
    y_pred = (y_prob > 0.5).astype(int)
    f1 = f1_score(y_true, y_pred, average='binary')
    auc = roc_auc_score(y_true, y_prob)
    return avg_loss, f1, auc


def evaluate_gpu(model, X, y, batch_size, criterion):
    """GPU 优化版评估：顺序切片 GPU tensor，一次 CPU 同步"""
    model.eval()
    total_loss = 0.0
    all_probs = []
    all_targets = []
    N = X.shape[0]

    with torch.no_grad():
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            Xb, yb = X[start:end], y[start:end].float()
            preds = model(Xb)
            loss = criterion(preds, yb)

            total_loss += loss.item() * (end - start)
            all_probs.append(preds)
            all_targets.append(yb)

    avg_loss = total_loss / N
    y_prob = _to_numpy(torch.cat(all_probs))
    y_true = _to_numpy(torch.cat(all_targets)).astype(int)
    y_pred = (y_prob > 0.5).astype(int)
    f1 = f1_score(y_true, y_pred, average='binary')
    auc = roc_auc_score(y_true, y_prob)
    return avg_loss, f1, auc, y_true, y_pred, y_prob


def train_mlp(model, X_train, y_train, X_val, y_val,
              epochs=30, batch_size=4096, lr=1e-3, weight_decay=1e-5,
              patience=5, device=None, verbose=True):
    """训练 MLP 模型，带早停

    Args:
        model: MLP 模型实例
        X_train, y_train: 训练数据
        X_val, y_val: 验证数据
        epochs: 最大训练轮数
        batch_size: 批大小
        lr: 学习率
        weight_decay: L2 正则化系数
        patience: 早停耐心值（验证 F1 连续不提升的轮数）
        device: 训练设备

    Returns:
        history: 包含每轮的 train_loss, train_f1, val_loss, val_f1, val_auc
        best_model_state: 最优模型的 state_dict
        best_val_f1: 最佳验证集 F1
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)

    # GPU 数据预加载：将全部数据一次性搬到 GPU，消除每 batch 的 CPU→GPU 传输开销
    if device.type == "cuda":
        X_train_t = torch.from_numpy(X_train).to(device)
        y_train_t = torch.from_numpy(y_train).to(device)
        X_val_t = torch.from_numpy(X_val).to(device)
        y_val_t = torch.from_numpy(y_val).to(device)
    else:
        train_ds = MLPDataset(X_train, y_train)
        val_ds = MLPDataset(X_val, y_val)
        dl_kwargs = dict(batch_size=batch_size, num_workers=4,
                         pin_memory=True, persistent_workers=True, prefetch_factor=2)
        train_loader = DataLoader(train_ds, shuffle=True, **dl_kwargs)
        val_loader = DataLoader(val_ds, shuffle=False, **dl_kwargs)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=3
    )

    history = {"train_loss": [], "train_f1": [], "val_loss": [], "val_f1": [], "val_auc": []}
    best_val_f1 = 0.0
    best_state = None
    no_improve = 0

    use_gpu = device.type == "cuda"

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        if use_gpu:
            train_loss, train_f1, train_auc = train_epoch_gpu(
                model, X_train_t, y_train_t, batch_size, optimizer, criterion)
            val_loss, val_f1, val_auc, _, _, _ = evaluate_gpu(
                model, X_val_t, y_val_t, batch_size, criterion)
        else:
            train_loss, train_f1, train_auc = train_epoch(
                model, train_loader, optimizer, criterion, device)
            val_loss, val_f1, val_auc, _, _, _ = evaluate(
                model, val_loader, criterion, device)

        scheduler.step(val_f1)

        history["train_loss"].append(train_loss)
        history["train_f1"].append(train_f1)
        history["val_loss"].append(val_loss)
        history["val_f1"].append(val_f1)
        history["val_auc"].append(val_auc)

        elapsed = time.time() - t0
        if verbose:
            print(f"Epoch {epoch:3d}/{epochs} | "
                  f"train_loss: {train_loss:.4f} | train_f1: {train_f1:.4f} | "
                  f"val_loss: {val_loss:.4f} | val_f1: {val_f1:.4f} | val_auc: {val_auc:.4f} | "
                  f"time: {elapsed:.1f}s")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= patience:
            if verbose:
                print(f"早停于 epoch {epoch}，最佳 val_f1: {best_val_f1:.4f}")
            break

    # 恢复最优权重
    model.load_state_dict(best_state)
    return history, best_state, best_val_f1


def test_mlp(model, X_test, y_test, batch_size=4096, device=None):
    """在测试集上评估 MLP, 返回预测结果和指标"""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)
    model.eval()

    criterion = nn.BCELoss()

    if device.type == "cuda":
        X_t = torch.from_numpy(X_test).to(device)
        y_t = torch.from_numpy(y_test).to(device)
        test_loss, test_f1, test_auc, y_true, y_pred, y_prob = evaluate_gpu(
            model, X_t, y_t, batch_size, criterion)
    else:
        test_ds = MLPDataset(X_test, y_test)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                                 num_workers=4, pin_memory=True,
                                 persistent_workers=True, prefetch_factor=2)
        test_loss, test_f1, test_auc, y_true, y_pred, y_prob = evaluate(
            model, test_loader, criterion, device)
    return {
        "loss": test_loss,
        "f1": test_f1,
        "auc": test_auc,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
    }
