"""
数据加载、预处理、评估指标工具函数
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, roc_auc_score, roc_curve
import torch
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import os

# 数据文件路径
DATA_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_PATH = os.path.join(DATA_DIR, "train.csv")
VAL_PATH = os.path.join(DATA_DIR, "validation.csv")
TEST_PATH = os.path.join(DATA_DIR, "test.csv")

FEATURE_COLS = [f"f{i}" for i in range(285)]
TARGET_COL = "target"


class ExperimentLogger:
    """实验日志记录器，将每次超参数尝试写入 CSV 文件。

    用于实验报告中"超参数选择过程"的表格记录。
    """
    def __init__(self, save_dir=None):
        if save_dir is None:
            save_dir = DATA_DIR
        self.path = os.path.join(save_dir, "experiment_log.csv")
        self.columns = [
            "timestamp", "model", "hidden_dims", "activation", "dropout",
            "use_bn", "lr", "batch_size", "epochs", "C", "max_iter",
            "train_f1", "val_f1", "val_auc", "best_epoch", "note"
        ]
        self._write_header()

    def _write_header(self):
        if not os.path.exists(self.path):
            import csv
            with open(self.path, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.writer(f)
                writer.writerow(self.columns)

    def log_mlp(self, model_name, hidden_dims, hp, train_f1, val_f1,
                val_auc=None, best_epoch=None, note=""):
        import csv
        from datetime import datetime
        row = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "model": model_name,
            "hidden_dims": str(hidden_dims),
            "activation": hp.get("activation", ""),
            "dropout": hp.get("dropout", ""),
            "use_bn": hp.get("use_bn", ""),
            "lr": hp.get("lr", ""),
            "batch_size": hp.get("batch_size", ""),
            "epochs": hp.get("epochs", ""),
            "C": "",
            "max_iter": "",
            "train_f1": f"{train_f1:.4f}",
            "val_f1": f"{val_f1:.4f}",
            "val_auc": f"{val_auc:.4f}" if val_auc else "",
            "best_epoch": best_epoch if best_epoch else "",
            "note": note,
        }
        with open(self.path, "a", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow([row[c] for c in self.columns])

    def log_svm(self, model_name, C, max_iter, train_f1, val_f1, note=""):
        import csv
        from datetime import datetime
        row = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "model": model_name,
            "hidden_dims": "",
            "activation": "",
            "dropout": "",
            "use_bn": "",
            "lr": "",
            "batch_size": "",
            "epochs": "",
            "C": C,
            "max_iter": max_iter,
            "train_f1": f"{train_f1:.4f}",
            "val_f1": f"{val_f1:.4f}",
            "val_auc": "",
            "best_epoch": "",
            "note": note,
        }
        with open(self.path, "a", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow([row[c] for c in self.columns])


def load_and_preprocess_data():
    """加载三个数据集，进行标准化预处理，返回 numpy 数组。

    Returns:
        X_train, y_train: (700000, 285), (700000,)
        X_val,   y_val:   (200000, 285), (200000,)
        X_test,  y_test:  (100000, 285), (100000,)
    """
    print("正在读取训练集...")
    train_df = pd.read_csv(TRAIN_PATH)
    print(f"  训练集: {train_df.shape}")

    print("正在读取验证集...")
    val_df = pd.read_csv(VAL_PATH)
    print(f"  验证集: {val_df.shape}")

    print("正在读取测试集...")
    test_df = pd.read_csv(TEST_PATH)
    print(f"  测试集: {test_df.shape}")

    X_train = train_df[FEATURE_COLS].values.astype(np.float32)
    y_train = train_df[TARGET_COL].values.astype(np.int64)
    X_val = val_df[FEATURE_COLS].values.astype(np.float32)
    y_val = val_df[TARGET_COL].values.astype(np.int64)
    X_test = test_df[FEATURE_COLS].values.astype(np.float32)
    y_test = test_df[TARGET_COL].values.astype(np.int64)

    # 在训练集上拟合 scaler，然后 transform 全部三个集合
    print("正在进行标准化...")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    return X_train, y_train, X_val, y_val, X_test, y_test


class MLPDataset(Dataset):
    """PyTorch Dataset 包装器"""
    def __init__(self, X, y):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def create_dataloaders(X_train, y_train, X_val, y_val, batch_size=4096, num_workers=8):
    """创建训练和验证 DataLoader

    Args:
        num_workers: 数据加载线程数。设为 0 表示主线程加载（慢但兼容性好）。
                     设为 4~8 可并行加载，大幅减少 GPU 等待时间。
    """
    train_ds = MLPDataset(X_train, y_train)
    val_ds = MLPDataset(X_val, y_val)
    dl_kwargs = dict(batch_size=batch_size, pin_memory=True)
    if num_workers > 0:
        dl_kwargs.update(num_workers=num_workers, persistent_workers=True,
                         prefetch_factor=2)
    else:
        dl_kwargs["num_workers"] = 0
    train_loader = DataLoader(train_ds, shuffle=True, **dl_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **dl_kwargs)
    return train_loader, val_loader


def compute_metrics(y_true, y_pred, y_prob=None):
    """计算 F1, AUC(如果提供概率)"""
    f1 = f1_score(y_true, y_pred, average='binary')
    result = {"f1": f1}
    if y_prob is not None:
        auc = roc_auc_score(y_true, y_prob)
        result["auc"] = auc
    return result


def plot_roc_curve(y_true, y_prob, model_name, save_path=None):
    """绘制单条 ROC 曲线"""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    plt.plot(fpr, tpr, label=f"{model_name} (AUC={auc:.4f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.3)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend(loc="lower right")
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    return auc


def plot_all_roc_curves(results_dict, save_path=None):
    """绘制所有模型的 ROC 曲线到同一张图

    Args:
        results_dict: {model_name: {"y_true": ..., "y_prob": ...}}
    """
    plt.figure(figsize=(8, 6))
    for name, data in results_dict.items():
        fpr, tpr, _ = roc_curve(data["y_true"], data["y_prob"])
        auc = roc_auc_score(data["y_true"], data["y_prob"])
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.4f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.3)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves - All Models")
    plt.legend(loc="lower right")
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    else:
        plt.show()
    plt.close()
