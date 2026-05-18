"""
SVM 训练模块
使用 LinearSVC(线性 SVM)，适合大数据集
"""
from sklearn.svm import LinearSVC
from sklearn.linear_model import SGDClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import f1_score, roc_auc_score


def train_svm_linear(X_train, y_train, X_val, y_val,
                     C=1.0, max_iter=2000, dual=False, verbose=True):
    """使用 LinearSVC 训练 SVM

    Args:
        C: 正则化系数(越小正则化越强)
        max_iter: 最大迭代次数
        dual: 是否使用对偶形式(n_samples > n_features 时建议 False)
    """
    if verbose:
        print(f"[SVM-LinearSVC] 训练中... C={C}, max_iter={max_iter}")

    model = LinearSVC(C=C, max_iter=max_iter, dual=dual, random_state=42, verbose=0)
    model.fit(X_train, y_train)

    # 训练集指标
    train_pred = model.predict(X_train)
    train_f1 = f1_score(y_train, train_pred, average='binary')

    # 验证集指标
    val_pred = model.predict(X_val)
    val_f1 = f1_score(y_val, val_pred, average='binary')

    if verbose:
        print(f"  train_f1: {train_f1:.4f} | val_f1: {val_f1:.4f}")

    return model, train_f1, val_f1


def train_svm_sgd(X_train, y_train, X_val, y_val,
                  alpha=1e-4, max_iter=2000, verbose=True):
    """使用 SGDClassifier(loss='hinge') 训练线性 SVM，适合更大数据集

    Args:
        alpha: L2 正则化系数
        max_iter: 最大迭代次数
    """
    if verbose:
        print(f"[SVM-SGD] 训练中... alpha={alpha}, max_iter={max_iter}")

    model = SGDClassifier(loss='hinge', penalty='l2', alpha=alpha,
                          max_iter=max_iter, random_state=42, verbose=0)
    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    train_f1 = f1_score(y_train, train_pred, average='binary')

    val_pred = model.predict(X_val)
    val_f1 = f1_score(y_val, val_pred, average='binary')

    if verbose:
        print(f"  train_f1: {train_f1:.4f} | val_f1: {val_f1:.4f}")

    return model, train_f1, val_f1


def calibrate_svm(model, X_train, y_train, method='sigmoid'):
    """对 SVM 进行概率校准，使 predict_proba 可用

    校准后的模型可以输出概率，用于绘制 ROC 曲线和计算 AUC。
    使用 cv=5 在训练集上做 5 折交叉验证校准。
    """
    calibrated = CalibratedClassifierCV(
        model, method=method, cv=5
    )
    calibrated.fit(X_train, y_train)
    return calibrated


def test_svm(model, X_test, y_test, calibrated=False):
    """在测试集上评估 SVM

    Returns:
        dict: 包含 f1, auc(如果已校准), y_true, y_pred, y_prob(如果已校准)
    """
    if calibrated:
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        y_prob = None

    y_pred = model.predict(X_test)
    f1 = f1_score(y_test, y_pred, average='binary')
    auc = roc_auc_score(y_test, y_prob) if y_prob is not None else None

    return {
        "f1": f1,
        "auc": auc,
        "y_true": y_test,
        "y_pred": y_pred,
        "y_prob": y_prob,
    }
