
from sqlalchemy import false
import torch
import numpy as np
import warnings
import json
import time
import os
import ast
import csv

from utils import load_and_preprocess_data, plot_all_roc_curves, ExperimentLogger
from models import create_mlp2, create_mlp3, create_mlp4
from train_mlp import train_mlp, test_mlp
from train_svm import train_svm_linear, train_svm_sgd, calibrate_svm, test_svm

warnings.filterwarnings("ignore")

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

# ============ 开关：设为 True 跳过 MLP 搜索，直接从 experiment_log.csv 恢复最佳配置 ============
SKIP_MLP_SEARCH = False


def run_experiment():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}\n")

    # ========== 1. 加载 & 预处理数据 ==========
    X_train, y_train, X_val, y_val, X_test, y_test = load_and_preprocess_data()
    print(f"\n数据维数 — train: {X_train.shape}, val: {X_val.shape}, test: {X_test.shape}\n")

    RESULTS = {}
    logger = ExperimentLogger()

    # ========== 2. MLP 超参数搜索 ==========
    # 你可以修改以下超参数候选列表来搜索更多组合
    MLP_CONFIGS = {
        "MLP-2layer": {
            "create_fn": create_mlp2,
            "hidden_dims_list": [
                [512, 256],   # 胖
                [256, 128],   # 中
                [128, 64],    # 瘦
            ],
        },
        "MLP-3layer": {
            "create_fn": create_mlp3,
            "hidden_dims_list": [
                [512, 256, 128],   # 胖
                [256, 128, 64],    # 中
                [128, 64, 32],     # 瘦
            ],
        },
        "MLP-4layer": {
            "create_fn": create_mlp4,
            "hidden_dims_list": [
                [512, 256, 128, 64],   # 胖
                [256, 128, 64, 32],    # 中
                [128, 64, 32, 16],     # 瘦
            ],
        },
    }

    # 所有 MLP 共享的超参数搜索空间
    MLP_SHARED_CONFIGS = [
    # ===== dropout 对比 =====
    {"activation": "relu", "dropout": 0.0, "use_bn": True,  "lr": 1e-3, "batch_size": 4096, "epochs": 30},  # 组1: 无dropout基准
    {"activation": "relu", "dropout": 0.2, "use_bn": True,  "lr": 1e-3, "batch_size": 4096, "epochs": 30},  # 组2: 轻量dropout
    {"activation": "relu", "dropout": 0.3, "use_bn": True,  "lr": 1e-3, "batch_size": 4096, "epochs": 30},  # 组3: 中度dropout
    {"activation": "relu", "dropout": 0.5, "use_bn": True,  "lr": 1e-3, "batch_size": 4096, "epochs": 30},  # 组4: 重度dropout
    # ===== BatchNorm 对比 =====
    {"activation": "relu", "dropout": 0.3, "use_bn": False, "lr": 1e-3, "batch_size": 4096, "epochs": 30},  # 组5: 无BN+有dropout
    {"activation": "relu", "dropout": 0.0, "use_bn": False, "lr": 1e-3, "batch_size": 4096, "epochs": 30},  # 组6: 无BN+无dropout
    # ===== 学习率对比 =====
    {"activation": "relu", "dropout": 0.3, "use_bn": True,  "lr": 5e-4, "batch_size": 4096, "epochs": 30},  # 组7: 中等学习率
    {"activation": "relu", "dropout": 0.3, "use_bn": True,  "lr": 1e-4, "batch_size": 4096, "epochs": 30},  # 组8: 小学习率
    # ===== batch_size 对比 =====
    {"activation": "relu", "dropout": 0.3, "use_bn": True,  "lr": 1e-3, "batch_size": 2048, "epochs": 30},  # 组9: 小batch
    {"activation": "relu", "dropout": 0.3, "use_bn": True,  "lr": 1e-3, "batch_size": 8192, "epochs": 30},  # 组10: 大batch
]


    print("=" * 70)
    print("开始训练 MLP 模型")
    print("=" * 70)

    if SKIP_MLP_SEARCH:
        log_path = os.path.join(OUTPUT_DIR, "experiment_log.csv")
        if not os.path.exists(log_path):
            print(f"[错误] {log_path} 不存在，无法恢复。请先把 SKIP_MLP_SEARCH 改为 False 完整跑一次。")
            return

        log_rows = []
        with open(log_path, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                log_rows.append(row)

        if not log_rows:
            print("[错误] experiment_log.csv 为空，无法恢复。")
            return

        for model_name, cfg in MLP_CONFIGS.items():
            print(f"\n{'='*50}")
            print(f"  {model_name} (从日志恢复最佳配置)")
            print(f"{'='*50}")

            mlp_rows = [r for r in log_rows if r["model"] == model_name and r["val_f1"]]
            if not mlp_rows:
                print(f"  警告: 日志中没有 {model_name} 的记录，跳过")
                continue

            best_row = max(mlp_rows, key=lambda r: float(r["val_f1"]))
            hidden_dims = ast.literal_eval(best_row["hidden_dims"])
            hp = {
                "activation": best_row["activation"],
                "dropout": float(best_row["dropout"]),
                "use_bn": best_row["use_bn"] == "True",
                "lr": float(best_row["lr"]),
                "batch_size": int(best_row["batch_size"]),
                "epochs": int(best_row["epochs"]) if best_row["epochs"] else 30,
            }
            print(f"  恢复: hidden={hidden_dims}, act={hp['activation']}, "
                  f"dropout={hp['dropout']}, bn={hp['use_bn']}, lr={hp['lr']}")

            model = cfg["create_fn"](
                hidden_dims=hidden_dims,
                activation=hp["activation"],
                dropout=hp["dropout"],
                use_bn=hp["use_bn"],
            )
            history, best_state, val_f1 = train_mlp(
                model, X_train, y_train, X_val, y_val,
                epochs=hp["epochs"],
                batch_size=hp["batch_size"],
                lr=hp["lr"],
                patience=5,
                device=device,
            )
            RESULTS[model_name] = {
                "model_name": model_name,
                "hidden_dims": hidden_dims,
                "hp": hp,
                "history": {k: [float(v) for v in vals] for k, vals in history.items()},
                "val_f1": float(val_f1),
                "state_dict": best_state,
            }
            print(f"  => 验证集 F1: {val_f1:.4f}")
    else:
        for model_name, cfg in MLP_CONFIGS.items():
            print(f"\n{'='*50}")
            print(f"  {model_name}")
            print(f"{'='*50}")

            best_run = None
            best_val_f1 = 0.0

            for hidden_dims in cfg["hidden_dims_list"]:
                for hp in MLP_SHARED_CONFIGS:
                    run_name = (f"hidden={hidden_dims}, act={hp['activation']}, "
                                f"dropout={hp['dropout']}, bn={hp['use_bn']}, "
                                f"lr={hp['lr']}, bs={hp['batch_size']}")

                    print(f"\n--- {run_name} ---")
                    model = cfg["create_fn"](
                        hidden_dims=hidden_dims,
                        activation=hp["activation"],
                        dropout=hp["dropout"],
                        use_bn=hp["use_bn"],
                    )

                    history, best_state, val_f1 = train_mlp(
                        model, X_train, y_train, X_val, y_val,
                        epochs=hp["epochs"],
                        batch_size=hp["batch_size"],
                        lr=hp["lr"],
                        patience=5,
                        device=device,
                    )

                    if val_f1 > best_val_f1:
                        best_val_f1 = val_f1
                        best_run = {
                            "model_name": model_name,
                            "hidden_dims": hidden_dims,
                            "hp": hp,
                            "history": {k: [float(v) for v in vals] for k, vals in history.items()},
                            "val_f1": float(val_f1),
                            "state_dict": best_state,
                        }

                    best_epoch = len(history["val_f1"]) - hp.get("patience", 5)
                    if best_epoch < 1:
                        best_epoch = len(history["val_f1"])
                    logger.log_mlp(model_name, hidden_dims, hp,
                                   train_f1=history["train_f1"][-1],
                                   val_f1=val_f1,
                                   val_auc=history["val_auc"][-1],
                                   best_epoch=best_epoch)

                    print(f"  => 验证集 F1: {val_f1:.4f}  (当前最佳: {best_val_f1:.4f})")

            print(f"\n[INFO] {model_name} 最佳验证 F1: {best_val_f1:.4f}")
            print(f"       超参数: hidden_dims={best_run['hidden_dims']}, "
                  f"act={best_run['hp']['activation']}, dropout={best_run['hp']['dropout']}, "
                  f"bn={best_run['hp']['use_bn']}, lr={best_run['hp']['lr']}")

            RESULTS[model_name] = best_run

    # ========== 3. SVM 超参数搜索 ==========
    print("\n" + "=" * 70)
    print("开始训练 SVM 模型")
    print("=" * 70)

    # LinearSVC 超参数搜索
    SVM_C_CANDIDATES = [0.01, 0.1, 1.0, 10.0, 100.0]

    best_svm = None
    best_svm_f1 = 0.0

    for C in SVM_C_CANDIDATES:
        print(f"\n--- LinearSVC: C={C} ---")
        svm_model, train_f1, val_f1 = train_svm_linear(
            X_train, y_train, X_val, y_val, C=C, max_iter=2000, dual=False
        )
        if val_f1 > best_svm_f1:
            best_svm_f1 = val_f1
            best_svm = {
                "model": svm_model,
                "C": C,
                "train_f1": float(train_f1),
                "val_f1": float(val_f1),
            }

        logger.log_svm("SVM-LinearSVC", C=C, max_iter=2000,
                       train_f1=train_f1, val_f1=val_f1)

    print(f"\n[INFO] SVM 最佳验证 F1: {best_svm_f1:.4f}  (C={best_svm['C']})")
    print("对最优 SVM 进行概率校准...")
    svm_calibrated = calibrate_svm(best_svm["model"], X_train, y_train, method='sigmoid')
    RESULTS["SVM"] = {"model": svm_calibrated, "best_C": best_svm["C"],
                       "val_f1": float(best_svm_f1)}

    # ========== 4. 测试集评估 ==========
    print("\n" + "=" * 70)
    print("测试集评估")
    print("=" * 70)

    roc_data = {}
    final_results = {}

    for model_name, run_data in RESULTS.items():
        print(f"\n--- {model_name} ---")

        if model_name == "SVM":
            result = test_svm(run_data["model"], X_test, y_test, calibrated=True)
        else:
            # 重建模型并加载最优 weight
            create_fn = MLP_CONFIGS[model_name]["create_fn"]
            model = create_fn(
                hidden_dims=run_data["hidden_dims"],
                activation=run_data["hp"]["activation"],
                dropout=run_data["hp"]["dropout"],
                use_bn=run_data["hp"]["use_bn"],
            )
            model.load_state_dict(
                {k: v.to(device) for k, v in run_data["state_dict"].items()}
            )
            result = test_mlp(model, X_test, y_test, batch_size=4096, device=device)

        print(f"  Test F1:  {result['f1']:.4f}")
        print(f"  Test AUC: {result['auc']:.4f}" if result['auc'] else "  Test AUC: N/A")

        final_results[model_name] = {
            "f1": float(result["f1"]),
            "auc": float(result["auc"]) if result["auc"] else None,
        }
        roc_data[model_name] = {
            "y_true": result["y_true"],
            "y_prob": result["y_prob"],
        }

    # ========== 5. 绘制 ROC 曲线 ==========
    print("\n正在绘制 ROC 曲线...")
    roc_path = os.path.join(OUTPUT_DIR, "roc_curves.png")
    plot_all_roc_curves(roc_data, save_path=roc_path)
    print(f"ROC 曲线已保存至: {roc_path}")

    # ========== 6. 汇总输出 ==========
    print("\n" + "=" * 70)
    print("最终结果汇总")
    print("=" * 70)
    print(f"\n{'模型':<15s} {'Test F1':>10s} {'Test AUC':>10s}")
    print("-" * 37)
    for name, res in final_results.items():
        f1_str = f"{res['f1']:.4f}"
        auc_str = f"{res['auc']:.4f}" if res['auc'] else "N/A"
        print(f"{name:<15s} {f1_str:>10s} {auc_str:>10s}")

    # 保存结果到 JSON
    result_json = {}
    for name, res in final_results.items():
        result_json[name] = {"f1": res["f1"], "auc": res["auc"]}
    json_path = os.path.join(OUTPUT_DIR, "final_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result_json, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存至: {json_path}")


if __name__ == "__main__":
    t_start = time.time()
    run_experiment()
    elapsed = time.time() - t_start
    print(f"\n总耗时: {elapsed / 60:.1f} 分钟")
