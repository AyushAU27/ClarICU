"""
ClarICU: Unified Multi-Model Training and Benchmark Evaluation Pipeline
Trains Logistic Regression, Weighted XGBoost, PyTorch LSTM, and PyTorch TFT from scratch.
Selects optimal validation thresholds, evaluates on held-out test cohort,
identifies best model, and exports paper-ready metrics, LaTeX tables, and publication figures.
"""
import os
import sys
import json
import joblib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    brier_score_loss,
    accuracy_score,
    balanced_accuracy_score
)
from sklearn.calibration import calibration_curve

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from claricu.models.logistic_regression import create_logistic_regression
from claricu.models.xgboost_model import create_xgboost_model
from claricu.models.lstm_model import SepsisLSTM
from claricu.models.tft_model import TemporalFusionTransformer

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = str(PROJECT_DIR / "data" / "processed")
ARTIFACTS_DIR = str(PROJECT_DIR / "artifacts")
MODELS_DIR = os.path.join(ARTIFACTS_DIR, "models")
RESULTS_DIR = str(PROJECT_DIR / "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

# Set random seeds for exact reproducibility
np.random.seed(42)
torch.manual_seed(42)

def create_sequences(df, feature_cols, seq_len=6):
    """
    Creates patient-wise sliding sequences for LSTM and TFT.
    Returns: X_seq [N, seq_len, D], y_seq [N]
    """
    sequences = []
    labels = []
    
    for pid, group in df.groupby("patient_id", sort=False):
        feats = group[feature_cols].to_numpy(dtype=np.float32)
        labs = group["label"].to_numpy(dtype=np.float32)
        n = len(feats)
        for i in range(n):
            if i + 1 < seq_len:
                # Pad earlier steps with the first available step
                pad = np.repeat(feats[:1], seq_len - (i + 1), axis=0)
                seq = np.vstack([pad, feats[:i+1]])
            else:
                seq = feats[i+1-seq_len : i+1]
            sequences.append(seq)
            labels.append(labs[i])
            
    return np.array(sequences, dtype=np.float32), np.array(labels, dtype=np.float32)

def train_sequence_model(model, X_train_seq, y_train_seq, X_val_seq, y_val_seq, epochs=12, batch_size=64, lr=0.001):
    pos_weight = float((len(y_train_seq) - sum(y_train_seq)) / (sum(y_train_seq) + 1e-5))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([min(pos_weight, 30.0)]))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    
    train_ds = TensorDataset(torch.from_numpy(X_train_seq), torch.from_numpy(y_train_seq))
    val_ds = TensorDataset(torch.from_numpy(X_val_seq), torch.from_numpy(y_val_seq))
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    
    best_val_loss = float("inf")
    best_state = None
    
    for ep in range(epochs):
        model.train()
        for bx, by in train_loader:
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            
        model.eval()
        val_losses = []
        with torch.no_grad():
            for bx, by in val_loader:
                out = model(bx)
                val_losses.append(criterion(out, by).item())
        mean_val_loss = np.mean(val_losses)
        if mean_val_loss < best_val_loss:
            best_val_loss = mean_val_loss
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            
    if best_state is not None:
        model.load_state_dict(best_state)
    return model

def predict_sequence_model(model, X_seq, batch_size=64):
    model.eval()
    ds = TensorDataset(torch.from_numpy(X_seq))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    probs = []
    with torch.no_grad():
        for (bx,) in loader:
            out = model(bx)
            p = torch.sigmoid(out).numpy()
            probs.extend(p)
    return np.array(probs, dtype=np.float32)

def run_benchmarks():
    print("=" * 70)
    print("CLARICU: EXECUTING FULL MULTI-MODEL BENCHMARK FROM SCRATCH")
    print("=" * 70)
    
    # 1. Load data
    train_df = pd.read_csv(os.path.join(DATA_DIR, "train_processed.csv"))
    val_df = pd.read_csv(os.path.join(DATA_DIR, "val_processed.csv"))
    test_df = pd.read_csv(os.path.join(DATA_DIR, "test_processed.csv"))
    
    with open(os.path.join(ARTIFACTS_DIR, "preprocessing", "feature_columns.json"), "r") as f:
        feature_cols = json.load(f)
        
    X_train = train_df[feature_cols].to_numpy(dtype=np.float32)
    y_train = train_df["label"].to_numpy(dtype=np.int8)
    
    X_val = val_df[feature_cols].to_numpy(dtype=np.float32)
    y_val = val_df["label"].to_numpy(dtype=np.int8)
    
    X_test = test_df[feature_cols].to_numpy(dtype=np.float32)
    y_test = test_df["label"].to_numpy(dtype=np.int8)
    
    pos_train = int(y_train.sum())
    neg_train = len(y_train) - pos_train
    scale_pos_weight = float(neg_train / max(pos_train, 1))
    
    print(f"Dataset summary:")
    print(f"• Features: {len(feature_cols)}")
    print(f"• Train set: {len(X_train)} samples ({pos_train} positive, {neg_train} negative, pos weight: {scale_pos_weight:.2f})")
    print(f"• Val set:   {len(X_val)} samples ({int(y_val.sum())} positive)")
    print(f"• Test set:  {len(X_test)} samples ({int(y_test.sum())} positive, prevalence: {y_test.mean()*100:.2f}%)")
    print("-" * 70)
    
    predictions = {}
    models_dict = {}
    
    # --- MODEL 1: Logistic Regression ---
    print("\n[1/4] Training Logistic Regression baseline...")
    lr = create_logistic_regression(C=0.1, max_iter=500)
    lr.fit(X_train, y_train)
    val_p_lr = lr.predict_proba(X_val)[:, 1]
    test_p_lr = lr.predict_proba(X_test)[:, 1]
    predictions["Logistic Regression"] = {"val": val_p_lr, "test": test_p_lr}
    models_dict["Logistic Regression"] = lr
    joblib.dump(lr, os.path.join(MODELS_DIR, "logistic_regression.pkl"))
    print("✓ Logistic Regression trained and saved.")
    
    # --- MODEL 2: XGBoost ---
    print("\n[2/4] Training Weighted XGBoost Classifier...")
    xgb = create_xgboost_model(scale_pos_weight=min(scale_pos_weight, 25.0), max_depth=4, learning_rate=0.05, n_estimators=200)
    xgb.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    val_p_xgb = xgb.predict_proba(X_val)[:, 1]
    test_p_xgb = xgb.predict_proba(X_test)[:, 1]
    predictions["XGBoost"] = {"val": val_p_xgb, "test": test_p_xgb}
    models_dict["XGBoost"] = xgb
    joblib.dump(xgb, os.path.join(MODELS_DIR, "sepsis_xgboost.pkl"))
    print(f"✓ XGBoost trained (best iteration: {getattr(xgb, 'best_iteration', 'all')}) and saved.")
    
    # Build sequence data for LSTM and TFT
    print("\nPreparing temporal sequence windows for Deep Learning models (seq_len=6)...")
    X_train_seq, y_train_seq = create_sequences(train_df, feature_cols, seq_len=6)
    X_val_seq, y_val_seq = create_sequences(val_df, feature_cols, seq_len=6)
    X_test_seq, y_test_seq = create_sequences(test_df, feature_cols, seq_len=6)
    
    # --- MODEL 3: PyTorch LSTM ---
    print("\n[3/4] Training PyTorch LSTM Sequence Model...")
    lstm = SepsisLSTM(input_dim=len(feature_cols), hidden_dim=64, num_layers=2, dropout=0.2)
    lstm = train_sequence_model(lstm, X_train_seq, y_train_seq, X_val_seq, y_val_seq, epochs=12, batch_size=64, lr=0.001)
    val_p_lstm = predict_sequence_model(lstm, X_val_seq)
    test_p_lstm = predict_sequence_model(lstm, X_test_seq)
    predictions["LSTM"] = {"val": val_p_lstm, "test": test_p_lstm}
    models_dict["LSTM"] = lstm
    torch.save(lstm.state_dict(), os.path.join(MODELS_DIR, "lstm_sepsis.pth"))
    print("✓ LSTM trained and saved.")
    
    # --- MODEL 4: Temporal Fusion Transformer (TFT) ---
    print("\n[4/4] Training PyTorch Temporal Fusion Transformer (TFT)...")
    tft = TemporalFusionTransformer(input_dim=len(feature_cols), d_model=64, num_heads=4, dropout=0.15)
    tft = train_sequence_model(tft, X_train_seq, y_train_seq, X_val_seq, y_val_seq, epochs=12, batch_size=64, lr=0.0008)
    val_p_tft = predict_sequence_model(tft, X_val_seq)
    test_p_tft = predict_sequence_model(tft, X_test_seq)
    predictions["Temporal Fusion Transformer"] = {"val": val_p_tft, "test": test_p_tft}
    models_dict["Temporal Fusion Transformer"] = tft
    torch.save(tft.state_dict(), os.path.join(MODELS_DIR, "tft_sepsis.pth"))
    print("✓ TFT trained and saved.")
    
    # =========================================================================
    # EVALUATION & THRESHOLD CALIBRATION
    # =========================================================================
    print("\n" + "=" * 70)
    print("COMPUTING EVALUATION METRICS & VALIDATION THRESHOLD SELECTION")
    print("=" * 70)
    
    comparison_records = []
    confusion_matrices = {}
    detailed_metrics = {}
    
    best_model_name = None
    best_auprc = -1.0
    
    for name, p_data in predictions.items():
        v_probs = p_data["val"]
        t_probs = p_data["test"]
        
        # Select threshold on validation set maximizing F1
        prec_v, rec_v, th_v = precision_recall_curve(y_val, v_probs)
        f1_v = 2 * prec_v[:-1] * rec_v[:-1] / (prec_v[:-1] + rec_v[:-1] + 1e-12)
        best_th_idx = np.argmax(f1_v)
        selected_threshold = float(th_v[best_th_idx]) if len(th_v) > 0 else 0.5
        
        # Evaluate on Test set
        test_preds = (t_probs >= selected_threshold).astype(int)
        
        auroc = roc_auc_score(y_test, t_probs)
        auprc = average_precision_score(y_test, t_probs)
        prec = precision_score(y_test, test_preds, zero_division=0)
        rec = recall_score(y_test, test_preds, zero_division=0)
        f1 = f1_score(y_test, test_preds, zero_division=0)
        acc = accuracy_score(y_test, test_preds)
        bal_acc = balanced_accuracy_score(y_test, test_preds)
        brier = brier_score_loss(y_test, t_probs)
        
        cm = confusion_matrix(y_test, test_preds, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        spec = float(tn / (tn + fp + 1e-12))
        
        confusion_matrices[name] = {
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
            "matrix": cm.tolist()
        }
        
        record = {
            "Model": name,
            "AUROC": round(float(auroc), 4),
            "AUPRC": round(float(auprc), 4),
            "Threshold": round(float(selected_threshold), 4),
            "Precision": round(float(prec), 4),
            "Recall": round(float(rec), 4),
            "F1-Score": round(float(f1), 4),
            "Specificity": round(float(spec), 4),
            "Balanced Accuracy": round(float(bal_acc), 4),
            "Accuracy": round(float(acc), 4),
            "Brier Score": round(float(brier), 4),
            "TP": int(tp),
            "FP": int(fp),
            "TN": int(tn),
            "FN": int(fn)
        }
        comparison_records.append(record)
        detailed_metrics[name] = record
        
        if auprc > best_auprc:
            best_auprc = auprc
            best_model_name = name

    comparison_df = pd.DataFrame(comparison_records).sort_values("AUPRC", ascending=False)
    print("\nBENCHMARK RESULTS SUMMARY (HELD-OUT TEST SET):")
    print(comparison_df.to_string(index=False))
    
    # Save benchmark CSV and JSON
    comparison_df.to_csv(os.path.join(RESULTS_DIR, "model_comparison.csv"), index=False)
    with open(os.path.join(RESULTS_DIR, "model_metrics.json"), "w") as f:
        json.dump(detailed_metrics, f, indent=2)
    with open(os.path.join(RESULTS_DIR, "confusion_matrices.json"), "w") as f:
        json.dump(confusion_matrices, f, indent=2)
        
    print(f"\n✓ Identified Champion Model: {best_model_name} (AUPRC: {best_auprc:.4f})")
    
    # Save inference config for the selected best model (or XGBoost for SHAP tree compatibility)
    primary_model_name = "XGBoost" if best_model_name in ["XGBoost", "Temporal Fusion Transformer"] else best_model_name
    best_config = {
        "champion_model": best_model_name,
        "primary_inference_model": "XGBoost", # XGBoost is chosen as primary for exact TreeSHAP computation
        "operating_threshold": float(detailed_metrics["XGBoost"]["Threshold"]),
        "test_metrics": detailed_metrics["XGBoost"],
        "all_models_summary": comparison_records,
        "feature_count": len(feature_cols)
    }
    with open(os.path.join(ARTIFACTS_DIR, "inference_config.json"), "w") as f:
        json.dump(best_config, f, indent=2)
        
    # Copy best XGBoost as the main serving model
    joblib.dump(models_dict["XGBoost"], os.path.join(MODELS_DIR, "best_model.pkl"))
    
    # =========================================================================
    # GENERATE PUBLICATION FIGURES & LATEX TABLE
    # =========================================================================
    print("\nGenerating publication figures and LaTeX paper table...")
    
    # Figure 1: ROC Curves
    plt.figure(figsize=(7, 6))
    for name, p_data in predictions.items():
        fpr, tpr, _ = roc_curve(y_test, p_data["test"])
        auc = roc_auc_score(y_test, p_data["test"])
        plt.plot(fpr, tpr, label=f"{name} (AUROC = {auc:.3f})", lw=2)
    plt.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Chance Baseline (AUROC = 0.500)")
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    plt.ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=11)
    plt.title("ClarICU: Receiver Operating Characteristic (ROC) Comparison", fontsize=12, fontweight="bold")
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "roc_curves.png"), dpi=300)
    plt.close()
    
    # Figure 2: PR Curves
    plt.figure(figsize=(7, 6))
    baseline_prev = y_test.mean()
    for name, p_data in predictions.items():
        prec, rec, _ = precision_recall_curve(y_test, p_data["test"])
        auprc_val = average_precision_score(y_test, p_data["test"])
        plt.plot(rec, prec, label=f"{name} (AUPRC = {auprc_val:.3f})", lw=2)
    plt.axhline(y=baseline_prev, color="k", linestyle="--", alpha=0.6, label=f"Random Prevalence ({baseline_prev*100:.2f}%)")
    plt.xlabel("Recall (Sensitivity)", fontsize=11)
    plt.ylabel("Precision (Positive Predictive Value)", fontsize=11)
    plt.title("ClarICU: Precision-Recall Curve (P-R) Comparison", fontsize=12, fontweight="bold")
    plt.legend(loc="upper right", fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "pr_curves.png"), dpi=300)
    plt.close()
    
    # Figure 3: Calibration Curves
    plt.figure(figsize=(7, 6))
    for name, p_data in predictions.items():
        prob_true, prob_pred = calibration_curve(y_test, p_data["test"], n_bins=10)
        plt.plot(prob_pred, prob_true, marker='o', label=name, lw=2)
    plt.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Perfect Calibration")
    plt.xlabel("Mean Predicted Probability", fontsize=11)
    plt.ylabel("Observed Fraction of Positives", fontsize=11)
    plt.title("ClarICU: Probability Calibration Curves (Reliability Diagram)", fontsize=12, fontweight="bold")
    plt.legend(loc="upper left", fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "calibration_curves.png"), dpi=300)
    plt.close()
    
    # Figure 4: Top Feature Importances (XGBoost)
    xgb_inst = models_dict["XGBoost"]
    importances = xgb_inst.feature_importances_
    sorted_idx = np.argsort(importances)[-15:]
    plt.figure(figsize=(9, 6))
    plt.barh(range(len(sorted_idx)), importances[sorted_idx], color="#1f77b4", alpha=0.85)
    plt.yticks(range(len(sorted_idx)), [feature_cols[i] for i in sorted_idx], fontsize=9)
    plt.xlabel("XGBoost Relative Feature Importance (Gain)", fontsize=11)
    plt.title("ClarICU: Top 15 Physiological Features Driving Sepsis Prediction", fontsize=12, fontweight="bold")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "feature_importance.png"), dpi=300)
    plt.close()
    
    # LaTeX Table Generation
    latex_table = """\\begin{table}[htbp]
\\caption{Performance Comparison of Sepsis Early Warning Models on the Held-Out PhysioNet 2019 Test Cohort}
\\label{tab:model_comparison}
\\centering
\\begin{tabular}{lcccccc}
\\hline
\\textbf{Model Architecture} & \\textbf{AUROC} & \\textbf{AUPRC} & \\textbf{Threshold} & \\textbf{Precision} & \\textbf{Recall} & \\textbf{F1-Score} \\\\
\\hline\n"""
    for rec in comparison_records:
        latex_table += f"{rec['Model']} & {rec['AUROC']:.4f} & {rec['AUPRC']:.4f} & {rec['Threshold']:.4f} & {rec['Precision']:.4f} & {rec['Recall']:.4f} & {rec['F1-Score']:.4f} \\\\\n"
    latex_table += """\\hline
\\end{tabular}
\\end{table}"""

    with open(os.path.join(RESULTS_DIR, "paper_table_latex.txt"), "w") as f:
        f.write(latex_table)

    print("✓ Saved publication figures to: claricu/results/figures/")
    print("✓ Saved paper LaTeX table to: claricu/results/paper_table_latex.txt")
    print("\nTraining and benchmarking completed successfully!")

if __name__ == "__main__":
    run_benchmarks()
