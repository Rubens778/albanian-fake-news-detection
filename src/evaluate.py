import json
import logging
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


#laod test data
def load_test_data():
    test_df = pd.read_csv("data/processed/test.csv")
    X_test  = test_df["text"].fillna("").tolist()
    y_test  = test_df["label"].tolist()
    return test_df, X_test, y_test


def load_val_data():
    val_df = pd.read_csv("data/processed/val.csv")
    X_val  = val_df["text"].fillna("").tolist()
    y_val  = val_df["label"].tolist()
    return X_val, y_val


#baseline predictions
def get_baseline_predictions(X_test, X_val):
    """Load all three baseline models and get predictions + probabilities."""
    model_map = {
        "Logistic Regression":    "models/Logistic_Regression.joblib",
        "LinearSVC":              "models/LinearSVC_Calibrated.joblib",
        "Complement Naive Bayes": "models/Complement_Naive_Bayes.joblib",
    }
    results = {}
    for name, path in model_map.items():
        if not os.path.exists(path):
            logger.warning(f"Model not found: {path} — skipping")
            continue
        pipeline      = joblib.load(path)
        preds         = pipeline.predict(X_test)
        val_preds     = pipeline.predict(X_val)
        try:
            probs     = pipeline.predict_proba(X_test)[:, 1]
            val_probs = pipeline.predict_proba(X_val)[:, 1]
        except Exception:
            probs     = None
            val_probs = None
        results[name] = {
            "preds":     preds,
            "probs":     probs,
            "val_preds": val_preds,
            "val_probs": val_probs,
        }
        logger.info(f"Loaded {name}")
    return results


#transformer predictions
@torch.no_grad()
def get_transformer_predictions(X_test, X_val, max_length=256):
    """Load best XLM-RoBERTa checkpoint and get predictions + probabilities."""
    model_path = "models/xlm-roberta-finetuned/best"
    if not os.path.exists(model_path):
        logger.warning(f"Transformer model not found at {model_path}")
        return {}, {}

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model     = AutoModelForSequenceClassification.from_pretrained(
        model_path, ignore_mismatched_sizes=True
    ).to(DEVICE)
    model.eval()

    def run_inference(texts):
        all_preds, all_probs = [], []
        for i in range(0, len(texts), 16):
            batch = texts[i: i + 16]
            enc   = tokenizer(
                batch, max_length=max_length,
                padding="max_length", truncation=True, return_tensors="pt",
            )
            enc   = {k: v.to(DEVICE) for k, v in enc.items()}
            out   = model(**enc)
            probs = torch.softmax(out.logits, dim=-1)[:, 1].cpu().numpy()
            preds = out.logits.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_probs.extend(probs)
        return np.array(all_preds), np.array(all_probs)

    test_preds, test_probs = run_inference(X_test)
    val_preds,  val_probs  = run_inference(X_val)

    logger.info("Loaded XLM-RoBERTa predictions.")
    return (
        {"preds": test_preds, "probs": test_probs, "val_preds": val_preds, "val_probs": val_probs},
    )


#threshold optimization
def find_optimal_threshold(y_val, val_probs):
    """Search threshold 0.3→0.7 on val set, pick best macro-F1."""
    best_t  = 0.5
    best_f1 = 0.0
    for t in np.arange(0.30, 0.71, 0.02):
        preds = (val_probs >= t).astype(int)
        f1    = f1_score(y_val, preds, average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t  = t
    logger.info(f"Optimal threshold: {best_t:.2f}  (val macro-F1={best_f1:.4f})")
    return best_t


#ensemble optimization
def find_optimal_ensemble(y_val, transformer_val_probs, svm_val_probs, threshold):
    """Search alpha 0.3→0.7 on val set for best ensemble weight."""
    best_alpha = 0.5
    best_f1    = 0.0
    for alpha in np.arange(0.30, 0.71, 0.05):
        ens   = alpha * transformer_val_probs + (1 - alpha) * svm_val_probs
        preds = (ens >= threshold).astype(int)
        f1    = f1_score(y_val, preds, average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1    = f1
            best_alpha = alpha
    logger.info(f"Optimal ensemble alpha: {best_alpha:.2f}  (val macro-F1={best_f1:.4f})")
    return best_alpha


#plotting functions
def plot_roc_curves(all_results, y_test, out_path):
    plt.figure(figsize=(9, 7))
    styles = ["-", "--", "-.", ":", "-", "--"]
    widths = [1.5, 1.5, 1.5, 1.5, 2.5, 3.0]

    for (name, res), ls, lw in zip(all_results.items(), styles, widths):
        if res.get("probs") is None:
            continue
        fpr, tpr, _ = roc_curve(y_test, res["probs"])
        auc = roc_auc_score(y_test, res["probs"])
        plt.plot(fpr, tpr, linestyle=ls, linewidth=lw, label=f"{name} (AUC={auc:.3f})")

    plt.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random")
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title("ROC Curves — All Models", fontsize=13)
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=150)
    logger.info(f"ROC curves → {out_path}")
    plt.close()


def plot_comparison_bar(all_results, y_test, out_path):
    names, accs, f1s = [], [], []
    for name, res in all_results.items():
        names.append(name)
        accs.append(accuracy_score(y_test, res["preds"]))
        f1s.append(f1_score(y_test, res["preds"], average="macro"))

    x     = np.arange(len(names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(13, 6))
    b1 = ax.bar(x - width / 2, accs, width, label="Accuracy",  color="#4C72B0")
    b2 = ax.bar(x + width / 2, f1s,  width, label="Macro-F1",  color="#DD8452")

    # Highlight ensemble bar
    for bar in [b1[-1], b2[-1]]:
        bar.set_edgecolor("black")
        bar.set_linewidth(2)

    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Comparison — Albanian Fake News Detection", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=11)
    ax.grid(True, axis="y", alpha=0.3)
    ax.axhline(0.90, color="green", linestyle="--", alpha=0.4, label="90% line")

    for bar in list(b1) + list(b2):
        ax.annotate(
            f"{bar.get_height():.3f}",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 3), textcoords="offset points",
            ha="center", fontsize=9,
        )

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=150)
    logger.info(f"Comparison chart → {out_path}")
    plt.close()


def plot_per_source(test_df, best_preds, y_test, out_path):
    df = test_df.copy()
    df["predicted"] = best_preds
    df["true"]      = y_test
    df["correct"]   = df["predicted"] == df["true"]

    source_acc = (
        df.groupby(["source", "label"])["correct"]
        .mean().reset_index()
        .rename(columns={"correct": "accuracy"})
    )
    source_acc["type"] = source_acc["label"].map({0: "REAL", 1: "FAKE"})

    fig, ax = plt.subplots(figsize=(13, 7))
    colors = source_acc["type"].map({"REAL": "#4C72B0", "FAKE": "#DD8452"})
    bars   = ax.barh(source_acc["source"], source_acc["accuracy"], color=colors)

    ax.axvline(0.5, color="red",   linestyle="--", alpha=0.4, label="Random (0.5)")
    ax.axvline(0.9, color="green", linestyle="--", alpha=0.4, label="90% line")
    ax.set_xlabel("Accuracy", fontsize=12)
    ax.set_title("Per-Source Accuracy — Ensemble Model", fontsize=13)
    ax.set_xlim(0, 1.05)

    # Add value labels
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{w:.2f}", va="center", fontsize=9)

    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(color="#4C72B0", label="REAL source"),
        Patch(color="#DD8452", label="FAKE source"),
    ], fontsize=10)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    logger.info(f"Per-source accuracy → {out_path}")
    plt.close()


def plot_confusion_matrix(y_true, y_pred, out_path, title, acc, f1):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["REAL", "FAKE"], yticklabels=["REAL", "FAKE"],
    )
    plt.title(f"{title}\nAcc={acc:.3f}  Macro-F1={f1:.3f}")
    plt.ylabel("True"); plt.xlabel("Predicted")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=150)
    logger.info(f"Confusion matrix → {out_path}")
    plt.close()


#error analysis
def error_analysis(test_df, preds, y_test, out_path):
    df = test_df.copy()
    df["predicted"] = preds
    df["true"]      = y_test
    df["correct"]   = df["predicted"] == df["true"]

    errors = df[~df["correct"]].copy()
    errors["error_type"] = errors.apply(
        lambda r: "False Positive (predicted FAKE, was REAL)"
        if r["predicted"] == 1 else "False Negative (predicted REAL, was FAKE)",
        axis=1,
    )
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    errors[["title", "source", "true", "predicted", "error_type"]].to_csv(out_path, index=False)

    fp = (errors["error_type"].str.startswith("False Positive")).sum()
    fn = len(errors) - fp
    logger.info(f"Error analysis → {out_path}")
    logger.info(f"  Total errors : {len(errors)} / {len(df)}")
    logger.info(f"  False Positive (REAL misclassified as FAKE): {fp}")
    logger.info(f"  False Negative (FAKE misclassified as REAL): {fn}")
    return errors


#final summary
def save_final_summary(all_results, y_test, out_path):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("ALBANIAN FAKE NEWS DETECTION — FINAL RESULTS\n")
        f.write("=" * 65 + "\n\n")
        f.write(f"{'Model':<40} {'Accuracy':>10} {'Macro-F1':>10} {'AUC':>10}\n")
        f.write("-" * 65 + "\n")
        for name, res in all_results.items():
            acc = accuracy_score(y_test, res["preds"])
            f1  = f1_score(y_test, res["preds"], average="macro")
            auc = f"{roc_auc_score(y_test, res['probs']):.4f}" if res.get("probs") is not None else "  N/A"
            f.write(f"{name:<40} {acc:>10.4f} {f1:>10.4f} {auc:>10}\n")

        f.write("\n\nDetailed Classification Reports\n" + "=" * 65 + "\n")
        for name, res in all_results.items():
            f.write(f"\n{name}\n{'-'*len(name)}\n")
            f.write(classification_report(
                y_test, res["preds"],
                target_names=["REAL", "FAKE"], digits=4
            ))
    logger.info(f"Final summary → {out_path}")



if __name__ == "__main__":
    os.makedirs("reports", exist_ok=True)

    test_df, X_test, y_test = load_test_data()
    X_val, y_val            = load_val_data()
    logger.info(f"Test: {len(test_df)} | Val: {len(X_val)}")

    baseline_results = get_baseline_predictions(X_test, X_val)

    transformer_result = get_transformer_predictions(X_test, X_val)
    has_transformer = len(transformer_result) > 0
    if has_transformer:
        tr = transformer_result[0]
    else:
        tr = None

    best_threshold = 0.5
    if has_transformer and tr["val_probs"] is not None:
        best_threshold = find_optimal_threshold(y_val, tr["val_probs"])
        tuned_preds    = (tr["probs"] >= best_threshold).astype(int)
    else:
        tuned_preds = tr["preds"] if has_transformer else None

    svm_res    = baseline_results.get("LinearSVC")
    best_alpha = None
    ens_preds  = None
    ens_probs  = None

    if has_transformer and svm_res is not None and svm_res["val_probs"] is not None:
        best_alpha = find_optimal_ensemble(
            y_val, tr["val_probs"], svm_res["val_probs"], best_threshold
        )
        ens_probs = best_alpha * tr["probs"] + (1 - best_alpha) * svm_res["probs"]
        ens_preds = (ens_probs >= best_threshold).astype(int)

    all_results = {}
    for name, res in baseline_results.items():
        all_results[name] = {"preds": res["preds"], "probs": res["probs"]}

    if has_transformer:
        all_results["XLM-RoBERTa (t=0.5)"] = {
            "preds": tr["preds"], "probs": tr["probs"]
        }
        if tuned_preds is not None:
            all_results[f"XLM-RoBERTa (t={best_threshold:.2f})"] = {
                "preds": tuned_preds, "probs": tr["probs"]
            }

    if ens_preds is not None:
        all_results[f"Ensemble (α={best_alpha:.2f} XLM-R + {1-best_alpha:.2f} SVM)"] = {
            "preds": ens_preds, "probs": ens_probs
        }

    plot_roc_curves(all_results, y_test, "reports/roc_curves_all.png")
    plot_comparison_bar(all_results, y_test, "reports/full_comparison.png")

    # Best model for per-source and error analysis
    best_name  = list(all_results.keys())[-1]   
    best_preds = all_results[best_name]["preds"]

    plot_per_source(test_df, best_preds, y_test, "reports/per_source_accuracy.png")
    error_analysis(test_df, best_preds, y_test, "reports/error_analysis.csv")
    plot_confusion_matrix(
        y_test, best_preds,
        "reports/best_model_confusion_matrix.png",
        title=best_name,
        acc=accuracy_score(y_test, best_preds),
        f1=f1_score(y_test, best_preds, average="macro"),
    )

    save_final_summary(all_results, y_test, "reports/final_summary.txt")

    print("\n" + "="*70)
    print("FINAL RESULTS — Albanian Fake News Detection")
    print("="*70)
    print(f"{'Model':<45} {'Acc':>8} {'F1':>8} {'AUC':>8}")
    print("-"*70)
    for name, res in all_results.items():
        acc = accuracy_score(y_test, res["preds"])
        f1  = f1_score(y_test, res["preds"], average="macro")
        auc = f"{roc_auc_score(y_test, res['probs']):.4f}" if res.get("probs") is not None else "  N/A"
        marker = " ← BEST" if name == best_name else ""
        print(f"{name:<45} {acc:>8.4f} {f1:>8.4f} {auc:>8}{marker}")
    print("="*70)
    logger.info(" Evaluation complete. Check reports/ folder.")
