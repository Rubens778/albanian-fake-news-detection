import json
import logging
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler
from sklearn.calibration import CalibratedClassifierCV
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


#load data
def load_data():
    train_df = pd.read_csv("data/processed/train.csv")
    val_df   = pd.read_csv("data/processed/val.csv")
    test_df  = pd.read_csv("data/processed/test.csv")

    # Combine train + val for final baseline training
    train_full = pd.concat([train_df, val_df]).reset_index(drop=True)

    X_train = train_full["text"].fillna("").tolist()
    y_train = train_full["label"].tolist()
    X_test  = test_df["text"].fillna("").tolist()
    y_test  = test_df["label"].tolist()

    logger.info(f"Train+Val: {len(X_train)} | Test: {len(X_test)}")
    return X_train, y_train, X_test, y_test, test_df


def load_class_weights(path: str = "data/processed/class_weights.json") -> dict:
    if os.path.exists(path):
        with open(path) as f:
            cw = json.load(f)
        return {int(k): v for k, v in cw.items()}
    logger.warning("class_weights.json not found — using balanced")
    return {0: 1.0, 1: 1.0}


#model definitions
def build_models(class_weights: dict) -> dict:
    """
    Three baselines, all handling class imbalance via class_weight.
    """
    tfidf_params = dict(
        max_features=60_000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
        strip_accents=None,   # preserve ë, ç
    )

    # Logistic Regression
    lr = Pipeline([
        ("tfidf", TfidfVectorizer(**tfidf_params)),
        ("clf",   LogisticRegression(
            C=1.0,
            max_iter=1000,
            class_weight=class_weights,
            random_state=42,
            solver="lbfgs",
            multi_class="auto",
        )),
    ])

    # LinearSVC (wrapped in CalibratedClassifierCV for probability estimates + AUC)
    svc_base = LinearSVC(
        C=0.5,
        max_iter=3000,
        class_weight=class_weights,
        random_state=42,
    )
    svm = Pipeline([
        ("tfidf",  TfidfVectorizer(**tfidf_params)),
        ("scaler", MaxAbsScaler()),
        ("clf",    CalibratedClassifierCV(svc_base, cv=3)),
    ])

    # Complement Naive Bayes specifically designed for imbalanced text
    nb = Pipeline([
        ("tfidf", TfidfVectorizer(**tfidf_params)),
        ("clf",   ComplementNB(alpha=0.1)),
    ])

    return {
        "Logistic Regression": lr,
        "LinearSVC (Calibrated)": svm,
        "Complement Naive Bayes": nb,
    }


#evaluation
def evaluate_model(name, pipeline, X_train, y_train, X_test, y_test):
    logger.info(f"Training {name} ...")
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    try:
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        auc    = roc_auc_score(y_test, y_prob)
    except Exception:
        y_prob = None
        auc    = None

    report   = classification_report(y_test, y_pred, target_names=["REAL", "FAKE"], digits=4)
    cm       = confusion_matrix(y_test, y_pred)
    acc      = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")

    logger.info(f"\n{name}\n{'-'*len(name)}\n{report}")
    if auc:
        logger.info(f"ROC-AUC: {auc:.4f}")

    return {
        "name":      name,
        "pipeline":  pipeline,
        "report":    report,
        "cm":        cm,
        "y_pred":    y_pred,
        "y_prob":    y_prob,
        "accuracy":  acc,
        "macro_f1":  macro_f1,
        "auc":       auc,
    }


#plots
def plot_confusion_matrices(results, out_path):
    n    = len(results)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, res in zip(axes, results):
        sns.heatmap(
            res["cm"], annot=True, fmt="d", cmap="Blues",
            xticklabels=["REAL", "FAKE"], yticklabels=["REAL", "FAKE"], ax=ax,
        )
        auc_str = f"  AUC={res['auc']:.3f}" if res["auc"] else ""
        ax.set_title(f"{res['name']}\nAcc={res['accuracy']:.3f}  F1={res['macro_f1']:.3f}{auc_str}")
        ax.set_ylabel("True"); ax.set_xlabel("Predicted")

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=150)
    logger.info(f"Confusion matrices → {out_path}")
    plt.close()


def plot_roc_curves(results, y_test, out_path):
    plt.figure(figsize=(8, 6))
    for res in results:
        if res["y_prob"] is None:
            continue
        fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
        auc = roc_auc_score(y_test, res["y_prob"])
        plt.plot(fpr, tpr, linewidth=2, label=f"{res['name']} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC Curves — Baseline Models")
    plt.legend(loc="lower right"); plt.grid(True, alpha=0.3)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=150)
    logger.info(f"ROC curves → {out_path}")
    plt.close()


def save_report(results, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("BASELINE MODEL RESULTS\n" + "="*60 + "\n\n")
        for res in results:
            f.write(f"Model: {res['name']}\n" + "-"*60 + "\n")
            f.write(res["report"])
            if res["auc"]:
                f.write(f"ROC-AUC: {res['auc']:.4f}\n")
            f.write("\n\n")
    logger.info(f"Report → {out_path}")


#entry point
if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    X_train, y_train, X_test, y_test, test_df = load_data()
    class_weights = load_class_weights()
    logger.info(f"Class weights: {class_weights}")

    models  = build_models(class_weights)
    results = []

    for name, pipeline in models.items():
        res = evaluate_model(name, pipeline, X_train, y_train, X_test, y_test)
        results.append(res)

        # Save trained model
        safe_name = name.replace(" ", "_").replace("(", "").replace(")", "")
        model_path = f"models/{safe_name}.joblib"
        joblib.dump(pipeline, model_path)
        logger.info(f"Model saved → {model_path}")

    plot_confusion_matrices(results, "reports/baseline_confusion_matrices.png")
    plot_roc_curves(results, y_test, "reports/baseline_roc_curves.png")
    save_report(results, "reports/baseline_results.txt")

    # Summary table
    print("\n" + "="*65)
    print(f"{'Model':<35} {'Accuracy':>10} {'Macro-F1':>10} {'AUC':>10}")
    print("-"*65)
    for res in results:
        auc_str = f"{res['auc']:.4f}" if res["auc"] else "   N/A"
        print(f"{res['name']:<35} {res['accuracy']:>10.4f} {res['macro_f1']:>10.4f} {auc_str:>10}")
    print("="*65)
