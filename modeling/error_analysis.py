"""
Error analysis: surfaces misclassified examples and patterns.

Usage:
    python -m modeling.error_analysis --split test
    python -m modeling.error_analysis --model roberta_base
"""
import argparse
import json
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)

CHECKPOINTS_DIR = Path(__file__).parent / "checkpoints"
REPORTS_DIR     = Path(__file__).parent.parent / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_DISPLAY = {
    "lr": "Logistic Regression", "lgbm": "LightGBM", "xgb": "XGBoost",
    "catboost": "CatBoost", "roberta": "XLM-RoBERTa-base (local)",
    "roberta_base": "XLM-RoBERTa-base (Kaggle)", "roberta_large": "XLM-RoBERTa-large (Kaggle)",
    "soft_voting": "Soft Voting Ensemble", "stacking": "Stacking Ensemble",
}


def _load_test_df() -> pd.DataFrame:
    splits = Path(CHECKPOINTS_DIR).parent.parent / "data" / "splits" / "test.csv"
    if not splits.exists():
        raise FileNotFoundError(f"Test split not found at {splits}")
    return pd.read_csv(splits, encoding="utf-8-sig", low_memory=False)


def run_error_analysis(model_name: str = "stacking") -> pd.DataFrame:
    with open(CHECKPOINTS_DIR / "test_predictions.pkl", "rb") as f:
        predictions = pickle.load(f)
    y_true = np.load(CHECKPOINTS_DIR / "y_test.npy")

    best_thresholds = {}
    t_path = CHECKPOINTS_DIR / "best_thresholds.json"
    if t_path.exists():
        with open(t_path) as f:
            best_thresholds = json.load(f)

    if model_name not in predictions:
        available = list(predictions.keys())
        logger.warning("Model '%s' not found. Available: %s", model_name, available)
        model_name = available[-1]  # fallback to last (usually best ensemble)

    probs = predictions[model_name]
    t = best_thresholds.get(model_name, {}).get("threshold", 0.5)
    y_pred = (probs[:, 1] >= t).astype(int)

    test_df = _load_test_df()
    if len(test_df) != len(y_true):
        logger.warning("test.csv rows (%d) != y_test.npy rows (%d) — truncating", len(test_df), len(y_true))
        test_df = test_df.iloc[:len(y_true)].copy()

    test_df = test_df.copy()
    test_df["y_true"]   = y_true
    test_df["y_pred"]   = y_pred
    test_df["p_fake"]   = probs[:, 1]
    test_df["correct"]  = (y_true == y_pred).astype(int)
    test_df["error_type"] = "correct"
    test_df.loc[(y_true == 0) & (y_pred == 1), "error_type"] = "FP"  # real predicted fake
    test_df.loc[(y_true == 1) & (y_pred == 0), "error_type"] = "FN"  # fake predicted real

    errors = test_df[test_df["error_type"].isin(["FP", "FN"])].copy()
    logger.info("Total errors: %d  (FP=%d, FN=%d)",
                len(errors),
                (errors["error_type"] == "FP").sum(),
                (errors["error_type"] == "FN").sum())

    # ── analysis plots ────────────────────────────────────────────────────────
    out_dir = REPORTS_DIR / "error_analysis"
    out_dir.mkdir(exist_ok=True)

    _plot_error_by_column(errors, test_df, "dialect",  out_dir)
    _plot_error_by_column(errors, test_df, "country",  out_dir)
    _plot_error_by_length(errors, test_df, out_dir)
    _plot_confidence_distribution(test_df, out_dir)
    _plot_error_by_source(errors, out_dir)

    # Save CSV
    out_csv = out_dir / f"errors_{model_name}.csv"
    cols = [c for c in ["source", "title", "dialect", "country", "word_count", "pub_date",
                        "y_true", "y_pred", "p_fake", "error_type"] if c in errors.columns]
    errors[cols].to_csv(out_csv, index=False, encoding="utf-8-sig")
    logger.info("Error CSV saved → %s", out_csv)

    # Summary JSON
    summary = {
        "model": MODEL_DISPLAY.get(model_name, model_name),
        "threshold": t,
        "total_errors": int(len(errors)),
        "fp_count": int((errors["error_type"] == "FP").sum()),
        "fn_count": int((errors["error_type"] == "FN").sum()),
    }
    if "dialect" in errors.columns:
        summary["errors_by_dialect"] = errors.groupby("dialect")["error_type"].value_counts().to_dict()
    with open(out_dir / f"summary_{model_name}.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    logger.info("Error summary: %s", summary)
    return errors


def _plot_error_by_column(errors: pd.DataFrame, full: pd.DataFrame, col: str, out_dir: Path) -> None:
    if col not in errors.columns:
        return
    counts = errors.groupby([col, "error_type"]).size().unstack(fill_value=0)
    if counts.empty:
        return
    ax = counts.plot(kind="bar", figsize=(9, 5), color=["#e74c3c", "#e67e22"])
    ax.set_title(f"Errors by {col}")
    ax.set_xlabel(col); ax.set_ylabel("Count")
    plt.xticks(rotation=30, ha="right"); plt.tight_layout()
    plt.savefig(out_dir / f"errors_by_{col}.png", dpi=130, bbox_inches="tight")
    plt.close()


def _plot_error_by_length(errors: pd.DataFrame, full: pd.DataFrame, out_dir: Path) -> None:
    col = "word_count" if "word_count" in errors.columns else None
    if col is None:
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    for etype, color in [("FP", "#e74c3c"), ("FN", "#e67e22")]:
        subset = errors[errors["error_type"] == etype][col].dropna()
        if len(subset):
            ax.hist(subset, bins=30, alpha=0.6, label=etype, color=color)
    ax.set_title("Error Distribution by Article Length (word count)")
    ax.set_xlabel("Word Count"); ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "errors_by_length.png", dpi=130, bbox_inches="tight")
    plt.close()


def _plot_confidence_distribution(df: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, color, ls in [(1, "#e74c3c", "-"), (0, "#2ecc71", "--")]:
        for correct, alpha in [(True, 0.8), (False, 0.4)]:
            sub = df[(df["y_true"] == label) & (df["correct"] == int(correct))]["p_fake"]
            lbl = f"{'Fake' if label else 'Real'} — {'correct' if correct else 'error'}"
            ax.hist(sub, bins=40, alpha=alpha, label=lbl, color=color, linestyle=ls, histtype="step", lw=2)
    ax.set_title("Predicted P(fake) Distribution by True Label & Correctness")
    ax.set_xlabel("P(fake)"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "confidence_distribution.png", dpi=130, bbox_inches="tight")
    plt.close()


def _plot_error_by_source(errors: pd.DataFrame, out_dir: Path) -> None:
    if "source" not in errors.columns:
        return
    counts = errors["source"].value_counts().head(20)
    if counts.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 6))
    counts.plot(kind="barh", ax=ax, color="#e74c3c")
    ax.set_title("Top 20 Sources by Error Count")
    ax.set_xlabel("Errors"); ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(out_dir / "errors_by_source.png", dpi=130, bbox_inches="tight")
    plt.close()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="stacking", help="Model key to analyse")
    args = parser.parse_args()
    run_error_analysis(args.model)
    print(f"Error analysis saved → {REPORTS_DIR / 'error_analysis'}")


if __name__ == "__main__":
    main()
