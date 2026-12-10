"""
Interpretability: SHAP for tree models + top LR/LR-meta token coefficients.

Usage:
    python -m modeling.interpretability
"""
import json
import logging
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

CHECKPOINTS_DIR = Path(__file__).parent / "checkpoints"
REPORTS_DIR     = Path(__file__).parent.parent / "reports"
SHAP_DIR        = REPORTS_DIR / "shap"
SHAP_DIR.mkdir(parents=True, exist_ok=True)


def _load_feature_matrix():
    """Reload test feature matrix using saved extractors."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from pipeline.feature_engineering import build_feature_matrix

    splits_dir = Path(__file__).parent.parent / "data" / "splits"
    test_csv   = splits_dir / "test.csv"
    if not test_csv.exists():
        raise FileNotFoundError(f"test.csv not found at {test_csv}")

    test_df = pd.read_csv(test_csv, encoding="utf-8-sig", low_memory=False)
    test_df["label"] = test_df["label"].astype(int)
    test_df.dropna(subset=["label"], inplace=True)
    if "text_full" not in test_df.columns and "content" in test_df.columns:
        test_df["text_full"] = test_df["title"].fillna("") + " " + test_df["content"].fillna("")

    tfidf_path = CHECKPOINTS_DIR / "tfidf_extractor.pkl"
    feat_path  = CHECKPOINTS_DIR / "feat_extractor.pkl"
    if not tfidf_path.exists():
        raise FileNotFoundError("tfidf_extractor.pkl not found — run train.py first")

    with open(tfidf_path, "rb") as f:
        tfidf = pickle.load(f)
    with open(feat_path, "rb") as f:
        stat = pickle.load(f)

    X_test, _, _, _ = build_feature_matrix(test_df, tfidf_extractor=tfidf, feat_extractor=stat, fit=False)
    return X_test, tfidf, stat, test_df


def _get_feature_names(tfidf, stat) -> list[str]:
    from pipeline.feature_engineering import ArticleFeatureExtractor
    tfidf_names = (
        tfidf._word_vec.get_feature_names_out().tolist() +
        tfidf._char_vec.get_feature_names_out().tolist()
    )
    stat_names = list(ArticleFeatureExtractor.FEATURE_NAMES)
    return tfidf_names + stat_names


def run_shap_lgbm() -> None:
    try:
        import shap
    except ImportError:
        logger.warning("shap not installed — skipping SHAP analysis. Run: pip install shap")
        return

    model_path = CHECKPOINTS_DIR / "lgbm" / "lgbm_model.pkl"
    if not model_path.exists():
        logger.warning("LightGBM checkpoint not found, skipping SHAP")
        return

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    X_test, tfidf, stat, _ = _load_feature_matrix()

    # SHAP works better on dense; use a background sample for speed
    import scipy.sparse as sp
    if sp.issparse(X_test):
        X_dense = X_test.toarray()
    else:
        X_dense = np.array(X_test)

    # Sample 500 rows for speed
    rng = np.random.default_rng(42)
    idx = rng.choice(len(X_dense), size=min(500, len(X_dense)), replace=False)
    X_sample = X_dense[idx]

    feature_names = _get_feature_names(tfidf, stat)
    if len(feature_names) != X_dense.shape[1]:
        feature_names = [f"f{i}" for i in range(X_dense.shape[1])]

    logger.info("Computing SHAP values on %d samples …", len(X_sample))
    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    # For binary, shap_values is a list [class0, class1]; use class 1 (fake)
    sv = shap_values[1] if isinstance(shap_values, list) else shap_values

    # Summary plot
    fig = plt.figure(figsize=(12, 9))
    shap.summary_plot(sv, X_sample, feature_names=feature_names,
                      max_display=30, show=False, plot_size=(12, 9))
    plt.title("SHAP Summary — LightGBM (Fake class)", pad=12)
    plt.tight_layout()
    plt.savefig(SHAP_DIR / "lgbm_shap_summary.png", dpi=130, bbox_inches="tight")
    plt.close()
    logger.info("SHAP summary saved → %s", SHAP_DIR / "lgbm_shap_summary.png")

    # Bar importance
    mean_abs = np.abs(sv).mean(axis=0)
    top_idx  = np.argsort(mean_abs)[-30:][::-1]
    top_names = [feature_names[i] for i in top_idx]
    top_vals  = mean_abs[top_idx]

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(range(len(top_names)), top_vals[::-1], color="#2c5282")
    ax.set_yticks(range(len(top_names)))
    ax.set_yticklabels(top_names[::-1], fontsize=9)
    ax.set_title("Top 30 Features by Mean |SHAP| — LightGBM")
    ax.set_xlabel("Mean |SHAP value|")
    plt.tight_layout()
    plt.savefig(SHAP_DIR / "lgbm_shap_bar.png", dpi=130, bbox_inches="tight")
    plt.close()

    # Save top features as JSON
    top_features = {top_names[i]: float(top_vals[i]) for i in range(len(top_names))}
    with open(SHAP_DIR / "lgbm_top_features.json", "w") as f:
        json.dump(top_features, f, indent=2, ensure_ascii=False)
    logger.info("SHAP bar chart saved → %s", SHAP_DIR / "lgbm_shap_bar.png")


def run_lr_token_analysis() -> None:
    model_path = CHECKPOINTS_DIR / "lr" / "lr_model.pkl"
    if not model_path.exists():
        logger.warning("LR checkpoint not found, skipping token analysis")
        return

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    X_test, tfidf, stat, _ = _load_feature_matrix()
    feature_names = _get_feature_names(tfidf, stat)
    if len(feature_names) != (model.coef_.shape[1] if hasattr(model, "coef_") else 0):
        feature_names = [f"f{i}" for i in range(model.coef_.shape[1])]

    coef = model.coef_[0]  # binary: shape (n_features,)

    # Top tokens for FAKE (positive coef) and REAL (negative coef)
    top_k = 30
    fake_idx = np.argsort(coef)[-top_k:][::-1]
    real_idx = np.argsort(coef)[:top_k]

    fake_tokens = [(feature_names[i], float(coef[i])) for i in fake_idx]
    real_tokens = [(feature_names[i], float(abs(coef[i]))) for i in real_idx]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 9))
    ax1.barh([t for t, _ in fake_tokens[::-1]], [v for _, v in fake_tokens[::-1]], color="#e74c3c")
    ax1.set_title(f"Top {top_k} tokens → FAKE (positive LR coef)", fontsize=11)
    ax1.set_xlabel("Coefficient value")
    ax1.tick_params(axis="y", labelsize=9)

    ax2.barh([t for t, _ in real_tokens[::-1]], [v for _, v in real_tokens[::-1]], color="#2ecc71")
    ax2.set_title(f"Top {top_k} tokens → REAL (negative LR coef)", fontsize=11)
    ax2.set_xlabel("|Coefficient value|")
    ax2.tick_params(axis="y", labelsize=9)

    plt.suptitle("Logistic Regression — Most Discriminative Tokens", fontsize=13)
    plt.tight_layout()
    plt.savefig(SHAP_DIR / "lr_top_tokens.png", dpi=130, bbox_inches="tight")
    plt.close()
    logger.info("LR top tokens saved → %s", SHAP_DIR / "lr_top_tokens.png")

    with open(SHAP_DIR / "lr_top_tokens.json", "w") as f:
        json.dump({"fake": fake_tokens, "real": real_tokens}, f, indent=2, ensure_ascii=False)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    run_shap_lgbm()
    run_lr_token_analysis()
    print(f"Interpretability outputs saved → {SHAP_DIR}")


if __name__ == "__main__":
    main()
