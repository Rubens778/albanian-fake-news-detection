"""
Class balancing utilities.

Dataset imbalance: Real=6,724 / Fake=5,486 → ratio ≈ 1.23:1.

Primary strategy: undersample the majority class to exactly match the
minority class count.  Applied to all three splits (train, val, test) so
that all reported metrics reflect balanced 50/50 performance.

In-model weight correction is also available as a secondary option for
models that support class_weight (LightGBM, XGBoost, LR, XLM-RoBERTa).
"""
import logging

import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_class_weight

logger = logging.getLogger(__name__)


# ── class weights ─────────────────────────────────────────────────────────────

def compute_class_weights(y: np.ndarray) -> dict:
    """
    Return balanced class weights as a dict {label: weight}.

    Suitable for sklearn's `class_weight` parameter:
        LogisticRegression(class_weight=compute_class_weights(y_train))
    """
    classes = np.unique(y)
    weights = compute_class_weight("balanced", classes=classes, y=y)
    weight_dict = dict(zip(classes.tolist(), weights.tolist()))
    logger.info("Balanced class weights: %s", weight_dict)
    return weight_dict


def get_scale_pos_weight(y: np.ndarray) -> float:
    """
    scale_pos_weight for XGBoost = n_negative / n_positive.
    Call this when label=1 is the positive (fake) class.
    """
    n_neg = int((y == 0).sum())
    n_pos = int((y == 1).sum())
    ratio = n_neg / max(n_pos, 1)
    logger.info("scale_pos_weight (XGBoost): %.4f  (neg=%d / pos=%d)", ratio, n_neg, n_pos)
    return ratio


# ── resampling (apply only on training split) ──────────────────────────────────

def smote_resample(X, y: np.ndarray, random_state: int = 42, k_neighbors: int = 5):
    """
    SMOTE oversampling on the minority class.

    X may be a dense ndarray or a scipy sparse matrix.
    Only call on TRAINING data — never on val/test.
    Requires: pip install imbalanced-learn
    """
    try:
        from imblearn.over_sampling import SMOTE
    except ImportError:
        logger.warning(
            "imbalanced-learn not installed — SMOTE skipped. "
            "Install with: pip install imbalanced-learn"
        )
        return X, y

    sampler = SMOTE(random_state=random_state, k_neighbors=k_neighbors)
    X_res, y_res = sampler.fit_resample(X, y)
    logger.info(
        "SMOTE: %d → %d samples (+%d synthetic minority samples)",
        len(y), len(y_res), len(y_res) - len(y),
    )
    return X_res, y_res


def random_oversample(X, y: np.ndarray, random_state: int = 42):
    """
    Random oversampling (faster than SMOTE, suitable for sparse matrices).
    Only call on TRAINING data.
    Requires: pip install imbalanced-learn
    """
    try:
        from imblearn.over_sampling import RandomOverSampler
    except ImportError:
        logger.warning("imbalanced-learn not installed — RandomOverSampler skipped.")
        return X, y

    sampler = RandomOverSampler(random_state=random_state)
    X_res, y_res = sampler.fit_resample(X, y)
    before = {int(c): int((y == c).sum()) for c in np.unique(y)}
    after  = {int(c): int((y_res == c).sum()) for c in np.unique(y_res)}
    logger.info("RandomOverSampler: %s → %s", before, after)
    return X_res, y_res


def undersample_majority(
    df: pd.DataFrame,
    label_col: str = "label",
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Randomly undersample the majority class to match minority class count.
    Returns a new shuffled DataFrame with equal class counts.
    """
    counts   = df[label_col].value_counts()
    minority = int(counts.idxmin())
    majority = int(counts.idxmax())
    n_min    = int(counts[minority])

    maj_sample = df[df[label_col] == majority].sample(n=n_min, random_state=random_state)
    min_df     = df[df[label_col] == minority]
    balanced   = (
        pd.concat([maj_sample, min_df])
        .sample(frac=1, random_state=random_state)
        .reset_index(drop=True)
    )
    logger.info(
        "Undersampling majority class %d: %d → %d  |  total: %d → %d",
        majority, int(counts[majority]), n_min, len(df), len(balanced),
    )
    return balanced


def log_class_distribution(y: np.ndarray, tag: str = "") -> None:
    """Log class counts and imbalance ratio."""
    classes, counts = np.unique(y, return_counts=True)
    total = len(y)
    parts = [f"class {c}: {cnt} ({100*cnt/total:.1f}%)" for c, cnt in zip(classes, counts)]
    ratio = max(counts) / max(min(counts), 1)
    logger.info(
        "Class distribution%s: %s  |  majority/minority ratio=%.3f",
        f" [{tag}]" if tag else "", ", ".join(parts), ratio,
    )
