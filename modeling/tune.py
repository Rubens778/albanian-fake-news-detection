"""
Hyperparameter tuning with Optuna for LR, LinearSVC, LightGBM.

Usage:
    python -m modeling.tune --data data/processed/dataset_processed.csv
    python -m modeling.tune --data ... --n-trials 50 --model lgbm
"""
import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import optuna
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).parent.parent))
from pipeline.feature_engineering import build_feature_matrix

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s – %(message)s")
logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)

CHECKPOINTS_DIR = Path(__file__).parent / "checkpoints"
CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)


# ── objective functions ───────────────────────────────────────────────────────

def _objective_lr(trial, X_train, y_train, X_val, y_val):
    from sklearn.linear_model import LogisticRegression
    C       = trial.suggest_float("C", 1e-3, 1e2, log=True)
    penalty = trial.suggest_categorical("penalty", ["l1", "l2"])
    solver  = "saga" if penalty == "l1" else "lbfgs"
    model = LogisticRegression(
        C=C, penalty=penalty, solver=solver,
        max_iter=2000, class_weight="balanced", random_state=42, n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return f1_score(y_val, model.predict(X_val), average="macro", zero_division=0)


def _objective_svc(trial, X_train, y_train, X_val, y_val):
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.svm import LinearSVC
    C = trial.suggest_float("C", 1e-3, 1e2, log=True)
    base  = LinearSVC(C=C, max_iter=10000, class_weight="balanced", random_state=42)
    model = CalibratedClassifierCV(base, cv=3, method="isotonic")
    model.fit(X_train, y_train)
    return f1_score(y_val, model.predict(X_val), average="macro", zero_division=0)


def _objective_lgbm(trial, X_train, y_train, X_val, y_val):
    import lightgbm as lgb
    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "num_leaves":        trial.suggest_int("num_leaves", 31, 255),
        "max_depth":         trial.suggest_int("max_depth", -1, 15),
        "learning_rate":     trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
        "subsample":         trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha":         trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda":        trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        "n_estimators": 2000,
        "class_weight": "balanced",
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }
    callbacks = [lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)]
    model = lgb.LGBMClassifier(**params)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], callbacks=callbacks)
    return f1_score(y_val, model.predict(X_val), average="macro", zero_division=0)


_OBJECTIVES = {
    "lr":   _objective_lr,
    "svc":  _objective_svc,
    "lgbm": _objective_lgbm,
}


# ── main tuning function ──────────────────────────────────────────────────────

def tune_model(
    model_name: str,
    X_train, y_train,
    X_val, y_val,
    n_trials: int = 100,
) -> dict:
    if model_name not in _OBJECTIVES:
        raise ValueError(f"Unknown model: {model_name}. Choose from {list(_OBJECTIVES)}")
    obj = _OBJECTIVES[model_name]
    study = optuna.create_study(direction="maximize", study_name=f"{model_name}_tune")
    study.optimize(
        lambda trial: obj(trial, X_train, y_train, X_val, y_val),
        n_trials=n_trials,
        show_progress_bar=True,
    )
    best = study.best_params
    logger.info("[%s] Best params (val macro-F1=%.4f): %s", model_name, study.best_value, best)
    return best


def run_all_tuning(
    X_train, y_train,
    X_val, y_val,
    n_trials: int = 100,
    models: Optional[list[str]] = None,
) -> dict:
    targets = models or list(_OBJECTIVES.keys())
    best_params = {}
    for name in targets:
        logger.info("Tuning %s (%d trials)…", name, n_trials)
        best_params[name] = tune_model(name, X_train, y_train, X_val, y_val, n_trials)
    out_path = CHECKPOINTS_DIR / "best_hyperparams.json"
    with open(out_path, "w") as f:
        json.dump(best_params, f, indent=2)
    logger.info("Best hyperparams saved → %s", out_path)
    return best_params


# ── GroupKFold LGBM tuning (used by train.py --tune) ─────────────────────────

def tune_lgbm_groupkfold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    sources_train: np.ndarray,
    n_trials: int = 50,
) -> dict:
    """
    Tune LGBM with GroupKFold(5) and AUC objective.
    Search space follows the user-specified bounds.
    Saves best params to checkpoints/tuned_params.json.
    """
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    gkf = GroupKFold(n_splits=5)

    def objective(trial):
        params = {
            "objective":         "binary",
            "num_leaves":        trial.suggest_int("num_leaves", 15, 63),
            "max_depth":         trial.suggest_int("max_depth", 3, 8),
            "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 50),
            "reg_alpha":         trial.suggest_float("reg_alpha", 0.0, 1.0),
            "reg_lambda":        trial.suggest_float("reg_lambda", 0.0, 1.0),
            "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "subsample":         trial.suggest_float("subsample", 0.5, 1.0),
            "subsample_freq":    1,
            "n_estimators":      500,
            "class_weight":      "balanced",
            "random_state":      42,
            "n_jobs":            -1,
            "verbose":           -1,
        }
        fold_aucs = []
        for train_idx, val_idx in gkf.split(X_train, y_train, groups=sources_train):
            Xtr, Xvl = X_train[train_idx], X_train[val_idx]
            ytr, yvl = y_train[train_idx], y_train[val_idx]
            model = lgb.LGBMClassifier(**params)
            model.fit(Xtr, ytr)
            prob = model.predict_proba(Xvl)[:, 1]
            fold_aucs.append(roc_auc_score(yvl, prob))
        return float(np.mean(fold_aucs))

    study = optuna.create_study(direction="maximize", study_name="lgbm_gkf")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best = study.best_params
    logger.info("[lgbm_groupkfold] Best CV-AUC=%.4f  params=%s", study.best_value, best)

    out_path = CHECKPOINTS_DIR / "tuned_params.json"
    with open(out_path, "w") as f:
        json.dump({"lgbm": best, "cv_auc": study.best_value}, f, indent=2)
    logger.info("Tuned params saved → %s", out_path)
    return best


# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    import pandas as pd

    parser = argparse.ArgumentParser(description="Optuna hyperparameter tuning")
    parser.add_argument("--data", required=True, help="Path to processed CSV")
    parser.add_argument("--n-trials", type=int, default=100)
    parser.add_argument("--model", default="all", help="lr|svc|lgbm|all")
    args = parser.parse_args()

    data_p     = Path(args.data)
    splits_dir = data_p.parent.parent / "splits"

    X_train_df = pd.read_csv(splits_dir / "train.csv", encoding="utf-8-sig", low_memory=False)
    X_val_df   = pd.read_csv(splits_dir / "val.csv",   encoding="utf-8-sig", low_memory=False)

    for df in (X_train_df, X_val_df):
        df["label"] = df["label"].astype(int)
        df.dropna(subset=["label"], inplace=True)
        if "text_full" not in df.columns and "content" in df.columns:
            df["text_full"] = df["title"].fillna("") + " " + df["content"].fillna("")

    X_train_feat, tfidf, stat, _ = build_feature_matrix(X_train_df, fit=True)
    X_val_feat,   _,     _,   _ = build_feature_matrix(X_val_df, tfidf_extractor=tfidf, feat_extractor=stat, fit=False)

    y_train = np.array(X_train_df["label"])
    y_val   = np.array(X_val_df["label"])

    models = None if args.model == "all" else [args.model]
    run_all_tuning(X_train_feat, y_train, X_val_feat, y_val, n_trials=args.n_trials, models=models)


if __name__ == "__main__":
    main()
