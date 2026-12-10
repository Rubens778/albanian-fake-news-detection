"""
Cross-country dialect leakage diagnostic.

Trains on one country exclusively and tests on each source from the other
country, then swaps directions.  Comparing these results against the mixed
LOSO numbers shows how much performance is driven by dialect (Tosk vs Gheg)
rather than genuine fake-news signals.

Two experimental directions:
  AL→KO : train on ALL Albania sources, test each Kosovo source
  KO→AL : train on ALL Kosovo sources, test each Albania source

Usage:
    python -m modeling.cross_country --data-dir data/datasets_v4
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

REPORTS_DIR = Path(__file__).parent.parent / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE     = 42
MIN_TEST_SAMPLES = 20
TFIDF_FEATURES   = 5000

META_COLS = {"label", "source", "odate", "content", "title", "country", "pub_date"}
DROP_FEATURES = {
    "src_is_kosovo", "temp_pub_year", "temp_pub_month", "temp_recency",
    "temp_days_since_pub", "temp_has_date", "emo_sentiment_ratio",
    "emo_title_sentiment", "cred_manipulation_score",
}

MODEL_NAMES = ["lr_poly", "svc"]


def _make_lr_poly():
    return Pipeline([
        ("poly",   PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)),
        ("scaler", StandardScaler()),
        ("lr",     LogisticRegression(C=0.1, solver="saga", max_iter=3000,
                                      class_weight="balanced", random_state=RANDOM_STATE)),
    ])


def _make_svc():
    return CalibratedClassifierCV(
        LinearSVC(C=1.0, max_iter=5000, class_weight="balanced", random_state=RANDOM_STATE),
        cv=3, method="isotonic",
    )


def load_data(data_dir: str):
    d = Path(data_dir)
    loso_path = d / "loso_full.csv"
    if not loso_path.exists():
        raise FileNotFoundError(f"loso_full.csv not found in {d}")
    df = pd.read_csv(loso_path, encoding="utf-8-sig", low_memory=False)
    df["label"] = df["label"].astype(int)
    feature_cols = [c for c in df.columns if c not in META_COLS and c not in DROP_FEATURES]
    logger.info("Loaded %d articles | %d features | countries: %s",
                len(df), len(feature_cols), df["country"].unique().tolist())
    return df, feature_cols


def run_direction(df, feature_cols, train_country: str, test_country: str):
    """Train on all train_country data, test on each test_country source."""
    train_df = df[df["country"] == train_country].reset_index(drop=True)
    test_sources = df[df["country"] == test_country]["source"].unique()

    has_text = "content" in df.columns

    X_tr = train_df[feature_cols].values.astype(np.float32)
    y_tr = train_df["label"].values

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)

    lr_poly = _make_lr_poly()
    lr_poly.fit(X_tr_s, y_tr)

    if has_text:
        tfidf = TfidfVectorizer(
            max_features=TFIDF_FEATURES, ngram_range=(1, 2),
            sublinear_tf=True, min_df=2, strip_accents=None,
        )
        tr_texts = (train_df["title"].fillna("") + " " + train_df["content"].fillna("")).tolist()
        X_tr_tfidf = tfidf.fit_transform(tr_texts)
        X_tr_svc = hstack([X_tr_tfidf, csr_matrix(X_tr_s)])
        svc = _make_svc()
        svc.fit(X_tr_svc, y_tr)
        logger.info("TF-IDF enabled for SVC (%d→%s direction)", TFIDF_FEATURES, test_country)
    else:
        svc = _make_svc()
        svc.fit(X_tr_s, y_tr)

    source_results = {}
    all_probs = {m: [] for m in MODEL_NAMES}
    all_labels = []

    for src in sorted(test_sources):
        src_df = df[df["source"] == src].reset_index(drop=True)
        n_test = len(src_df)
        true_label = int(src_df["label"].iloc[0])

        logger.info("  Test source: %-30s  n=%-4d  label=%s",
                    src, n_test, "Fake" if true_label == 1 else "Real")

        X_te = src_df[feature_cols].values.astype(np.float32)
        y_te = src_df["label"].values
        X_te_s = scaler.transform(X_te)

        proba_poly = lr_poly.predict_proba(X_te_s)[:, 1]
        preds_poly = (proba_poly >= 0.5).astype(int)
        acc_poly = float((preds_poly == y_te).mean())
        f1_poly  = float(f1_score(y_te, preds_poly, pos_label=1, zero_division=0))
        logger.info("           LR_POLY  acc=%.3f  f1_fake=%.3f", acc_poly, f1_poly)

        if has_text:
            te_texts = (src_df["title"].fillna("") + " " + src_df["content"].fillna("")).tolist()
            X_te_tfidf = tfidf.transform(te_texts)
            X_te_svc = hstack([X_te_tfidf, csr_matrix(X_te_s)])
        else:
            X_te_svc = X_te_s

        proba_svc = svc.predict_proba(X_te_svc)[:, 1]
        preds_svc = (proba_svc >= 0.5).astype(int)
        acc_svc = float((preds_svc == y_te).mean())
        f1_svc  = float(f1_score(y_te, preds_svc, pos_label=1, zero_division=0))
        logger.info("           SVC      acc=%.3f  f1_fake=%.3f", acc_svc, f1_svc)

        all_probs["lr_poly"].extend(proba_poly.tolist())
        all_probs["svc"].extend(proba_svc.tolist())
        all_labels.extend(y_te.tolist())

        if n_test >= MIN_TEST_SAMPLES:
            source_results[src] = {
                "n": n_test,
                "true_label": true_label,
                "lr_poly": {"acc": acc_poly, "f1_fake": f1_poly},
                "svc":     {"acc": acc_svc,  "f1_fake": f1_svc},
            }

    # Pooled metrics across all test sources in this direction
    pooled = {}
    y_arr = np.array(all_labels)
    for name in MODEL_NAMES:
        p_arr = np.array(all_probs[name])
        if len(np.unique(y_arr)) < 2:
            auc = float("nan")
        else:
            auc = float(roc_auc_score(y_arr, p_arr))
        preds = (p_arr >= 0.5).astype(int)
        f1 = float(f1_score(y_arr, preds, pos_label=1, zero_division=0))
        pooled[name] = {
            "pooled_auc":     auc,
            "pooled_eff_auc": max(auc, 1.0 - auc) if not np.isnan(auc) else float("nan"),
            "pooled_f1_fake": f1,
            "n": len(y_arr),
        }

    return source_results, pooled


def _print_direction(label: str, source_results: dict, pooled: dict):
    sep = "=" * 75
    print(f"\n{sep}")
    print(f"Cross-country: {label}")
    print(sep)
    print(f"{'Source':<28} {'N':>5} {'Class':>5} | {'LR_POLY':>10} {'SVC':>10}")
    print(f"{'':28} {'':5} {'':5} | {'acc':>10} {'acc':>10}")
    print("-" * 75)

    for lv, ls in [(0, "Real"), (1, "Fake")]:
        rows = [(s, r) for s, r in source_results.items() if r["true_label"] == lv]
        rows.sort(key=lambda x: -x[1]["n"])
        for src, res in rows:
            print(f"{src:<28} {res['n']:>5} {ls:>5} | "
                  f"{res['lr_poly']['acc']:>10.3f} {res['svc']['acc']:>10.3f}")
        if rows:
            print()

    print("-" * 75)
    for name in MODEL_NAMES:
        accs = [r[name]["acc"] for r in source_results.values()]
        if accs:
            print(f"Mean acc ({name:<8}): {np.mean(accs):.4f} ± {np.std(accs):.4f}")

    print()
    print("Pooled OOF metrics:")
    for name in MODEL_NAMES:
        p = pooled[name]
        print(f"  {name:<8}  AUC={p['pooled_auc']:.4f}  "
              f"eff_AUC={p['pooled_eff_auc']:.4f}  "
              f"F1-fake={p['pooled_f1_fake']:.4f}  (n={p['n']})")
    print(sep)


def run_cross_country(data_dir: str):
    df, feature_cols = load_data(data_dir)

    results = {}

    for train_c, test_c, label in [
        ("albania", "kosovo",  "Train=Albania → Test=Kosovo  (Tosk→Gheg)"),
        ("kosovo",  "albania", "Train=Kosovo  → Test=Albania (Gheg→Tosk)"),
    ]:
        logger.info("Running direction: %s", label)
        src_res, pooled = run_direction(df, feature_cols, train_c, test_c)
        _print_direction(label, src_res, pooled)
        results[f"{train_c}_to_{test_c}"] = {"per_source": src_res, "pooled": pooled}

    out_path = REPORTS_DIR / "cross_country_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info("Results saved → %s", out_path)
    return results


def main():
    parser = argparse.ArgumentParser(description="Cross-country dialect leakage diagnostic")
    parser.add_argument("--data-dir", default="data/datasets_v4")
    args = parser.parse_args()
    run_cross_country(args.data_dir)


if __name__ == "__main__":
    main()
