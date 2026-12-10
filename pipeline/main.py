"""
Pipeline entry-point: raw CSV → cleaned → preprocessed → features → splits → datasets → EDA.

Usage:
    python -m pipeline.main --input scraping/data/raw/articles_raw_v2.csv
    python -m pipeline.main --input ... --skip-eda
    python -m pipeline.main --input ... --stem --strip-diacritics

Outputs (data/):
    processed/dataset_cleaned.csv           after cleaning
    processed/dataset_processed.csv         after preprocessing
    splits/train.csv / val.csv / test.csv   source-aware splits (text + metadata)
    data/datasets_v5/features_{train,val,test}.csv  52 engineered features (unscaled)
    data/datasets_v5/transformer_{train,val,test}.csv  title, content, label, source, odate
    data/datasets_v5/loso_full.csv                  full corpus for LOSO evaluation

    reports/cleaning/cleaning_report.txt
    reports/eda/*.png
"""
import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.cleaning   import clean_dataframe, format_cleaning_report
from pipeline.feature_engineering import build_datasets, ArticleFeatureExtractor
from pipeline.preprocessing import preprocess_dataframe
from pipeline.split      import source_aware_split, transformer_split, save_splits

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

PROJECT_ROOT  = Path(__file__).parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SPLITS_DIR    = PROJECT_ROOT / "data" / "splits"
REPORTS_DIR   = PROJECT_ROOT / "reports" / "cleaning"

for d in (PROCESSED_DIR, SPLITS_DIR, REPORTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Columns that pollute downstream datasets — kept only for dedup/cleaning
_DROP_FROM_SPLITS = [
    "article_id", "body_hash", "scraped_at", "label_name",
    "is_opinion", "scrape_method", "evidence", "rationale",
    "title_clean", "unique_vocab", "category",
    # text variants produced by preprocessing — only text_full_processed is kept
    "content_processed", "content_processed_full",
    "title_processed", "text_full_processed_full",
]


def main():
    parser = argparse.ArgumentParser(description="Albanian fake-news data pipeline")
    parser.add_argument("--input", required=True,
                        help="Path to raw CSV (articles_raw_v2.csv)")
    parser.add_argument("--skip-eda", action="store_true")
    parser.add_argument("--skip-raw-eda", action="store_true")
    parser.add_argument("--strip-diacritics", action="store_true")
    parser.add_argument("--stem", action="store_true")
    parser.add_argument("--val-size",  type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--near-dup-threshold", type=float, default=0.85)
    parser.add_argument("--output-dir", default="data/datasets_v5",
                        help="Output directory for feature / transformer / loso datasets")
    parser.add_argument("--no-balance", action="store_true",
                        help="Skip class balancing (default: undersample majority in TRAIN only)")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        logger.error("Input file not found: %s", input_path)
        sys.exit(1)

    # ── 1. Load ───────────────────────────────────────────────────────────────
    logger.info("Loading %s …", input_path)
    df_raw = pd.read_csv(input_path, encoding="utf-8-sig", low_memory=False)
    logger.info("Loaded %d rows × %d columns", *df_raw.shape)

    # ── 2. Raw EDA (pre-cleaning) ─────────────────────────────────────────────
    if not args.skip_eda and not args.skip_raw_eda:
        from pipeline.eda import run_raw_eda
        run_raw_eda(df_raw)

    # ── 3. Clean ──────────────────────────────────────────────────────────────
    df, cleaning_report = clean_dataframe(df_raw)
    report_text = format_cleaning_report(cleaning_report, df)
    (REPORTS_DIR / "cleaning_report.txt").write_text(report_text, encoding="utf-8")
    logger.info("Cleaning report → %s", REPORTS_DIR / "cleaning_report.txt")
    print(report_text)

    # Drop columns that are only needed during cleaning
    df_clean = df.drop(
        columns=[c for c in _DROP_FROM_SPLITS if c in df.columns],
        errors="ignore",
    )
    df_clean.to_csv(PROCESSED_DIR / "dataset_cleaned.csv", index=False, encoding="utf-8-sig")
    logger.info("Cleaned dataset → %s (%d rows)", PROCESSED_DIR / "dataset_cleaned.csv", len(df_clean))

    # ── 4. Preprocess ─────────────────────────────────────────────────────────
    df_proc = preprocess_dataframe(
        df_clean,
        text_col="content",
        remove_stopwords=True,
        strip_diacritics=args.strip_diacritics,
        stem=args.stem,
        dialect_col="dialect",
    )
    df_proc.to_csv(PROCESSED_DIR / "dataset_processed.csv", index=False, encoding="utf-8-sig")
    logger.info("Processed dataset → %s (%d rows)", PROCESSED_DIR / "dataset_processed.csv", len(df_proc))

    # ── 5. Source-aware split ─────────────────────────────────────────────────
    logger.info(
        "Splitting by source (val=%.0f%%, test=%.0f%%) …",
        args.val_size * 100, args.test_size * 100,
    )
    train_df, val_df, test_df = source_aware_split(
        df_proc,
        val_size=args.val_size,
        test_size=args.test_size,
        country_col="country",   # stratify on label×country to mix Kosovo/Albania in each split
    )

    _log_label_dist("Split distribution", train_df, val_df, test_df)
    # Undersampling removed: all models use class_weight="balanced" which
    # handles imbalance without discarding training articles.

    save_splits(train_df, val_df, test_df, SPLITS_DIR)

    # ── 5b. Random article-level split for transformer only ───────────────────
    # Baselines keep the source-aware split above. The transformer gets a
    # simple stratified random split so val/test contain articles from all
    # sources — this gives meaningful metrics for fine-tuning on RunPod.
    logger.info(
        "Generating random article-level split for transformer (val=%.0f%%, test=%.0f%%) …",
        args.val_size * 100, args.test_size * 100,
    )
    tr_train_df, tr_val_df, tr_test_df = transformer_split(
        df_proc,
        val_size=args.val_size,
        test_size=args.test_size,
    )
    _log_label_dist("Transformer split", tr_train_df, tr_val_df, tr_test_df)

    # ── 7. Build feature / transformer / LOSO datasets ────────────────────────
    datasets_dir = PROJECT_ROOT / args.output_dir
    logger.info("Building datasets → %s", datasets_dir)
    feat_extractor = build_datasets(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        corpus_df=df_proc,        # full pre-balance corpus for event clustering
        out_dir=str(datasets_dir),
        scale=False,
        transformer_train_df=tr_train_df,
        transformer_val_df=tr_val_df,
        transformer_test_df=tr_test_df,
    )

    # ── 8. EDA (on balanced splits — all three combined) ─────────────────────
    if not args.skip_eda:
        from pipeline.eda import run_eda
        all_splits_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
        feat_path = datasets_dir / "features_train.csv"
        feature_df = pd.read_csv(feat_path, encoding="utf-8-sig") if feat_path.exists() else None
        run_eda(all_splits_df, feature_df=feature_df)

    # ── Done ──────────────────────────────────────────────────────────────────
    print("\nPipeline complete.")
    print(f"  Cleaned      : {PROCESSED_DIR / 'dataset_cleaned.csv'}")
    print(f"  Processed    : {PROCESSED_DIR / 'dataset_processed.csv'}")
    print(f"  Splits       : {SPLITS_DIR}")
    print(f"  Datasets     : {datasets_dir}")
    if not args.skip_eda:
        print(f"  EDA plots    : {PROJECT_ROOT / 'reports' / 'eda'}")


# ── helpers ───────────────────────────────────────────────────────────────────

def _log_label_dist(tag: str, train_df, val_df, test_df) -> None:
    for name, split in [("train", train_df), ("val", val_df), ("test", test_df)]:
        vc = split["label"].value_counts().sort_index()
        parts = "  ".join(f"label={k}: {v}" for k, v in vc.items())
        logger.info("%s  %-6s  %s", tag, name, parts)


if __name__ == "__main__":
    main()
