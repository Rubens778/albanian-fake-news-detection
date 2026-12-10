"""
Exploratory Data Analysis for the Albanian fake-news dataset.

Two entry points:
  run_raw_eda(df_raw)          — call BEFORE cleaning (shows raw data stats)
  run_eda(df, feature_df)      — call AFTER cleaning + preprocessing

Plots saved to reports/eda/:
  [raw]   raw_class_distribution.png
  [raw]   raw_missing_data.png
  [raw]   raw_source_distribution.png

  class_distribution.png
  source_distribution.png
  source_label_heatmap.png
  dialect_country_distribution.png
  text_length_distributions.png
  temporal_trends.png
  temporal_dow.png
  top_1grams.png / top_2grams.png / top_3grams.png
  wordclouds.png
  vocabulary_richness.png
  feature_correlations.png
  feature_vs_label_boxplots.png
"""
import logging
import warnings
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

REPORTS_DIR = Path(__file__).parent.parent / "reports" / "eda"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

LABEL_MAP  = {0: "Real", 1: "Fake"}
PALETTE    = {0: "#2ecc71", 1: "#e74c3c"}
C_REAL     = "#2ecc71"
C_FAKE     = "#e74c3c"

sns.set_theme(style="whitegrid", font_scale=1.1)


# ══════════════════════════════════════════════════════════════════════════════
#  Public entry points
# ══════════════════════════════════════════════════════════════════════════════

def run_raw_eda(df_raw: pd.DataFrame) -> None:
    """
    EDA on the RAW (pre-cleaning) dataset.
    Call this before clean_dataframe() to document the starting state.
    """
    logger.info("Running RAW EDA on %d articles …", len(df_raw))
    df = df_raw.copy()

    _plot_missing_data(df, prefix="raw_")
    _plot_class_distribution(df, prefix="raw_")
    _plot_source_distribution(df, prefix="raw_")

    if "word_count" in df.columns:
        _plot_raw_length_stats(df)

    _print_raw_summary(df)
    logger.info("Raw EDA plots saved to %s", REPORTS_DIR)


def run_eda(df: pd.DataFrame, feature_df: Optional[pd.DataFrame] = None) -> None:
    """
    Full EDA on the cleaned + preprocessed dataset.

    Parameters
    ----------
    df         : preprocessed article DataFrame (title, content, label, source, …)
    feature_df : optional pre-computed feature DataFrame (features_{train/val/test}.csv).
                 If None, attempts to load data/datasets/features_train.csv automatically.
    """
    logger.info("Running EDA on %d articles …", len(df))
    df = df.copy()
    df["label_name"] = df["label"].map(LABEL_MAP)

    if "word_count" not in df.columns:
        df["word_count"] = df["content"].apply(lambda t: len(str(t).split()))
    if "char_count" not in df.columns:
        df["char_count"] = df["content"].apply(len)
    if "title_word_count" not in df.columns:
        df["title_word_count"] = df["title"].apply(lambda t: len(str(t).split()))

    _plot_class_distribution(df)
    _plot_source_distribution(df)
    _plot_source_label_heatmap(df)
    _plot_text_length_distribution(df)
    _plot_dialect_country(df)
    _plot_temporal_trends(df)
    _plot_ngrams(df, n=1, top_k=20)
    _plot_ngrams(df, n=2, top_k=20)
    _plot_ngrams(df, n=3, top_k=15)
    _try_wordcloud(df)
    _plot_vocabulary_richness(df)

    # Auto-load feature_df if not supplied
    if feature_df is None:
        _feat_path = Path(__file__).parent.parent / "data" / "datasets" / "features_train.csv"
        if _feat_path.exists():
            try:
                feature_df = pd.read_csv(_feat_path, encoding="utf-8-sig")
                logger.info("Auto-loaded feature_df from %s", _feat_path)
            except Exception as exc:
                logger.warning("Could not auto-load feature_df: %s", exc)

    if feature_df is not None and not feature_df.empty:
        _plot_feature_correlations(feature_df)
        _plot_feature_vs_label(feature_df)

    _print_summary(df)
    logger.info("EDA plots saved to %s", REPORTS_DIR)


# ══════════════════════════════════════════════════════════════════════════════
#  Plot functions
# ══════════════════════════════════════════════════════════════════════════════

def _plot_missing_data(df: pd.DataFrame, prefix: str = "") -> None:
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if missing.empty:
        logger.info("No missing values — skipping missing_data plot")
        return

    fig, ax = plt.subplots(figsize=(10, max(3, len(missing) * 0.4)))
    pct  = (missing / len(df) * 100).round(1)
    bars = ax.barh(missing.index[::-1], pct.values[::-1], color="#e67e22")
    ax.set_xlabel("Missing (%)")
    ax.set_title(f"Missing Values by Column {'(raw)' if prefix else ''}", fontsize=14)
    for bar, val in zip(bars, pct.values[::-1]):
        ax.text(
            bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%", va="center", fontsize=9,
        )
    plt.tight_layout()
    _save(f"{prefix}missing_data.png")


def _plot_class_distribution(df: pd.DataFrame, prefix: str = "") -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    counts = df["label"].value_counts().sort_index()

    axes[0].bar(
        [LABEL_MAP.get(l, str(l)) for l in counts.index],
        counts.values,
        color=[PALETTE.get(l, "#888") for l in counts.index],
        edgecolor="white", linewidth=0.8,
    )
    axes[0].set_title("Class Distribution (count)", fontsize=14)
    axes[0].set_ylabel("Count")
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 10, f"{v:,}", ha="center", fontsize=11)

    axes[1].pie(
        counts.values,
        labels=[LABEL_MAP.get(l, str(l)) for l in counts.index],
        colors=[PALETTE.get(l, "#888") for l in counts.index],
        autopct="%1.1f%%",
        startangle=90,
        wedgeprops=dict(edgecolor="white"),
    )
    axes[1].set_title("Class Distribution (%)", fontsize=14)
    plt.tight_layout()
    _save(f"{prefix}class_distribution.png")


def _plot_source_distribution(df: pd.DataFrame, prefix: str = "") -> None:
    if "source" not in df.columns:
        return
    source_counts = (
        df.groupby(["source", "label"]).size().unstack(fill_value=0)
    )
    source_counts.columns = [LABEL_MAP.get(c, str(c)) for c in source_counts.columns]
    source_counts["_total"] = source_counts.sum(axis=1)
    source_counts = source_counts.sort_values("_total", ascending=False).drop(columns="_total")

    n_sources = len(source_counts)
    fig, ax = plt.subplots(figsize=(14, max(5, n_sources * 0.35)))
    colors = [C_REAL if c == "Real" else C_FAKE for c in source_counts.columns]
    source_counts.plot(kind="barh", ax=ax, color=colors, edgecolor="white")
    ax.set_title(
        f"Article Count by Source {'(raw)' if prefix else ''}", fontsize=14
    )
    ax.set_xlabel("Count")
    ax.set_ylabel("")
    ax.legend(title="Label", loc="lower right")
    plt.tight_layout()
    _save(f"{prefix}source_distribution.png")


def _plot_source_label_heatmap(df: pd.DataFrame) -> None:
    if "source" not in df.columns:
        return
    pivot = (
        df.groupby(["source", "label_name"]).size()
        .unstack(fill_value=0)
        .sort_index()
    )
    if pivot.empty:
        return
    fig, ax = plt.subplots(figsize=(8, max(5, len(pivot) * 0.35)))
    sns.heatmap(
        pivot, annot=True, fmt="d", cmap="Blues",
        linewidths=0.5, ax=ax, cbar=True,
    )
    ax.set_title("Articles per Source × Label", fontsize=13)
    ax.set_xlabel("Label")
    ax.set_ylabel("")
    plt.tight_layout()
    _save("source_label_heatmap.png")


def _plot_text_length_distribution(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), squeeze=False)
    metrics = [
        ("word_count",       "Word Count (content)",    0, 0),
        ("char_count",       "Character Count (content)", 0, 1),
        ("title_word_count", "Word Count (title)",      1, 0),
    ]
    for col, title, r, c in metrics:
        ax = axes[r][c]
        for label, grp in df.groupby("label"):
            clip_val = grp[col].quantile(0.99)
            grp[col].clip(upper=clip_val).plot.hist(
                ax=ax, bins=50, alpha=0.65,
                label=LABEL_MAP.get(label, str(label)),
                color=PALETTE.get(label, "#888"),
            )
        ax.set_title(title, fontsize=12)
        ax.set_xlabel(col.replace("_", " ").title())
        ax.set_ylabel("Frequency")
        ax.legend()

    # stats table
    ax = axes[1][1]
    ax.axis("off")
    stats = (
        df.groupby("label_name")[["word_count", "char_count", "title_word_count"]]
        .describe().round(1).T
    )
    row_labels = [f"{feat} {stat}" for feat, stat in stats.index]
    tbl = ax.table(
        cellText=stats.values, rowLabels=row_labels,
        colLabels=stats.columns, cellLoc="center", loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    ax.set_title("Descriptive Statistics", fontsize=12, pad=12)
    plt.tight_layout()
    _save("text_length_distributions.png")


def _plot_raw_length_stats(df: pd.DataFrame) -> None:
    """Simple word-count histogram for the raw dataset."""
    fig, ax = plt.subplots(figsize=(10, 5))
    for label, grp in df.groupby("label"):
        grp["word_count"].clip(upper=grp["word_count"].quantile(0.99)).plot.hist(
            ax=ax, bins=50, alpha=0.65,
            label=LABEL_MAP.get(label, str(label)),
            color=PALETTE.get(label, "#888"),
        )
    ax.set_title("Raw Word Count Distribution by Label", fontsize=13)
    ax.set_xlabel("Word Count")
    ax.set_ylabel("Frequency")
    ax.legend(title="Label")
    plt.tight_layout()
    _save("raw_text_length.png")


def _plot_dialect_country(df: pd.DataFrame) -> None:
    cols = [c for c in ("dialect", "country") if c in df.columns]
    if not cols:
        return
    fig, axes = plt.subplots(1, len(cols), figsize=(7 * len(cols), 5), squeeze=False)
    for ax, col in zip(axes[0], cols):
        counts = df.groupby([col, "label"]).size().unstack(fill_value=0)
        counts.columns = [LABEL_MAP.get(c, str(c)) for c in counts.columns]
        col_colors = [C_REAL if c == "Real" else C_FAKE for c in counts.columns]
        counts.plot(kind="bar", ax=ax, color=col_colors, edgecolor="white")
        ax.set_title(f"{col.title()} Distribution by Label", fontsize=13)
        ax.set_xlabel(col.title())
        ax.set_ylabel("Count")
        ax.tick_params(axis="x", rotation=0)
        ax.legend(title="Label")
    plt.tight_layout()
    _save("dialect_country_distribution.png")


def _plot_temporal_trends(df: pd.DataFrame) -> None:
    if "pub_date" not in df.columns:
        return
    temp = df[["pub_date", "label"]].copy()
    temp["pub_date"] = pd.to_datetime(temp["pub_date"], errors="coerce")
    temp = temp.dropna(subset=["pub_date"])
    if temp.empty or temp["pub_date"].dt.date.nunique() < 3:
        logger.info(
            "Temporal plot skipped: fewer than 3 unique publication dates "
            "(most pub_dates appear to be scrape dates, not true publication dates)"
        )
        return

    temp["year_month"] = temp["pub_date"].dt.to_period("M")
    monthly = (
        temp.groupby(["year_month", "label"]).size()
        .unstack(fill_value=0)
    )
    monthly.index = monthly.index.astype(str)
    monthly.columns = [LABEL_MAP.get(c, str(c)) for c in monthly.columns]

    fig, ax = plt.subplots(figsize=(16, 5))
    monthly.plot(ax=ax, color=[C_REAL, C_FAKE], linewidth=1.8, marker="o", markersize=3)
    n_dates = temp["pub_date"].dt.date.nunique()
    ax.set_title(
        f"Article Volume Over Time by Label\n"
        f"(Note: {n_dates} unique publication dates — may include scrape-date fallbacks)",
        fontsize=13,
    )
    ax.set_xlabel("Month")
    ax.set_ylabel("Article Count")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(title="Label")
    plt.tight_layout()
    _save("temporal_trends.png")

    # day-of-week subplot
    dow_map = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}
    temp["dow"] = temp["pub_date"].dt.dayofweek
    dow_counts = (
        temp.groupby(["dow", "label"]).size()
        .unstack(fill_value=0)
    )
    dow_counts.index = [dow_map.get(i, str(i)) for i in dow_counts.index]
    dow_counts.columns = [LABEL_MAP.get(c, str(c)) for c in dow_counts.columns]

    fig2, ax2 = plt.subplots(figsize=(8, 4))
    dow_counts.plot(kind="bar", ax=ax2, color=[C_REAL, C_FAKE], edgecolor="white")
    ax2.set_title("Publication Day of Week by Label", fontsize=13)
    ax2.set_xlabel("Day")
    ax2.set_ylabel("Count")
    ax2.tick_params(axis="x", rotation=0)
    ax2.legend(title="Label")
    fig2.tight_layout()
    _save("temporal_dow.png")


def _plot_ngrams(df: pd.DataFrame, n: int, top_k: int) -> None:
    for _candidate in ("text_full_processed", "content"):
        if _candidate in df.columns:
            text_col = _candidate
            break
    else:
        text_col = "content"
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), squeeze=False)
    groups = list(df.groupby("label"))
    for ax, (label, grp) in zip(axes[0], groups):
        corpus = grp[text_col].fillna("").tolist()
        vec    = CountVectorizer(ngram_range=(n, n), max_features=top_k * 10, min_df=2)
        try:
            X = vec.fit_transform(corpus)
        except ValueError:
            ax.set_title(f"Top {n}-grams — {LABEL_MAP.get(label, str(label))} (no data)")
            continue
        counts    = np.asarray(X.sum(axis=0)).ravel()
        vocab     = vec.get_feature_names_out()
        top_idx   = counts.argsort()[::-1][:top_k]
        top_terms = [vocab[i] for i in top_idx]
        top_cnts  = counts[top_idx]

        ax.barh(top_terms[::-1], top_cnts[::-1], color=PALETTE.get(label, "#888"))
        ax.set_title(
            f"Top {top_k} {n}-grams — {LABEL_MAP.get(label, str(label))}", fontsize=12
        )
        ax.set_xlabel("Frequency")
    for ax in axes[0][len(groups):]:
        ax.axis("off")
    plt.tight_layout()
    _save(f"top_{n}grams.png")


def _try_wordcloud(df: pd.DataFrame) -> None:
    try:
        from wordcloud import WordCloud
    except ImportError:
        logger.info("wordcloud not installed — skipping wordclouds")
        return

    for _candidate in ("text_full_processed", "content"):
        if _candidate in df.columns:
            text_col = _candidate
            break
    else:
        text_col = "content"
    groups = list(df.groupby("label"))
    if len(groups) < 2:
        logger.warning("Only one label class present — skipping wordcloud")
        return

    fig, axes = plt.subplots(1, 2, figsize=(18, 7), squeeze=False)
    for ax, (label, grp) in zip(axes[0], groups):
        text = " ".join(grp[text_col].fillna("").tolist())
        if not text.strip():
            ax.axis("off")
            ax.set_title(f"Word Cloud — {LABEL_MAP.get(label, str(label))} (no text)", fontsize=14)
            continue
        wc = WordCloud(
            width=800, height=400,
            background_color="white",
            colormap="Greens" if label == 0 else "Reds",
            max_words=200, min_word_length=3,
        ).generate(text)
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        ax.set_title(f"Word Cloud — {LABEL_MAP.get(label, str(label))}", fontsize=14)
    plt.tight_layout()
    _save("wordclouds.png")


def _plot_vocabulary_richness(df: pd.DataFrame) -> None:
    temp = df[["label", "word_count"]].copy()
    if "unique_vocab" in df.columns:
        temp["unique_vocab"] = df["unique_vocab"]
    else:
        # Derive TTR from raw content if unique_vocab was dropped
        text_col = next((c for c in ("text_full_processed", "content") if c in df.columns), None)
        if text_col:
            temp["unique_vocab"] = df[text_col].apply(lambda t: len(set(str(t).lower().split())))
        else:
            temp["unique_vocab"] = temp["word_count"]
    temp["ttr"] = temp["unique_vocab"] / temp["word_count"].clip(lower=1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), squeeze=False)
    for ax, (col, title) in zip(axes[0], [
        ("word_count", "Word Count by Label"),
        ("ttr",        "Type-Token Ratio (TTR) by Label"),
    ]):
        data = [temp.loc[temp["label"] == l, col].dropna().values for l in [0, 1]]
        if not all(len(d) > 0 for d in data):
            continue
        bp = ax.boxplot(
            data, labels=["Real", "Fake"], patch_artist=True, notch=False,
            medianprops=dict(color="white", linewidth=2),
            flierprops=dict(marker=".", markersize=2, alpha=0.3),
        )
        for patch, color in zip(bp["boxes"], [C_REAL, C_FAKE]):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax.set_title(title, fontsize=12)
        ax.set_ylabel(col.replace("_", " ").title())
    plt.tight_layout()
    _save("vocabulary_richness.png")


def _plot_feature_correlations(feature_df: pd.DataFrame) -> None:
    numeric_cols = feature_df.select_dtypes(include=[np.number]).columns.tolist()
    for drop_col in ("label", "source"):
        if drop_col in numeric_cols:
            numeric_cols.remove(drop_col)
    if "label" not in feature_df.columns or not numeric_cols:
        return

    # Correlation of each feature with label
    corr_label = (
        feature_df[numeric_cols]
        .corrwith(feature_df["label"].astype(float))
        .dropna()
        .sort_values(key=abs, ascending=False)
    )

    top_n = min(30, len(corr_label))
    fig, axes = plt.subplots(1, 2, figsize=(18, max(6, top_n * 0.35)), squeeze=False)

    # bar chart
    ax = axes[0][0]
    colors = [C_FAKE if v > 0 else C_REAL for v in corr_label.values[:top_n]]
    ax.barh(
        corr_label.index[:top_n][::-1],
        corr_label.values[:top_n][::-1],
        color=colors[::-1],
    )
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title(
        "Feature Correlation with Label\n(positive = higher in Fake)", fontsize=12
    )
    ax.set_xlabel("Pearson r")

    # heatmap of top features
    ax2 = axes[0][1]
    top_feats = corr_label.index[:top_n].tolist()
    sub       = feature_df[top_feats + ["label"]].copy()
    corr_mat  = sub.corr()
    mask      = np.triu(np.ones_like(corr_mat, dtype=bool))
    sns.heatmap(
        corr_mat, mask=mask, annot=False, cmap="coolwarm",
        center=0, linewidths=0.3, ax=ax2,
        cbar_kws={"shrink": 0.8},
    )
    ax2.set_title(
        "Feature Correlation Heatmap\n(top-30 features by |corr with label|)", fontsize=12
    )
    plt.tight_layout()
    _save("feature_correlations.png")


def _plot_feature_vs_label(feature_df: pd.DataFrame) -> None:
    key_feats = [
        # LEX
        "lex_char_count", "lex_avg_sent_len", "lex_long_word_ratio", "lex_num_numbers",
        # CRED
        "cred_manipulation_score", "cred_sig_source_attribution",
        "cred_sig_clickbait", "cred_sig_has_author",
        # DISC
        "disc_num_quotes", "disc_hedging_density", "disc_attribution_density",
        "disc_quote_char_ratio",
        # EMO
        "emo_extremity", "emo_negative_density", "emo_anxiety_density",
        "emo_title_body_agree", "emo_title_polarity",
        # CB
        "cb_title_label", "cb_body_cb_density", "cb_title_excl_count",
        # TEMP / SRC / EVT
        "temp_has_date", "src_is_kosovo",
        "evt_has_cluster", "evt_conflict_score",
        # READ
        "read_fk_proxy", "read_formal_register", "read_hapax_ratio",
        "read_lexical_density",
    ]
    available = [f for f in key_feats if f in feature_df.columns]
    if not available:
        return

    n_feat = len(available)
    n_cols = 4
    n_rows = (n_feat + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows), squeeze=False)
    axes_flat = axes.flatten()

    for ax, feat in zip(axes_flat, available):
        data = [
            feature_df.loc[feature_df["label"] == l, feat].dropna().values
            for l in [0, 1]
        ]
        if not all(len(d) > 0 for d in data):
            ax.axis("off")
            continue
        bp = ax.boxplot(
            data, labels=["Real", "Fake"], patch_artist=True, notch=False,
            medianprops=dict(color="white", linewidth=2),
            flierprops=dict(marker=".", markersize=2, alpha=0.3),
        )
        for patch, color in zip(bp["boxes"], [C_REAL, C_FAKE]):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax.set_title(feat.replace("_", " ").title(), fontsize=10)

    for ax in axes_flat[n_feat:]:
        ax.axis("off")

    plt.suptitle("Key Features by Label (Real vs Fake)", fontsize=14, y=1.01)
    plt.tight_layout()
    _save("feature_vs_label_boxplots.png")


# ── console summary ───────────────────────────────────────────────────────────

def _print_raw_summary(df: pd.DataFrame) -> None:
    print("\n" + "=" * 65)
    print("RAW DATASET SUMMARY")
    print("=" * 65)
    print(f"Total articles   : {len(df):,}")
    for label in [0, 1]:
        name = LABEL_MAP.get(label, str(label))
        n = (df["label"] == label).sum()
        print(f"  {name} (label={label}) : {n:,} ({100*n/max(len(df),1):.1f}%)")
    if "source" in df.columns:
        print(f"Unique sources   : {df['source'].nunique()}")
    print(f"\nMissing values:")
    missing = df.isnull().sum()
    for col, n in missing[missing > 0].items():
        print(f"  {col:<20s}: {n:,} ({100*n/len(df):.1f}%)")
    print("=" * 65 + "\n")


def _print_summary(df: pd.DataFrame) -> None:
    print("\n" + "=" * 65)
    print("CLEANED DATASET SUMMARY")
    print("=" * 65)
    print(f"Total articles   : {len(df):,}")
    for label in [0, 1]:
        name = LABEL_MAP.get(label, str(label))
        n = (df["label"] == label).sum()
        print(f"  {name} (label={label}) : {n:,} ({100*n/max(len(df),1):.1f}%)")
    if "source"  in df.columns:
        print(f"Unique sources   : {df['source'].nunique()}")
    if "dialect" in df.columns:
        print(f"\nDialect breakdown:")
        for d, c in df["dialect"].value_counts().items():
            print(f"  {d:<14s}: {c:,}")
    if "country" in df.columns:
        print(f"\nCountry breakdown:")
        for c, n in df["country"].value_counts().items():
            print(f"  {c:<14s}: {n:,}")
    if "pub_date" in df.columns:
        valid = pd.to_datetime(df["pub_date"], errors="coerce").dropna()
        if not valid.empty:
            print(f"\nDate range       : {valid.min().date()} – {valid.max().date()}")
            print(f"Unique dates     : {valid.dt.date.nunique()}")
    if "pub_date_reliable" in df.columns:
        n_rel = int(df["pub_date_reliable"].sum())
        print(f"Reliable dates   : {n_rel:,} ({100*n_rel/max(len(df),1):.1f}%)")
    print(f"\nWord count (content):")
    if "label_name" not in df.columns:
        df["label_name"] = df["label"].map(LABEL_MAP)
    print(df.groupby("label_name")["word_count"].describe().round(1).to_string())
    print("=" * 65 + "\n")


# ── save helper ───────────────────────────────────────────────────────────────

def _save(filename: str) -> None:
    path = REPORTS_DIR / filename
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close("all")
    logger.info("Saved %s", path)
