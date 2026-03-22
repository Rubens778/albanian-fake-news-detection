import json
import logging
import os
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

#albanian boilerplate patterns to remove
# Common footer / nav text that gets scraped but is not article content

BOILERPLATE_PATTERNS = [
    r"të drejtat e rezervuara.*",
    r"copyright.*",
    r"ndiqni.*në.*facebook.*",
    r"ndiqni.*në.*twitter.*",
    r"shpërnda.*artikullin.*",
    r"komente.*",
    r"lini.*komentin.*tuaj.*",
    r"lexo.*më.*shumë.*",
    r"artikuj.*të.*ngjashëm.*",
    r"burim\s*:.*",
    r"foto\s*:.*",
]
_BOILERPLATE_RE = re.compile("|".join(BOILERPLATE_PATTERNS), re.IGNORECASE)


#text cleaning and preprocessing functions
def clean_text(text: str) -> str:
    """
    Cleans Albanian article text:
    - Removes HTML, URLs, emails
    - Strips boilerplate footer phrases
    - Preserves Albanian characters (ë, ç)
    - Normalises whitespace, lowercases
    """
    if not isinstance(text, str):
        return ""

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)
    # Remove URLs
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    # Remove emails
    text = re.sub(r"\S+@\S+", " ", text)
    # Strip boilerplate
    text = _BOILERPLATE_RE.sub(" ", text)
    # Keep Albanian letters, digits, basic punctuation
    text = re.sub(r"[^a-zA-ZëçËÇ0-9\s.,!?;:\-\'\"]", " ", text)
    # Normalise whitespace
    text = re.sub(r"\s+", " ", text).strip()
    # Lowercase
    return text.lower()


def build_text(row: pd.Series, title_weight: int = 2) -> str:
    """
    Combine title (repeated for emphasis) + body.
    Title repeated twice so transformer attends to it more.
    """
    title = clean_text(str(row.get("title", "")))
    body  = clean_text(str(row.get("body", "")))
    return (title + " ") * title_weight + body


#near-duplicate detection using simple 6-gram fingerprinting
def fingerprint(text: str) -> str:
    """
    Simple 6-gram fingerprint for near-duplicate detection.
    Two articles with the same fingerprint are near-duplicates.
    """
    words = text.split()
    if len(words) < 6:
        return text
    # Use first + middle + last 2 words as fingerprint
    mid = len(words) // 2
    key = words[:2] + words[mid:mid+2] + words[-2:]
    return " ".join(key)


#main preprocessing functions
def preprocess(raw_path: str = "data/raw/articles.csv") -> pd.DataFrame:
    logger.info(f"Loading raw data from {raw_path} ...")
    df = pd.read_csv(raw_path, encoding="utf-8")
    logger.info(f"Loaded {len(df)} rows.")

    # Step 1: Drop exact URL duplicates 
    before = len(df)
    df = df.drop_duplicates(subset=["url"])
    logger.info(f"After URL dedup: {len(df)} rows (removed {before - len(df)})")

    #  Step 2: Drop nulls 
    df = df.dropna(subset=["title", "body", "label"])
    df["body"]  = df["body"].astype(str)
    df["title"] = df["title"].astype(str)

    #  Step 3: Filter very short bodies 
    before = len(df)
    df = df[df["body"].str.len() > 150].reset_index(drop=True)
    logger.info(f"After length filter: {len(df)} rows (removed {before - len(df)})")

    #  Step 4: Build cleaned text 
    logger.info("Cleaning and combining title + body ...")
    df["text"]       = df.apply(build_text, axis=1)
    df["word_count"] = df["text"].apply(lambda t: len(t.split()))

    #  Step 5: Filter texts that are too short after cleaning 
    before = len(df)
    df = df[df["word_count"] >= 60].reset_index(drop=True)
    logger.info(f"After word count filter (>=60): {len(df)} rows (removed {before - len(df)})")

    #  Step 6: Near-duplicate removal 
    before = len(df)
    df["_fp"] = df["text"].apply(fingerprint)
    df = df.drop_duplicates(subset=["_fp"]).drop(columns=["_fp"])
    df = df.reset_index(drop=True)
    logger.info(f"After near-dedup: {len(df)} rows (removed {before - len(df)})")

    #  Step 7: Class balance report 
    counts = df["label"].value_counts()
    real_n = counts.get(0, 0)
    fake_n = counts.get(1, 0)
    ratio  = real_n / fake_n if fake_n > 0 else float("inf")
    logger.info(f"\n{'='*40}")
    logger.info(f"LABEL DISTRIBUTION")
    logger.info(f"  REAL (0): {real_n}")
    logger.info(f"  FAKE (1): {fake_n}")
    logger.info(f"  Ratio   : {ratio:.2f}:1")
    if ratio > 1.5:
        logger.info(f"  NOTE: Class imbalance detected — class_weight='balanced' will be used in models.")
    logger.info(f"{'='*40}")

    #  Step 8: Source distribution 
    logger.info("\nArticles per source:")
    for src, cnt in df["source"].value_counts().items():
        label = df[df["source"] == src]["label"].iloc[0]
        tag   = "REAL" if label == 0 else "FAKE"
        logger.info(f"  [{tag}] {src:<25} {cnt}")

    #  Step 9: Keep final columns 
    df = df[["text", "title", "label", "source", "url", "word_count"]]

    return df


def split_dataset(df: pd.DataFrame, test_size: float = 0.15, val_size: float = 0.15, seed: int = 42):
    """
    Stratified 70/15/15 split — preserves class ratio in all three sets.
    """
    train_df, temp_df = train_test_split(
        df,
        test_size=(test_size + val_size),
        stratify=df["label"],
        random_state=seed,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.5,
        stratify=temp_df["label"],
        random_state=seed,
    )
    logger.info(
        f"Split — Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}"
    )
    for name, split in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
        c = split["label"].value_counts()
        logger.info(f"  {name}: REAL={c.get(0,0)} FAKE={c.get(1,0)}")
    return train_df, val_df, test_df


def save_class_weights(train_df: pd.DataFrame, out_path: str = "data/processed/class_weights.json"):
    """
    Compute and save class weights for use in transformer training.
    Handles imbalance: REAL=1344, FAKE=940 → FAKE gets higher weight.
    """
    labels  = train_df["label"].values
    classes = np.unique(labels)
    weights = compute_class_weight("balanced", classes=classes, y=labels)
    cw_dict = {int(c): float(w) for c, w in zip(classes, weights)}
    with open(out_path, "w") as f:
        json.dump(cw_dict, f, indent=2)
    logger.info(f"Class weights saved → {out_path}")
    logger.info(f"  REAL (0): {cw_dict.get(0, 1.0):.4f}")
    logger.info(f"  FAKE (1): {cw_dict.get(1, 1.0):.4f}")
    return cw_dict


#  Entry Point 

if __name__ == "__main__":
    os.makedirs("data/processed", exist_ok=True)

    df = preprocess("data/raw/articles.csv")
    df.to_csv("data/processed/dataset.csv", index=False, encoding="utf-8")
    logger.info(f"Saved → data/processed/dataset.csv  ({len(df)} rows)")

    train_df, val_df, test_df = split_dataset(df)

    train_df.to_csv("data/processed/train.csv", index=False, encoding="utf-8")
    val_df.to_csv(  "data/processed/val.csv",   index=False, encoding="utf-8")
    test_df.to_csv( "data/processed/test.csv",  index=False, encoding="utf-8")
    logger.info("Saved splits → data/processed/{train,val,test}.csv")

    save_class_weights(train_df, "data/processed/class_weights.json")

    logger.info("\n✅ Preprocessing complete.")
    print(f"\nFinal dataset : {len(df)} articles")
    print(f"REAL (0)      : {(df['label']==0).sum()}")
    print(f"FAKE (1)      : {(df['label']==1).sum()}")
    print(f"\nSample:")
    print(df[["title", "label", "source", "word_count"]].head(8).to_string(index=False))
