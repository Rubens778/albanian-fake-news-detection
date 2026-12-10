"""
Text preprocessing for Albanian news articles.

Produces one preprocessed text variant:
  text_full_processed  — lowercased title + content, stopwords removed,
                         punctuation stripped; used by TF-IDF / classical ML.

Transformers use the raw cleaned 'title' and 'content' columns directly
(case-preserved, punctuation intact) via tokenizer(title, content, ...).

Optional Albanian stemming (conservative suffix stripper) can be applied
before TF-IDF to collapse morphological variants:
  lideri / liderit / liderëve → lider

Dialect handling:
  Tosk (standard Albanian) — base stopword set
  Gheg (Kosovo / N.Macedonia) — base + Gheg-specific function words removed
"""
import re
import unicodedata
from typing import Optional

import pandas as pd

# ── Tosk (standard Albanian) stopwords ────────────────────────────────────────
_TOSK_STOPWORDS = {
    "dhe", "në", "të", "që", "një", "i", "e", "me", "për", "nga", "si",
    "po", "jo", "por", "edhe", "se", "ka", "është", "ishte", "do", "të",
    "mund", "duhet", "kjo", "ky", "këtë", "kët", "kësaj",
    "ai", "ajo", "ata", "ato", "ne", "ju", "unë", "ti",
    "atë", "atij", "asaj", "atyre", "neve", "juve", "mua", "ty",
    "jam", "je", "jemi", "jeni", "janë", "ishin", "ishim", "ishe",
    "bëhet", "bëri", "bëjmë", "bëjnë", "bëni", "bëj", "bësh",
    "pra", "megjithatë", "ndërkohë", "pasi", "nëse", "gjatë",
    "pas", "para", "mbi", "nën", "ndër", "midis", "pranë", "afër",
    "ose", "apo", "ndonëse", "meqenëse", "sepse", "prandaj", "ndaj",
    "sa", "shumë", "pak", "kur", "ku", "çfarë", "cili", "cila",
    "cilët", "cilat", "deri", "gjer", "kundër",
    "pa", "ndërmjet", "mes", "jashtë", "brenda",
    "lart", "poshtë", "prapa", "sipër",
    "herë", "kohë", "vit", "muaj", "ditë", "javë", "orë", "minutë",
    "çdo", "asnjë", "ndonjë", "disa", "gjithë",
    "fare", "veçse", "vetëm", "as", "madje", "bile",
    "http", "https", "www", "com", "al", "net", "org",
    "lidhje", "gjithashtu",
}

# Gheg-only function words (Kosovo / North-Macedonia dialect)
# These are ADDITIONAL to the Tosk set when processing Gheg articles.
_GHEG_ONLY = {
    "asht", "osht", "kan", "kin",
    "naj", "ma", "kah", "tash",
    "veç", "pat", "esh", "qe", "qi",
}

# Combined set used when dialect is gheg or mixed
ALBANIAN_STOPWORDS        = _TOSK_STOPWORDS
ALBANIAN_STOPWORDS_GHEG   = _TOSK_STOPWORDS | _GHEG_ONLY

# ── regex ─────────────────────────────────────────────────────────────────────
_RE_PUNCT    = re.compile(r"[^\w\sëçËÇ]", re.UNICODE)
_RE_MULTI_WS = re.compile(r"\s+")
_RE_NUMBER   = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_RE_SENT_SEP = re.compile(r"(?<=[.!?])\s+")


# ══════════════════════════════════════════════════════════════════════════════
#  Public API
# ══════════════════════════════════════════════════════════════════════════════

def preprocess_dataframe(
    df: pd.DataFrame,
    text_col: str = "content",
    remove_stopwords: bool = True,
    strip_diacritics: bool = False,
    remove_numbers: bool = False,
    stem: bool = False,
    dialect_col: Optional[str] = "dialect",
) -> pd.DataFrame:
    """
    Add preprocessed text columns to *df*.

    Produces one new column:
      text_full_processed  — lowercased title + content, stopwords removed,
                             punctuation stripped; used by TF-IDF / classical ML.

    Transformers use the raw cleaned 'title' and 'content' columns directly
    (case-preserved, punctuation intact) via tokenizer(title, content, ...).
    """
    df = df.copy()

    if dialect_col and dialect_col in df.columns:
        is_gheg = df[dialect_col].str.lower().isin(["gheg", "mixed"])
    else:
        is_gheg = pd.Series(False, index=df.index)

    texts  = df[text_col].fillna("").tolist()
    titles = df["title"].fillna("").tolist() if "title" in df.columns else [""] * len(df)

    content_proc = [
        preprocess_text(
            t,
            remove_stopwords=remove_stopwords,
            strip_diacritics=strip_diacritics,
            remove_numbers=remove_numbers,
            use_gheg_stopwords=bool(g),
            stem=stem,
        )
        for t, g in zip(texts, is_gheg)
    ]
    title_proc = [
        preprocess_text(
            t,
            remove_stopwords=remove_stopwords,
            strip_diacritics=strip_diacritics,
            use_gheg_stopwords=bool(g),
            stem=stem,
        )
        for t, g in zip(titles, is_gheg)
    ]

    df["text_full_processed"] = [
        f"{ti} {co}".strip()
        for ti, co in zip(title_proc, content_proc)
    ]

    return df


def preprocess_text(
    text: str,
    remove_stopwords: bool = True,
    strip_diacritics: bool = False,
    remove_numbers: bool = False,
    use_gheg_stopwords: bool = False,
    stem: bool = False,
) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    if remove_numbers:
        text = _RE_NUMBER.sub(" ", text)
    text = _RE_PUNCT.sub(" ", text)
    if strip_diacritics:
        text = _strip_diacritics(text)
    tokens = _RE_MULTI_WS.split(text.strip())
    stopwords = ALBANIAN_STOPWORDS_GHEG if use_gheg_stopwords else ALBANIAN_STOPWORDS
    if remove_stopwords:
        tokens = [t for t in tokens if t and t not in stopwords and len(t) > 1]
    else:
        tokens = [t for t in tokens if t and len(t) > 1]
    if stem:
        from pipeline.stemmer import stem as _stem
        tokens = [_stem(t) for t in tokens]
    return " ".join(tokens)


def tokenize(text: str) -> list[str]:
    return preprocess_text(text, remove_stopwords=False).split()


def tokenize_no_stopwords(text: str) -> list[str]:
    return preprocess_text(text, remove_stopwords=True).split()


def sentence_tokenize(text: str) -> list[str]:
    if not isinstance(text, str) or not text.strip():
        return []
    return [s.strip() for s in _RE_SENT_SEP.split(text.strip()) if s.strip()]


# ── helpers ───────────────────────────────────────────────────────────────────

def _strip_diacritics(text: str) -> str:
    """Strip diacritics but PRESERVE Albanian ë and ç."""
    result = []
    for ch in text:
        if ch in ("ë", "ç", "Ë", "Ç"):
            result.append(ch)
            continue
        nfd = unicodedata.normalize("NFD", ch)
        result.append("".join(c for c in nfd if unicodedata.category(c) != "Mn"))
    return "".join(result)
