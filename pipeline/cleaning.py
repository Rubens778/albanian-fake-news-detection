"""
Text cleaning for Albanian-language news articles.

Input schema (articles_raw_v2.csv):
    article_id, url, source, label, label_name, country, dialect,
    evidence, rationale, category, is_opinion, scrape_method, author,
    title, title_clean, body_clean, body_hash, pub_date,
    word_count, unique_vocab, char_count, scraped_at

After clean_dataframe() the DataFrame has:
  · 'content'  column  = further-cleaned body_clean
  · 'pub_date' column  = parsed datetime (NaT when unparseable)
  · 'pub_date_reliable' = 1 if pub_date differs from scraped_at date
  · author / category NaN → imputed
  · word_count / char_count / unique_vocab recomputed from cleaned content
  · duplicates (exact + near, within-label) removed
  · label validated (0 / 1 only)
  · non-Albanian articles flagged / removed

Source-domain leakage prevention (v2):
  · All known outlet domains are masked to [MEDIA] in title and content.
  · Trailing attributions like "/ argumentum.al" are stripped from content.
  · Gazeta Tema boilerplate footer (~200 chars) is removed from content.
  · Dosja.al navigation sidebar prefix is removed from content.
  · Truncated HTML entities (&e.. &euml; etc.) are removed.
"""
import html
import logging
import re
import unicodedata
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# ── quality thresholds ────────────────────────────────────────────────────────
MIN_CONTENT_WORDS  = 80
MIN_TITLE_CHARS    = 10
NEAR_DUP_THRESHOLD = 0.85

_EPOCH_ZERO_DATE = pd.Timestamp("1970-01-01")
_MIN_VALID_DATE  = pd.Timestamp("2000-01-01")

# ── compiled regex ────────────────────────────────────────────────────────────
_RE_HTML_TAG      = re.compile(r"<[^>]+>")
_RE_URL           = re.compile(r"https?://\S+|www\.\S+")
_RE_EMAIL         = re.compile(r"\S+@\S+\.\S+")
_RE_PHONE         = re.compile(r"(?<!\d)[\+\(]?\d[\d\s\-\(\)\.]{7,}\d(?!\d)")
_RE_MULTI_SPACE   = re.compile(r"[ \t]{2,}")
_RE_MULTI_NEWLINE = re.compile(r"\n{3,}")
_RE_BULLETS       = re.compile(r"^[•‣◦⁃∙\*\-]\s+", re.MULTILINE)
_RE_SOCIAL        = re.compile(
    r"(ndaje?\s+këtë|share\s+this|facebook|twitter|instagram|whatsapp"
    r"|lexo\s+edhe|shiko\s+edhe|related\s+articles?|artikuj\s+të\s+ngjashëm"
    r"|lexo\s+gjithashtu|shikoni\s+edhe|ndaje\s+lajmin"
    r"|na\s+ndiqni\s+në|klikoni\s+këtu|shpërnda|komente[nt]"
    r"|të\s+gjitha\s+të\s+drejtat\s+e\s+rezervuara"
    r"|të\s+drejtat\s+e\s+autorit|copyright\s+\d{4}"
    r"|subscribe|newsletter|regjistrohu|abonohu"
    r"|për\s+më\s+shumë\s+informacion\s+vizitoni"
    r"|lexoni\s+më\s+shumë|shikoni\s+videon"
    # additional Albanian boilerplate patterns
    r"|fotografi[a:]?\s*[/:]"          # "Fotografia: SourceName" photo credits
    r"|foto\s*[/:]"                     # "Foto: ..."
    r"|burimi\s*[/:]"                   # "Burimi: ..." source attribution lines
    r"|ndiqni\s+lajmet"                 # "Ndiqni lajmet ..."
    r"|për\s+t[ëe]\s+komentuar"        # "Për të komentuar klikoni..."
    r"|ky\s+artikull\s+[eë]sht[eë]"   # "Ky artikull është marrë nga..."
    r"|artikulli\s+(u\s+)?publikua"    # "Artikulli u publikua..."
    r"|nuk\s+lejohet\s+riprodhimi"     # reproduction warning
    r"|riprodhimi\s+i\s+plot[eë]"
    r"|t[eë]\s+gjitha\s+t[eë]\s+drejtat"
    r"|shkruan\s+gazetari"             # byline-style attribution
    r"|nga\s+redaksia)",
    re.IGNORECASE,
)
_RE_REPEATED_PUNCT = re.compile(r"([!?])\1{2,}")

# ── Source-domain leakage prevention ─────────────────────────────────────────
# Mask known Albanian/Kosovo outlet domains AND distinctive outlet names so the
# model cannot learn source identity as a proxy for the label.
_SOURCE_DOMAINS = [
    r"abcnews\.al",        r"fjalajone\.com",     r"euronews\.al",
    r"telegraf\.al",       r"albeu\.com",          r"argumentum\.al",
    r"mapo\.al",           r"reporter\.al",        r"kallxo\.com",
    r"shqip\.com",         r"gazetaexpress\.com",  r"insajderi\.com",
    r"zeri\.info",         r"java-news\.al",       r"dosja\.al",
    r"tema\.al",           r"tiranapost\.al",      r"exit\.al",
    r"lajmi\.net",         r"panorama\.com\.al",   r"shekulli\.com\.al",
    r"lapsi\.al",          r"periskopi\.al",       r"patriotikmedia\.al",
    r"balkanweb\.com",     r"gazetaimpakt\.com",   r"klan\.al",
    r"top-channel\.tv",    r"nacionale\.mk",       r"birn\.eu",
    r"prishtinsight\.net", r"klankosova\.tv",
]
_SOURCE_DOMAIN_RE = re.compile(
    r"(?<!\w)(?:" + "|".join(_SOURCE_DOMAINS) + r")(?!\w)",
    flags=re.IGNORECASE,
)

# Distinctive outlet name patterns (not common Albanian words) that appear in
# prose references like "sipas Argumentum" or "burim i Kallxo-s".
_OUTLET_NAMES = [
    r"Argumentum",      r"Kallxo",       r"Insajderi",
    r"Periskopi",       r"BalkanWeb",    r"Albeu",
    r"Lapsi",           r"Mapo",         r"Patriotik\s+Media",
    r"Gazeta\s+Impakt", r"Gazeta\s+Tema",r"Tirana\s+Post",
    r"Exit\s+News",     r"BIRN\s+Albania",r"Klan\s+Kosova",
    r"Nacionale\s+Kosovo", r"Fjala\s+Jon[eë]",
]
_OUTLET_NAME_RE = re.compile(
    r"(?<!\w)(?:" + "|".join(_OUTLET_NAMES) + r")(?!\w)",
    flags=re.IGNORECASE,
)
# Trailing slash-attribution pattern: " / Argumentum.al" or "/insajderi.com"
_SLASH_ATTR_RE = re.compile(
    r"\s*/\s*(?:" + "|".join(_SOURCE_DOMAINS) + r")\s*$",
    flags=re.IGNORECASE,
)
# Gazeta Tema boilerplate footer appended to every article (~450 articles)
_TEMA_FOOTER_RE = re.compile(
    r"Nëse doni të jeni i pari për t[''']u informuar mbi lajme ekskluzive.*?(?:vendin\.|$)",
    flags=re.IGNORECASE | re.DOTALL,
)
# Truncated HTML entities not caught by html.unescape(): &e.. &euml; etc.
_HTML_ENTITY_RE = re.compile(r"&[a-zA-Z]{1,6}(?:;|\.\.)")

# Albanian language heuristic
_RE_ALB_CHARS = re.compile(r"[ëçËÇ]")
_ALB_COMMON   = {"është", "dhe", "në", "të", "një", "për", "nga", "ka", "me", "po"}

# pub_date format candidates (ordered most → least common)
_DATE_FORMATS = [
    "%Y-%m-%d",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%dT%H:%M:%SZ",
    "%Y-%m-%d %H:%M:%S",
    "%d/%m/%Y",
    "%d.%m.%Y",
    "%d-%m-%Y",
]


# ══════════════════════════════════════════════════════════════════════════════
#  Public API
# ══════════════════════════════════════════════════════════════════════════════

def clean_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Full cleaning pipeline.  Returns (cleaned_df, report_dict).

    report_dict contains step-by-step counts for logging/saving.
    """
    n_in   = len(df)
    report = {"n_input": n_in, "steps": {}, "label_counts_in": _label_counts(df)}
    logger.info("Cleaning %d articles …", n_in)

    df = df.copy()

    df, report["steps"]["column_norm"]      = _normalise_columns(df), {"info": "ok"}
    df, report["steps"]["label_validation"] = _validate_labels(df)
    df                                      = _fix_encoding(df)
    df                                      = _clean_text_columns(df)
    df                                      = _impute_metadata(df)
    df                                      = _parse_dates(df)
    df                                      = _flag_pub_date_reliability(df)
    df                                      = _recompute_lengths(df)
    df, report["steps"]["language_filter"]  = _filter_language(df)
    df, report["steps"]["quality_filter"]   = _filter_quality(df)
    df, report["steps"]["exact_duplicates"] = _drop_exact_duplicates(df)
    df, report["steps"]["near_duplicates"]  = _drop_near_duplicates(df)

    n_out = len(df)
    report.update(
        n_output          = n_out,
        n_removed         = n_in - n_out,
        pct_kept          = round(100 * n_out / n_in, 1) if n_in else 0,
        label_counts_out  = _label_counts(df),
        cleaning_bias     = _cleaning_bias(report["label_counts_in"], _label_counts(df)),
    )
    logger.info(
        "Cleaning complete: %d → %d articles (%.1f%% kept)",
        n_in, n_out, report["pct_kept"],
    )
    return df.reset_index(drop=True), report


def clean_text(text: str) -> str:
    """Clean a single text string — safe to call on title or content."""
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)
    text = _RE_HTML_TAG.sub(" ", text)
    text = _RE_URL.sub(" ", text)
    text = _RE_EMAIL.sub(" ", text)
    text = _RE_PHONE.sub(" ", text)
    text = _RE_SOCIAL.sub(" ", text)
    text = _RE_BULLETS.sub("", text)
    text = _RE_REPEATED_PUNCT.sub(r"\1", text)
    text = _SOURCE_DOMAIN_RE.sub("[MEDIA]", text)    # mask outlet domain refs
    text = _OUTLET_NAME_RE.sub("[MEDIA]", text)      # mask outlet names in prose
    text = _HTML_ENTITY_RE.sub("", text)              # remove truncated entities
    text = _fix_albanian_encoding(text)
    text = unicodedata.normalize("NFC", text)
    text = _RE_MULTI_SPACE.sub(" ", text)
    text = _RE_MULTI_NEWLINE.sub("\n\n", text)
    return text.strip()


# ══════════════════════════════════════════════════════════════════════════════
#  Step implementations
# ══════════════════════════════════════════════════════════════════════════════

def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map raw scraper column names to pipeline-internal names."""
    if "body_clean" in df.columns and "content" not in df.columns:
        df = df.rename(columns={"body_clean": "content"})

    if "title_clean" in df.columns:
        if "title" not in df.columns:
            df = df.rename(columns={"title_clean": "title"})
        else:
            mask = df["title_clean"].notna() & (df["title_clean"].str.strip() != "")
            df.loc[mask, "title"] = df.loc[mask, "title_clean"]

    for col in ("title", "content", "label", "url"):
        if col not in df.columns:
            raise ValueError(f"Required column '{col}' missing from DataFrame")
    return df


def _validate_labels(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    before = len(df)
    df = df[df["label"].isin({0, 1})]
    removed = before - len(df)
    if removed:
        logger.warning("Dropped %d rows with invalid labels", removed)
    return df, {"removed": removed}


def _fix_encoding(df: pd.DataFrame) -> pd.DataFrame:
    for col in ("title", "content"):
        if col in df.columns:
            df[col] = df[col].fillna("").apply(_fix_albanian_encoding)
    return df


def _fix_albanian_encoding(text: str) -> str:
    """Repair common mojibake patterns for Albanian diacritics ë and ç."""
    if not isinstance(text, str):
        return ""
    replacements = {
        # ë — Windows-1252, Latin-1, HTML entities
        "ë": "ë", "Ë": "Ë",
        "ë": "ë", "Ë": "Ë",
        "ë": "ë", "Ë": "Ë",
        "ë": "ë", "Ë": "Ë",
        "&#235;": "ë", "&#203;": "Ë",
        "ë": "ë",
        # ç
        "ç": "ç", "Ç": "Ç",
        "ç": "ç", "Ç": "Ç",
        "ç": "ç", "Ç": "Ç",
        "ç": "ç", "Ç": "Ç",
        "&#231;": "ç", "&#199;": "Ç",
        "ç": "ç",
    }
    for wrong, right in replacements.items():
        text = text.replace(wrong, right)
    return text


def _remove_dosja_prefix(content: str) -> str:
    """Strip Dosja.al navigation sidebar captured before the article body.

    Dosja articles start with a Unicode left-double-quotation-mark (U+201C)
    and have 3+ ".." within the first 600 characters — the related-article
    sidebar. Everything up to and including the last ".." is dropped.
    """
    if not content.startswith("“"):
        return content
    head = content[:600]
    dots = [m.start() for m in re.finditer(r"\.\.", head)]
    if len(dots) < 3:
        return content
    cut = dots[-1] + 2
    while cut < len(content) and content[cut] == " ":
        cut += 1
    return content[cut:] if cut < len(content) else content


def _clean_content(text: str) -> str:
    """Content cleaning: remove large boilerplate blocks first, then standard cleaning."""
    if not isinstance(text, str):
        return ""
    text = _TEMA_FOOTER_RE.sub("", text)    # Gazeta Tema 200-char footer
    text = _SLASH_ATTR_RE.sub("", text)     # trailing " / argumentum.al"
    text = _remove_dosja_prefix(text)        # Dosja navigation sidebar prefix
    return clean_text(text)


def _clean_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    if "content" in df.columns:
        df["content"] = df["content"].apply(_clean_content)
    if "title" in df.columns:
        df["title"] = df["title"].apply(clean_text)
    return df


def _impute_metadata(df: pd.DataFrame) -> pd.DataFrame:
    if "author" in df.columns:
        df["author"] = df["author"].fillna("unknown").replace("", "unknown")
    if "category" in df.columns:
        df["category"] = (
            df["category"].fillna("unknown")
            .replace("", "unknown")
            .astype(str).str.lower().str.strip()
        )
    if "dialect" in df.columns:
        df["dialect"] = df["dialect"].fillna("unknown").str.lower().str.strip()
    if "country" in df.columns:
        df["country"] = df["country"].fillna("unknown").str.lower().str.strip()
    return df


def _parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    if "pub_date" not in df.columns:
        return df

    def _try_parse(val):
        if pd.isna(val) or str(val).strip() == "":
            return pd.NaT
        for fmt in _DATE_FORMATS:
            try:
                return pd.to_datetime(str(val), format=fmt)
            except (ValueError, TypeError):
                continue
        try:
            return pd.to_datetime(str(val), errors="coerce")
        except Exception:
            return pd.NaT

    df["pub_date"] = df["pub_date"].apply(_try_parse)

    invalid_mask = df["pub_date"].notna() & (df["pub_date"] < _MIN_VALID_DATE)
    n_invalid = invalid_mask.sum()
    if n_invalid:
        logger.info("Setting %d pre-2000 / epoch-0 dates to NaT (invalid scraper dates)", n_invalid)
        df.loc[invalid_mask, "pub_date"] = pd.NaT

    n_missing = df["pub_date"].isna().sum()
    logger.info("pub_date: %d missing (NaT) after parsing", n_missing)
    return df


def _flag_pub_date_reliability(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add 'pub_date_reliable' column.

    1 = pub_date is known AND differs from the scrape date (true publication date).
    0 = pub_date is missing OR equals scraped_at date (scraper fallback, unreliable).
    """
    if "pub_date" not in df.columns:
        df["pub_date_reliable"] = 0
        return df

    reliable = pd.Series(0, index=df.index)
    has_date = df["pub_date"].notna()

    if "scraped_at" in df.columns:
        scraped_dt = pd.to_datetime(df["scraped_at"], errors="coerce")
        different  = df["pub_date"].dt.date != scraped_dt.dt.date
        reliable   = (has_date & different).astype(int)
        n_reliable = reliable.sum()
        logger.info(
            "pub_date_reliable: %d / %d articles have a true publication date",
            n_reliable, len(df),
        )
    else:
        reliable = has_date.astype(int)

    df["pub_date_reliable"] = reliable
    return df


def _recompute_lengths(df: pd.DataFrame) -> pd.DataFrame:
    df["word_count"]   = df["content"].apply(lambda t: len(str(t).split()))
    df["char_count"]   = df["content"].apply(len)
    df["unique_vocab"] = df["content"].apply(
        lambda t: len(set(w.lower() for w in str(t).split()))
    )
    return df


def _is_albanian(text: str, threshold_alb_chars: float = 0.003) -> bool:
    """
    Heuristic Albanian language check.

    Returns True when:
      · ë/ç density ≥ 0.3% (stricter than old 0.2% to reduce Balkan-Latin FPs), OR
      · ≥ 3 Albanian common function words appear in the first 200 words
        (raised from 2 to reduce false positives from Serbian/Macedonian).
    """
    if not isinstance(text, str) or len(text) < 50:
        return True
    alb_char_density = len(_RE_ALB_CHARS.findall(text)) / max(len(text), 1)
    if alb_char_density >= threshold_alb_chars:
        return True
    words = text.lower().split()[:200]
    return sum(1 for w in words if w in _ALB_COMMON) >= 3


def _filter_language(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    before = len(df)
    mask   = df["content"].apply(_is_albanian)
    df     = df[mask]
    removed = before - len(df)
    if removed:
        logger.info("Language filter removed %d non-Albanian articles", removed)
    return df, {"removed": removed}


def _filter_quality(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    before       = len(df)
    mask_title   = df["title"].str.len() >= MIN_TITLE_CHARS
    mask_content = df["word_count"] >= MIN_CONTENT_WORDS
    df           = df[mask_title & mask_content]
    removed      = before - len(df)
    logger.info("Quality filter removed %d articles", removed)
    return df, {"removed": removed}


def _drop_exact_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    before = len(df)
    if "body_hash" in df.columns:
        df = df.drop_duplicates(subset=["body_hash"], keep="first")
    else:
        df = df.drop_duplicates(subset=["content"], keep="first")
    df = df.drop_duplicates(subset=["url"],   keep="first")
    df = df.drop_duplicates(subset=["title"], keep="first")
    removed = before - len(df)
    logger.info("Exact-duplicate removal: %d → %d (removed %d)", before, len(df), removed)
    return df, {"removed": removed}


def _minhash_sig(text: str, num_perm: int = 128):
    from datasketch import MinHash
    m = MinHash(num_perm=num_perm)
    # Character 3-gram shingles: catches morphological variants of Albanian words
    # (e.g. "luftë"/"luftën"/"luftëtar" share the "luft" shingle) and is more
    # robust to paraphrase than word-level tokens.
    t = text.lower()
    for i in range(max(1, len(t) - 2)):
        m.update(t[i:i+3].encode("utf-8"))
    return m


def _drop_near_duplicates(
    df: pd.DataFrame,
    threshold: float = NEAR_DUP_THRESHOLD,
) -> tuple[pd.DataFrame, dict]:
    """
    Near-duplicate removal executed WITHIN each label class separately.

    Cross-label deduplication is intentionally skipped: a fake article that
    closely mirrors a real article is a *discriminative training pair* and
    must not be removed.
    """
    try:
        from datasketch import MinHashLSH
    except ImportError:
        logger.warning("datasketch not installed — skipping near-duplicate removal")
        return df, {"removed": 0, "skipped": True}

    total_removed = 0
    keep_indices  = []

    for label_val, group in df.groupby("label"):
        texts     = group["content"].fillna("").tolist()
        indices   = group.index.tolist()
        lsh       = MinHashLSH(threshold=threshold, num_perm=128)
        keep_mask = [True] * len(texts)

        for i, text in enumerate(texts):
            m   = _minhash_sig(text)
            key = str(indices[i])
            try:
                results = lsh.query(m)
                if results:
                    keep_mask[i] = False
                else:
                    lsh.insert(key, m)
            except Exception:
                lsh.insert(key, m)

        kept     = [idx for idx, keep in zip(indices, keep_mask) if keep]
        removed  = len(indices) - len(kept)
        total_removed += removed
        keep_indices.extend(kept)
        logger.info(
            "Near-dup (label=%d): %d → %d (removed %d)",
            label_val, len(indices), len(kept), removed,
        )

    df = df.loc[keep_indices]
    logger.info(
        "Near-duplicate removal (threshold=%.2f): total removed %d",
        threshold, total_removed,
    )
    return df, {"removed": total_removed, "threshold": threshold}


# ══════════════════════════════════════════════════════════════════════════════
#  Helpers
# ══════════════════════════════════════════════════════════════════════════════

def _label_counts(df: pd.DataFrame) -> dict:
    if "label" not in df.columns:
        return {}
    vc = df["label"].value_counts().sort_index()
    return {int(k): int(v) for k, v in vc.items()}


def _cleaning_bias(counts_in: dict, counts_out: dict) -> dict:
    bias = {}
    for label in counts_in:
        n_in   = counts_in.get(label, 0)
        n_out  = counts_out.get(label, 0)
        pct_removed = round(100 * (n_in - n_out) / max(n_in, 1), 1)
        bias[int(label)] = {
            "in": n_in, "out": n_out, "pct_removed": pct_removed,
        }
    return bias


def format_cleaning_report(report: dict, df_out: pd.DataFrame) -> str:
    lines = [
        "=" * 65,
        "CLEANING REPORT",
        "=" * 65,
        f"Input articles      : {report['n_input']:,}",
        f"Output articles     : {report['n_output']:,}",
        f"Total removed       : {report['n_removed']:,}",
        f"Percent kept        : {report['pct_kept']:.1f}%",
        "",
        "Step-by-step removals:",
    ]
    for step, info in report["steps"].items():
        n = info.get("removed", info.get("info", "?"))
        lines.append(f"  {step:<26s}: {n}")

    lines += ["", "Cleaning bias (removal % per label):"]
    for label, info in report.get("cleaning_bias", {}).items():
        name = "Real" if label == 0 else "Fake"
        lines.append(
            f"  {name} (label={label}): {info['in']:,} → {info['out']:,}"
            f"  ({info['pct_removed']:.1f}% removed)"
        )

    lines += ["", "Output label distribution:"]
    for label, name in [(0, "Real"), (1, "Fake")]:
        lines.append(f"  {name} : {(df_out['label'] == label).sum():,}")

    if "dialect" in df_out.columns:
        lines += ["", "Dialect breakdown:"]
        for d, c in df_out["dialect"].value_counts().items():
            lines.append(f"  {d:<14s}: {c:,}")

    if "pub_date_reliable" in df_out.columns:
        n_rel = df_out["pub_date_reliable"].sum()
        lines.append(
            f"\npub_date_reliable   : {n_rel:,} / {len(df_out):,} "
            f"({100*n_rel/max(len(df_out),1):.1f}%) have a true publication date"
        )

    lines.append("=" * 65)
    return "\n".join(str(l) for l in lines)
