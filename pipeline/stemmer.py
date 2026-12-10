"""
Conservative Albanian suffix stemmer.

Albanian has rich morphology: nouns decline for case and definiteness,
verbs conjugate for person, number, tense, and mood. Both Tosk and Gheg
dialects share the same core morphological patterns.

This is a rule-based suffix stripper (not a true lemmatizer).
It is intentionally conservative — only strips a suffix when the resulting
stem is at least MIN_STEM_LEN characters long.

Rules applied in order (longest suffix matched first per step):
  Step 1 — verb / compound suffixes (4+ chars)
  Step 2 — case / definiteness / plural suffixes (2-3 chars)
  Step 3 — terminal vowels that mark definiteness (1 char, very conservative)

Albanian-specific diacritics ë (U+00EB) and ç (U+00E7) are preserved.

Example outputs:
  lideri   → lider   (definite nominative → base)
  liderit  → lider   (genitive/dative)
  kryeministri → kryeministr → kryeminister  (stops at MIN_STEM_LEN)
  shkoi    → shko    (past tense)
  shkojmë  → shko    (first person plural)
"""

MIN_STEM_LEN = 4

# ── Step 1: long suffixes (≥4 chars) — verb conjugations / compound endings
_STEP1 = [
    "ojmë", "ojnë", "ërave", "ërit", "ësit",
    "ohen", "ohet", "ohej", "imit", "limit",
    "onte", "onin", "onit", "onte",
]

# ── Step 2: medium suffixes (2-3 chars) — case, definiteness, plural
_STEP2 = [
    "uar", "ova", "ojë", "ënj", "ëra", "ove",
    "ës",  "it",  "ut",  "at",  "et",  "im",
    "oj",  "on",  "oi",  "ën",  "in",  "ve",
    "të",  "së",  "me",  "ja",
]

# ── Step 3: terminal single-char definiteness markers (very conservative)
_STEP3 = ["ë", "a", "e", "i", "u", "t"]

# Pre-sort by length descending so longest suffix always wins within a step
_STEP1 = sorted(set(_STEP1), key=len, reverse=True)
_STEP2 = sorted(set(_STEP2), key=len, reverse=True)
_STEP3 = sorted(set(_STEP3), key=len, reverse=True)


def stem(word: str) -> str:
    """Return the stem of a single Albanian word (lowercased input)."""
    w = word.lower()
    for suffix in _STEP1:
        if w.endswith(suffix) and len(w) - len(suffix) >= MIN_STEM_LEN:
            return w[: -len(suffix)]
    for suffix in _STEP2:
        if w.endswith(suffix) and len(w) - len(suffix) >= MIN_STEM_LEN:
            return w[: -len(suffix)]
    for suffix in _STEP3:
        if w.endswith(suffix) and len(w) - len(suffix) >= MIN_STEM_LEN:
            return w[: -len(suffix)]
    return w


def stem_text(text: str) -> str:
    """Stem all whitespace-separated tokens in a text string."""
    if not isinstance(text, str) or not text.strip():
        return ""
    return " ".join(stem(w) for w in text.split())
