"""Stage 3 — Exploratory Data Analysis (EDA) functions.

Layer 1 (aggregation): pure functions that take an explicit DataFrame
parameter and return computed results — no data loading, no file I/O.
Layer 2 (plotting and orchestration, Phase 3 T5): functions that turn
the aggregated results into matplotlib figures, save them as PNGs, and
generate the findings report and JSON summary. The module never
switches the Matplotlib backend at import time; backend selection
belongs to the CLI entry point.

The module uses the project's existing cleaning pipeline (src.preprocess)
for display tokenization and before/after examples — never a second
implementation of the production cleaning rules.

Word counting (approved Phase 3 plan §5.2): the raw view
(``word_count_raw``) is a whitespace split of the original review; the
cleaned view (``word_count_clean``) is the ``[a-z']+`` display
tokenizer applied to the production-cleaned text. The n-gram
tokenizer is unchanged (tokens from production-cleaned text).

Contract (L-04): every data aggregation function takes an explicit
DataFrame parameter; pass the training split only. No test-split
access anywhere in this module.
"""
from __future__ import annotations

import hashlib
import re
import time
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from src.config import CLASS_LABELS, NEGATIVE_LABEL, POSITIVE_LABEL
from src.config import (
    DUPLICATE_HASH_SEED,
    DUPLICATE_JACCARD_THRESHOLD,
    DUPLICATE_LSH_BANDS,
    DUPLICATE_LSH_ROWS_PER_BAND,
    DUPLICATE_MINHASH_PERMUTATIONS,
    DUPLICATE_SHINGLE_SIZE,
)
from src.preprocess import TextCleaner

# ---------------------------------------------------------------------
# Display tokenization (EDA-only; never used in production preprocessing)
# ---------------------------------------------------------------------

# Approved display tokenizer: lowercase words with optional apostrophes.
# Digits and punctuation are excluded by construction.
_TOKEN_RE = re.compile(r"[a-z']+")


def _tokenize(text: str) -> list[str]:
    """Deterministic display tokenizer for EDA frequency charts.

    Uses the approved regex `[a-z']+` on lowercase text. This tokenizer
    is used for EDA display charts and the duplicate audit only — never
    for production preprocessing or feature engineering.

    Per the approved Phase 3 specification (plan §5.2) this tokenizer
    defines the CLEANED word-count view (applied to production-cleaned
    text); the raw word-count view is a whitespace split of the
    original review (see :func:`length_distributions`). The n-gram
    tokenizer is unchanged: tokens are extracted from
    production-cleaned text.

    Args:
        text: Input text (cleaned by `clean_text()`).

    Returns:
        List of tokens matching `[a-z']+`.
    """
    if not isinstance(text, str):
        text = str(text)
    return _TOKEN_RE.findall(text.lower())


# ---------------------------------------------------------------------
# Public aggregation functions
# ---------------------------------------------------------------------


def class_balance(df: pd.DataFrame) -> pd.DataFrame:
    """Compute class balance from a labelled DataFrame.

    Args:
        df: DataFrame with a 'label' column containing values from
            CLASS_LABELS ('positive' and 'negative').

    Returns:
        DataFrame with columns ['label', 'count', 'proportion'],
        ordered by CLASS_LABELS.

    Raises:
        ValueError: If df is empty, 'label' column is missing,
                    or contains values outside CLASS_LABELS.
    """
    if df.empty:
        raise ValueError("DataFrame is empty")
    if "label" not in df.columns:
        raise ValueError("Missing required column: 'label'")

    labels = df["label"]
    invalid = sorted(
        (
            value
            for value in labels.unique()
            if not isinstance(value, str) or value not in CLASS_LABELS
        ),
        key=repr,
    )
    if invalid:
        formatted = ", ".join(repr(value) for value in invalid)
        raise ValueError(f"Invalid label(s): {formatted}")

    counts = df["label"].value_counts()
    total = len(df)
    result = pd.DataFrame({
        "label": counts.index,
        "count": counts.values,
        "proportion": counts.values / total,
    })
    # Ensure deterministic ordering by CLASS_LABELS
    result["label"] = pd.Categorical(result["label"], categories=CLASS_LABELS, ordered=True)
    result = result.sort_values("label").reset_index(drop=True)
    return result


def length_distributions(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-review word and character counts for raw and cleaned text.

    Word counting follows the approved Phase 3 specification (plan §5.2):

    * ``word_count_raw`` — whitespace-split token count of the ORIGINAL
      raw review text (``str.split()``). This is the raw view: HTML tag
      fragments such as ``"<br"`` / ``"/>"`` count as words here, and
      punctuation-bearing or digit-bearing whitespace tokens count as
      one word each.
    * ``word_count_clean`` — ``[a-z']+`` display-tokenizer
      (:func:`_tokenize`) count of the production-cleaned text
      (``TextCleaner`` output: entities decoded, tags stripped,
      lowercased, whitespace normalised). Digits and punctuation are
      excluded by the token pattern.

    The two views deliberately use these two DIFFERENT documented
    counting rules, per the approved specification: the raw view is the
    natural whitespace word count of the review as stored, and the
    cleaned view is the token count of the text the model pipeline
    sees. The raw-vs-cleaned delta therefore reflects the cleaning
    operations (entity decoding, tag stripping, whitespace
    normalisation) together with the documented counting-rule
    difference — never a silent second cleaning implementation.

    Character counting is ``str.len()`` on the raw and cleaned strings.

    Args:
        df: DataFrame with 'review' and 'label' columns.

    Returns:
        DataFrame with columns:
            label, word_count_raw, word_count_clean,
            char_count_raw, char_count_clean
        (one row per input review).
    """
    if df.empty:
        return pd.DataFrame(columns=[
            "label", "word_count_raw", "word_count_clean",
            "char_count_raw", "char_count_clean"
        ])

    cleaner = TextCleaner()
    cleaned = cleaner.transform(df["review"].tolist())

    raw_texts = df["review"].astype(str).tolist()
    clean_texts = [str(t) for t in cleaned]

    # Approved methodology (Phase 3 plan §5.2): the raw view is a
    # whitespace split of the original review; the cleaned view is the
    # [a-z']+ display tokenizer on the production-cleaned text.
    result = pd.DataFrame({
        "label": df["label"].values,
        "word_count_raw": [len(t.split()) for t in raw_texts],
        "word_count_clean": [len(_tokenize(t)) for t in clean_texts],
        "char_count_raw": [len(t) for t in raw_texts],
        "char_count_clean": [len(t) for t in clean_texts],
    })
    return result


def top_ngrams(
    df: pd.DataFrame,
    subset: str,
    n: int,
    k: int,
    *,
    stopwords: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Compute top-k n-grams for a given sentiment subset.

    Applies `clean_text()` before tokenization using the approved
    regex `[a-z']+`. Supports n=1 (unigrams) and n=2 (bigrams).
    Returns counts sorted by count descending, then term ascending.

    Args:
        df: DataFrame with 'review' and 'label' columns.
        subset: 'positive' or 'negative' — which class to analyse.
        n: 1 for unigrams, 2 for bigrams.
        k: Number of top n-grams to return (must be positive).
        stopwords: Optional iterable of stopword tokens. If provided,
                   any n-gram containing a stopword token is excluded
                   (display-only; production preprocessing never removes
                   stopwords).

    Returns:
        DataFrame with columns ['term', 'count', 'subset', 'n'].

    Raises:
        ValueError: If subset not in CLASS_LABELS, n not in {1, 2},
                    or k <= 0.
    """
    if subset not in CLASS_LABELS:
        raise ValueError(f"Invalid subset: {subset!r}. Expected one of {CLASS_LABELS}")
    if n not in (1, 2):
        raise ValueError(f"n must be 1 or 2, got {n!r}")
    if not isinstance(k, int) or k <= 0:
        raise ValueError(f"k must be a positive integer, got {k!r}")

    # Filter to subset and clean
    subset_df = df[df["label"] == subset].copy()
    if subset_df.empty:
        return pd.DataFrame(columns=["term", "count", "subset", "n"])

    cleaner = TextCleaner()
    cleaned_texts = cleaner.transform(subset_df["review"].tolist())

    # CountVectorizer with approved token pattern
    vectorizer = CountVectorizer(
        token_pattern=r"[a-z']+",
        lowercase=False,
        ngram_range=(n, n),
    )
    try:
        X = vectorizer.fit_transform(cleaned_texts)
    except ValueError as e:
        # Empty vocabulary (e.g., all empty/punctuation-only documents)
        if "empty vocabulary" in str(e).lower():
            return pd.DataFrame(columns=["term", "count", "subset", "n"])
        raise
    terms = vectorizer.get_feature_names_out()
    counts = np.asarray(X.sum(axis=0)).ravel()

    # Create term-count pairs and sort: count desc, term asc
    term_counts = list(zip(terms, counts))
    term_counts.sort(key=lambda x: (-x[1], x[0]))

    # Apply stopword filtering if provided
    if stopwords is not None:
        stop_set = set(stopwords)
        def has_stopword(term: str) -> bool:
            return any(tok in stop_set for tok in term.split())
        term_counts = [(t, c) for t, c in term_counts if not has_stopword(t)]

    # Take top-k
    term_counts = term_counts[:k]

    return pd.DataFrame({
        "term": [t for t, _ in term_counts],
        "count": [c for _, c in term_counts],
        "subset": subset,
        "n": n,
    })


def get_display_stopwords() -> set[str] | None:
    """Load NLTK English stopwords for display-only charts (RSK-04).

    Loads lazily at first call. Attempts one quiet download if the
    corpus is missing. Returns None if unavailable — callers should
    skip filtered charts and note the limitation.

    State machine:
      - _attempted == False:  first call, try NLTK corpus
      - _attempted == True:   already tried; return cached result
    Returns:
        Set of stopword strings, or None if NLTK data is unavailable.
    """
    # Module-level cache to avoid repeated NLTK lookups
    if not hasattr(get_display_stopwords, "_attempted"):
        get_display_stopwords._attempted = False
        get_display_stopwords._cache: set[str] | None = None

    if get_display_stopwords._attempted:
        # Already tried once; return cached result (may be None)
        return get_display_stopwords._cache

    get_display_stopwords._attempted = True

    try:
        import nltk
        from nltk.corpus import stopwords
        try:
            stop_set = set(stopwords.words("english"))
            get_display_stopwords._cache = stop_set
            return stop_set
        except LookupError:
            # One quiet download attempt (approved behaviour)
            try:
                nltk.download("stopwords", quiet=True)
                stop_set = set(stopwords.words("english"))
                get_display_stopwords._cache = stop_set
                return stop_set
            except Exception:
                get_display_stopwords._cache = None
                return None
    except Exception:
        get_display_stopwords._cache = None
        return None


# ---------------------------------------------------------------------
# Cleaning demonstration
# ---------------------------------------------------------------------

# Fixed synthetic examples — never real IMDB review text.
# These are raw input strings; cleaned versions are computed via clean_text().
SYNTHETIC_EXAMPLES = [
    "This <br /> is a <b>great</b> movie!",
    "I did not like it at all.",
    "<i>Never</i> again   will   I watch this.",
]


# Markup-detection patterns for the cleaning-effect aggregate
# statistics (Phase 3 plan §5.6 — the regexes are specified there and
# are applied to the ORIGINAL raw review text):
_HTML_TAG_RE = re.compile(r"<[^>]+>")          # e.g. "<br />", "<b>", "</i>"
_HTML_ENTITY_RE = re.compile(r"&[a-z#0-9]+;")  # e.g. "&amp;", "&#39;", "&quot;"


def _markup_spans(text: str) -> list[tuple[int, int]]:
    """All HTML-tag and HTML-entity match spans in one raw review.

    Detection definitions (unchanged, plan §5.6, applied to the
    ORIGINAL raw text):

    * tag:     ``<[^>]+>``      (e.g. ``"<br />"``, ``"<b>"``, ``"</i>"``)
    * entity:  ``&[a-z#0-9]+;`` (e.g. ``"&amp;"``, ``"&#39;"``, ``"&quot;"``)

    Returns the half-open ``(start, end)`` spans of every match from
    BOTH patterns, unmerged.
    """
    spans = [
        (m.start(), m.end())
        for m in _HTML_TAG_RE.finditer(text)
    ]
    spans.extend(
        (m.start(), m.end())
        for m in _HTML_ENTITY_RE.finditer(text)
    )
    return spans


def _merge_intervals(
    spans: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Merge overlapping AND adjacent half-open intervals.

    ``[(0, 3), (3, 6)]`` (adjacent) merges to ``[(0, 6)]``;
    ``[(0, 17), (10, 15)]`` (nested) merges to ``[(0, 17)]``.
    The union length is invariant to adjacency merging — it is the
    overlap elimination that matters for counting.
    """
    if not spans:
        return []
    ordered = sorted(spans)
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end:  # overlapping or adjacent
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged


def _markup_char_count(text: str) -> int:
    """Total length of the UNION of all tag and entity match spans.

    A tag match counts its full bracketed span (``"<br />"`` = 6
    characters); an entity match counts its full pattern (``"&amp;"``
    = 5 characters). All tag and entity spans are collected, then
    overlapping and adjacent intervals are merged, and the merged
    union length is returned.

    This prevents double-counting an entity nested inside a tag span:
    for ``"<a title='&amp;'>x</a>"`` the tag spans are ``[0, 17)`` and
    ``[18, 22)`` and the entity span ``[10, 15)`` lies INSIDE the
    first tag span, so the union is 17 + 4 = 21 characters — not the
    naive independent sum 21 + 5 = 26. The union bound also
    guarantees ``markup_char_count <= len(text)`` by construction,
    so the markup share can never exceed 100% of raw characters.
    """
    merged = _merge_intervals(_markup_spans(text))
    return sum(end - start for start, end in merged)


def cleaning_before_after(df: pd.DataFrame) -> dict:
    """Demonstrate cleaning on fixed synthetic examples and report the
    complete aggregate cleaning-effect statistics (Phase 3 plan §5.6)
    computed from the supplied training DataFrame.

    Never returns or retains actual review text from ``df`` — only
    summary statistics. Before/after examples are fixed synthetic
    strings, not sampled from the input data.

    Aggregate definitions (all computed on the supplied DataFrame with
    the existing production cleaner, ``TextCleaner``):

    * ``chars_removed_per_review`` (internal): ``len(raw) - len(cleaned)``
      for every review; its mean and median are reported as
      ``mean_chars_removed_per_review`` and
      ``median_chars_removed_per_review``.
    * ``token_count_delta_per_review`` (internal):
      ``word_count_raw - word_count_clean`` per review, where
      ``word_count_raw`` is the whitespace-split count of the original
      review and ``word_count_clean`` is the ``[a-z']+`` token count
      of the production-cleaned review (the two approved counting
      rules, plan §5.2). Its mean is reported as
      ``mean_token_count_delta_per_review``. The delta reflects the
      cleaning operations together with the documented counting-rule
      difference; it is NOT a pure markup measure.
    * ``pct_reviews_with_html_tag``: percentage of reviews whose
      ORIGINAL raw text contains at least one match of the tag
      pattern ``<[^>]+>`` (plan §5.6).
    * ``pct_reviews_with_html_entity``: percentage of reviews whose
      original raw text contains at least one match of the entity
      pattern ``&[a-z#0-9]+;`` (plan §5.6).
    * ``markup_char_count`` / ``markup_share_of_raw_chars``: total
      number of raw characters inside the UNION of detected tag and
      entity matches, and that total as a share of ALL raw
      characters. All match spans (tags AND entities) are collected
      per review and overlapping/adjacent intervals are merged before
      summing, so an entity nested inside a tag (e.g.
      ``"<a title='&amp;'>"``) is counted exactly once. The union is
      bounded by the review length by construction, so the share can
      never exceed 100%. This measures DETECTED MARKUP SIZE ONLY and
      is deliberately distinct from the total character reduction
      (``chars_removed``): whitespace normalisation and entity
      decoding also change character counts (e.g. ``"&amp;"`` is 5
      markup characters but only 4 removed characters once decoded
      to ``"&"``).

    Percentages are ``0.0`` when the denominator is zero (e.g. an
    all-empty-review corpus) — documented, not an error.

    Args:
        df: DataFrame with 'review' and 'label' columns.

    Returns:
        Dictionary with:
            examples: list of {'raw': str, 'cleaned': str} pairs — fixed
                synthetic examples, not sampled from df.
            aggregate: dict with total_reviews, changed_reviews,
                raw_char_count, cleaned_char_count, chars_removed,
                pct_chars_removed, raw_token_count, cleaned_token_count,
                reviews_with_token_count_change, plus the six §5.6
                measurements: mean_chars_removed_per_review,
                median_chars_removed_per_review,
                mean_token_count_delta_per_review,
                pct_reviews_with_html_tag, pct_reviews_with_html_entity,
                markup_char_count and markup_share_of_raw_chars.

    Raises:
        ValueError: If df is empty or 'review' column is missing.
    """
    if df.empty:
        raise ValueError("DataFrame is empty")
    if "review" not in df.columns:
        raise ValueError("Missing required column: 'review'")

    # Build fixed synthetic examples using the production cleaner.
    cleaner = TextCleaner()
    examples = []
    for raw in SYNTHETIC_EXAMPLES:
        cleaned = cleaner.transform([raw])[0]
        examples.append({"raw": raw, "cleaned": cleaned})

    # Aggregate statistics from the input DataFrame (never retain text).
    cleaner_full = TextCleaner()
    cleaned_series = cleaner_full.transform(
        df["review"].astype(str).tolist()
    )

    raw_texts = df["review"].astype(str).tolist()
    clean_texts = [str(t) for t in cleaned_series]
    n_reviews = len(raw_texts)

    raw_char_count = sum(len(t) for t in raw_texts)
    cleaned_char_count = sum(len(t) for t in clean_texts)
    chars_removed = raw_char_count - cleaned_char_count

    # Per-review raw/cleaned token counts under the approved §5.2
    # counting rules: whitespace split for raw, [a-z']+ for cleaned.
    raw_word_counts = [len(t.split()) for t in raw_texts]
    clean_word_counts = [len(_tokenize(t)) for t in clean_texts]
    raw_token_count = sum(raw_word_counts)
    cleaned_token_count = sum(clean_word_counts)

    chars_removed_per_review = [
        len(raw) - len(clean) for raw, clean in zip(raw_texts, clean_texts)
    ]
    token_delta_per_review = [
        rw - cw
        for rw, cw in zip(raw_word_counts, clean_word_counts)
    ]

    changed_reviews = sum(
        1 for r, c in zip(raw_texts, clean_texts) if r != c
    )
    changed_token_count = sum(
        1 for delta in token_delta_per_review if delta != 0
    )

    pct_chars_removed = (
        (chars_removed / raw_char_count * 100.0)
        if raw_char_count > 0
        else 0.0
    )
    mean_chars_removed_per_review = (
        sum(chars_removed_per_review) / n_reviews if n_reviews else 0.0
    )
    median_chars_removed_per_review = (
        float(np.median(chars_removed_per_review)) if n_reviews else 0.0
    )
    mean_token_count_delta_per_review = (
        sum(token_delta_per_review) / n_reviews if n_reviews else 0.0
    )

    reviews_with_tag = sum(
        1 for t in raw_texts if _HTML_TAG_RE.search(t)
    )
    reviews_with_entity = sum(
        1 for t in raw_texts if _HTML_ENTITY_RE.search(t)
    )
    pct_reviews_with_html_tag = (
        (reviews_with_tag / n_reviews * 100.0) if n_reviews else 0.0
    )
    pct_reviews_with_html_entity = (
        (reviews_with_entity / n_reviews * 100.0) if n_reviews else 0.0
    )

    markup_char_count = sum(_markup_char_count(t) for t in raw_texts)
    markup_share_of_raw_chars = (
        (markup_char_count / raw_char_count * 100.0)
        if raw_char_count > 0
        else 0.0
    )

    aggregate = {
        "total_reviews": len(df),
        "changed_reviews": changed_reviews,
        "raw_char_count": raw_char_count,
        "cleaned_char_count": cleaned_char_count,
        "chars_removed": chars_removed,
        "pct_chars_removed": round(pct_chars_removed, 4),
        "raw_token_count": raw_token_count,
        "cleaned_token_count": cleaned_token_count,
        "reviews_with_token_count_change": changed_token_count,
        # --- Phase 3 plan §5.6 aggregate measurements ---
        "mean_chars_removed_per_review": round(
            mean_chars_removed_per_review, 4
        ),
        "median_chars_removed_per_review": round(
            median_chars_removed_per_review, 4
        ),
        "mean_token_count_delta_per_review": round(
            mean_token_count_delta_per_review, 4
        ),
        "pct_reviews_with_html_tag": round(pct_reviews_with_html_tag, 4),
        "pct_reviews_with_html_entity": round(
            pct_reviews_with_html_entity, 4
        ),
        "markup_char_count": markup_char_count,
        "markup_share_of_raw_chars": round(markup_share_of_raw_chars, 4),
    }

    return {"examples": examples, "aggregate": aggregate}


# ---------------------------------------------------------------------
# Rating distribution
# ---------------------------------------------------------------------


def rating_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Compute rating × label distribution for the labelled training data.

    Args:
        df: DataFrame with 'rating' and 'label' columns. Rating must be an
            integer from 1 to 10. Label must be 'positive' or 'negative'.

    Returns:
        DataFrame with columns ['rating', 'label', 'count']. Contains one
        row per rating × label combination (ratings 1-10 × both labels),
        including zero-count combinations. Ordered by rating ascending,
        then negative before positive.

    Raises:
        ValueError: If df is empty, required columns are missing,
                    ratings are outside 1-10 or non-integer,
                    labels are outside CLASS_LABELS,
                    or rating/label combinations violate the approved
                    convention (negative must be 1-4, positive must be 7-10).
    """
    if df.empty:
        raise ValueError("DataFrame is empty")
    if "rating" not in df.columns:
        raise ValueError("Missing required column: 'rating'")
    if "label" not in df.columns:
        raise ValueError("Missing required column: 'label'")

    labels = df["label"]
    invalid_labels = sorted(
        (value for value in labels.unique()
         if not isinstance(value, str) or value not in CLASS_LABELS),
        key=repr,
    )
    if invalid_labels:
        formatted = ", ".join(repr(v) for v in invalid_labels)
        raise ValueError(f"Invalid label(s): {formatted}")

    ratings = df["rating"]
    invalid_ratings = []
    for value in ratings.unique():
        if pd.isna(value):
            invalid_ratings.append(value)
        elif not isinstance(value, (int, np.integer)) or isinstance(value, bool):
            invalid_ratings.append(value)
        elif value < 1 or value > 10:
            invalid_ratings.append(value)

    if invalid_ratings:
        formatted = ", ".join(repr(v) for v in invalid_ratings)
        raise ValueError(f"Invalid rating(s): {formatted}")

    # Rating/label convention violations
    negative_mask = labels == NEGATIVE_LABEL
    positive_mask = labels == POSITIVE_LABEL

    neg_ratings = ratings[negative_mask]
    pos_ratings = ratings[positive_mask]

    neg_violations = neg_ratings[(neg_ratings < 1) | (neg_ratings > 4)]
    pos_violations = pos_ratings[(pos_ratings < 7) | (pos_ratings > 10)]

    violation_ratings = pd.concat([neg_violations, pos_violations])
    if len(violation_ratings) > 0:
        formatted = ", ".join(str(int(v)) for v in violation_ratings)
        raise ValueError(
            f"Rating/label violations (negative must be 1-4, "
            f"positive must be 7-10): {formatted}"
        )

    # Build complete rating × label grid (ratings 1-10, both labels)
    all_ratings = list(range(1, 11))
    all_labels = [NEGATIVE_LABEL, POSITIVE_LABEL]

    grid = []
    for rating in all_ratings:
        for label in all_labels:
            count = int(
                ((df["rating"] == rating) & (df["label"] == label)).sum()
            )
            grid.append({"rating": rating, "label": label, "count": count})

    return pd.DataFrame(grid, columns=["rating", "label", "count"])


# ---------------------------------------------------------------------
# Duplicate audit (within-training-split only; plan §5.4-5.5, §6)
# ---------------------------------------------------------------------
#
# Audit contract (approved Phase 3 plan §4.2/§6, plus the T4 review fixes
# R1-R6):
#
# * Exact duplicates are reviews whose ``clean_text()`` output is
#   byte-identical. They are detected by an INDEPENDENT SHA-256 grouping
#   pass that runs before, and completely apart from, the MinHash/LSH
#   near-duplicate stage (R1). The definition is identical cleaned text,
#   NOT identical shingle sets: different texts that merely share a
#   5-gram shingle set are near duplicates, never exact duplicates.
#   Identical short reviews and identical empty cleaned strings ARE
#   exact duplicates. The exact stage has no minimum review length.
#
# * Near duplicates are LSH candidate pairs verified by exact Jaccard
#   >= DUPLICATE_JACCARD_THRESHOLD (0.8) over hashed 5-gram shingle
#   sets. Every member of every exact group is strictly excluded from
#   the near-duplicate stage, so the exact and near reports are
#   disjoint (R3): an exact-group member cannot re-enter a near cluster
#   through another member. Documents with fewer than
#   DUPLICATE_SHINGLE_SIZE tokens are excluded from MinHash signatures
#   and LSH buckets (they would otherwise all collide through empty
#   signatures and pollute candidate generation) and are counted in the
#   summary as short-document exclusions (R6). They remain eligible for
#   the exact pass.
#
# * ``row_indices`` and ``labels`` in every output row are ZERO-BASED
#   POSITIONAL indices into the input DataFrame (``df.iloc`` row
#   positions), not ``df.index`` labels. ``labels[k]`` is the label of
#   the review at position ``row_indices[k]``.
#
# * Cluster statistics (``min_jaccard`` / ``mean_jaccard``) are computed
#   over ALL within-cluster member pairs, including transitive pairs
#   that were never accepted as verified edges: a connected component
#   is not necessarily a clique, and these statistics are the honest
#   measure of intra-cluster cohesion (R3). A ``min_jaccard`` below the
#   acceptance threshold reveals a transitive pair inside the cluster.
#
# * Candidate pairs (LSH bucket collisions) and Jaccard-verified pairs
#   are different things and are reported as separate counts; candidate
#   counts are never presented as detected duplicates (R4).
#
# * The MinHash permutation parameters are drawn ONCE per audit from
#   ``numpy.random.default_rng(DUPLICATE_HASH_SEED)`` and reused for
#   every document (R5); ``a_i`` is odd, ``b_i`` arbitrary, modulus
#   2^61 - 1 (plan §6.2). Shingles are hashed with
#   ``hashlib.blake2b(digest_size=8)`` (plan §6.2). Signature
#   construction is vectorised with overflow-safe Mersenne modular
#   arithmetic (never a naive uint64 product; verified against the
#   Python big-integer reference in tests).
#
# * The input DataFrame is never modified (read-only audit; RSK-06:
#   findings are reported, never acted upon).

_DUPLICATE_PRIME = 2**61 - 1        # Mersenne prime modulus (plan §6.2)
_MERS_MASK = _DUPLICATE_PRIME      # low-61-bit mask for Mersenne folds
_MASK_31 = (1 << 31) - 1           # 31-bit split mask for safe products
_MASK_30 = (1 << 30) - 1           # 30-bit split mask

# Bounded-memory shingle-hash cache: within one audit, shingles are
# hashed once per chunk of this many documents and the hashed value is
# reused wherever the same shingle occurs (R5.3). A full-corpus cache
# on 25,000 IMDB-length reviews would hold ~5 million shingle strings
# (several hundred MB); chunking keeps peak memory within the plan §9
# budget (< 1 GB) while capturing within-chunk reuse. This chunking is
# a documented, deliberate memory-safety measure, not a behaviour
# change: hashed values are deterministic, so results are identical
# either way.
_SHINGLE_CACHE_CHUNK_DOCS = 2000

# Signature batch size (shingle values per vectorised pass), chosen for
# cache locality; purely a performance constant with no output effect.
_SIGNATURE_CHUNK_VALUES = 2_000_000


def _validate_duplicate_config() -> None:
    """Validate the duplicate-audit configuration dimensions (R6).

    Raises:
        ValueError: If ``DUPLICATE_LSH_BANDS * DUPLICATE_LSH_ROWS_PER_BAND``
            does not equal ``DUPLICATE_MINHASH_PERMUTATIONS``, or any
            dimension/threshold constant is out of range. Raised before
            any document is processed; inconsistent dimensions are never
            silently truncated.
    """
    if DUPLICATE_LSH_BANDS < 1:
        raise ValueError(
            f"DUPLICATE_LSH_BANDS must be >= 1, got {DUPLICATE_LSH_BANDS}"
        )
    if DUPLICATE_LSH_ROWS_PER_BAND < 1:
        raise ValueError(
            "DUPLICATE_LSH_ROWS_PER_BAND must be >= 1, "
            f"got {DUPLICATE_LSH_ROWS_PER_BAND}"
        )
    if DUPLICATE_MINHASH_PERMUTATIONS < 1:
        raise ValueError(
            "DUPLICATE_MINHASH_PERMUTATIONS must be >= 1, "
            f"got {DUPLICATE_MINHASH_PERMUTATIONS}"
        )
    if DUPLICATE_LSH_BANDS * DUPLICATE_LSH_ROWS_PER_BAND != DUPLICATE_MINHASH_PERMUTATIONS:
        raise ValueError(
            "Inconsistent duplicate-audit configuration: "
            f"DUPLICATE_LSH_BANDS ({DUPLICATE_LSH_BANDS}) * "
            f"DUPLICATE_LSH_ROWS_PER_BAND ({DUPLICATE_LSH_ROWS_PER_BAND}) "
            f"= {DUPLICATE_LSH_BANDS * DUPLICATE_LSH_ROWS_PER_BAND}, "
            f"but DUPLICATE_MINHASH_PERMUTATIONS is "
            f"{DUPLICATE_MINHASH_PERMUTATIONS}. Signature values would not "
            "fill the bands exactly; refusing to truncate silently."
        )
    if DUPLICATE_MINHASH_PERMUTATIONS % DUPLICATE_LSH_BANDS != 0:
        raise ValueError(
            "DUPLICATE_MINHASH_PERMUTATIONS must be divisible by "
            f"DUPLICATE_LSH_BANDS, got {DUPLICATE_MINHASH_PERMUTATIONS} "
            f"and {DUPLICATE_LSH_BANDS}"
        )
    if DUPLICATE_SHINGLE_SIZE < 1:
        raise ValueError(
            f"DUPLICATE_SHINGLE_SIZE must be >= 1, got {DUPLICATE_SHINGLE_SIZE}"
        )
    if not (0 < DUPLICATE_JACCARD_THRESHOLD <= 1):
        raise ValueError(
            "DUPLICATE_JACCARD_THRESHOLD must lie in (0, 1], got "
            f"{DUPLICATE_JACCARD_THRESHOLD}"
        )


def _mod_mul(a: int, b: int, p: int) -> int:
    """Overflow-safe modular multiplication: ``(a * b) mod p``.

    Python big-integer reference oracle for the vectorised modular
    arithmetic (R5.6). The vectorised production path must match this
    function exactly; tests verify that on randomized and adversarial
    boundary values.
    """
    return (int(a) * int(b)) % int(p)


def _mod_add(a: int, b: int, p: int) -> int:
    """Overflow-safe modular addition: ``(a + b) mod p``.

    Python big-integer reference oracle (R5.6).
    """
    return (int(a) + int(b)) % int(p)


def _hash_shingle(shingle: str) -> int:
    """Hash one shingle to a 64-bit unsigned integer (plan §6.2).

    Uses ``hashlib.blake2b(digest_size=8)`` over the UTF-8 encoded
    shingle text, read little-endian. Deterministic across processes
    and platforms (unlike Python's builtin ``hash``, which is
    PYTHONHASHSEED-randomized for strings).
    """
    digest = hashlib.blake2b(
        shingle.encode("utf-8"), digest_size=8
    ).digest()
    return int.from_bytes(digest, byteorder="little")


def _shingle_hashes(tokens: list[str], size: int) -> np.ndarray:
    """Hash every contiguous token ``size``-gram to a uint64 (plan §4.2).

    The i-th k-gram is the single-space join of ``tokens[i:i+size]``
    (the plan §6.2 shingle text) hashed with :func:`_hash_shingle`.

    Args:
        tokens: Token list (from the approved ``[a-z']+`` tokenizer).
        size: Shingle size (``DUPLICATE_SHINGLE_SIZE``).

    Returns:
        ``np.ndarray`` of dtype uint64 with one hash per k-gram
        occurrence (length ``max(0, len(tokens) - size + 1)``);
        duplicates are preserved here and removed by the caller when
        set semantics are needed.
    """
    if len(tokens) < size:
        return np.empty(0, dtype=np.uint64)
    count = len(tokens) - size + 1
    return np.fromiter(
        (
            _hash_shingle(" ".join(tokens[i : i + size]))
            for i in range(count)
        ),
        dtype=np.uint64,
        count=count,
    )


def _permutation_parameters(
    num_perms: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Draw the MinHash permutation parameters ONCE (R5.1, plan §6.2).

    Both coefficient arrays are drawn from a single
    ``numpy.random.default_rng(seed)`` stream — one draw per audit,
    reused for every document:

    * ``a_i``: odd, uniform over ``[1, p)`` — drawn as ``2k + 1`` with
      ``k`` uniform over ``[0, (p-1)//2)``.
    * ``b_i``: arbitrary, uniform over ``[0, p)``.

    Args:
        num_perms: Number of permutations (``DUPLICATE_MINHASH_PERMUTATIONS``).
        seed: Deterministic seed (``DUPLICATE_HASH_SEED``).

    Returns:
        Tuple ``(a, b)`` of int64 arrays, each of length ``num_perms``,
        with values in ``[0, p)`` (``a`` odd).
    """
    rng = np.random.default_rng(seed)
    a = rng.integers(
        0, (_DUPLICATE_PRIME - 1) // 2, size=num_perms, dtype=np.int64
    ) * 2 + 1
    b = rng.integers(
        0, _DUPLICATE_PRIME, size=num_perms, dtype=np.int64
    )
    return a, b


def _vectorized_modmul_add_split(
    a_hi: int | np.ndarray,
    a_lo: int | np.ndarray,
    b: int | np.ndarray,
    x_hi: np.ndarray,
    x_lo: np.ndarray,
) -> np.ndarray:
    """Vectorised overflow-safe ``(a * x + b) mod p`` on pre-split values.

    This is the optimised production core (R5.4/R5.5). Inputs must be
    reduced: ``a < p``, ``b < p``, and ``x = a_hi*2^31 + a_lo`` /
    ``x = x_hi*2^31 + x_lo`` with ``x < p``.

    The product ``a * x`` (up to ~2^122) is decomposed with 31-bit
    halves so that every intermediate stays below 2^63 — no int64
    overflow and no silent uint64 wraparound:

    .. code-block:: text

        a*x = a_hi*x_hi*2^62 + (a_hi*x_lo + a_lo*x_hi)*2^31 + a_lo*x_lo
        2^61 = 1 (mod p)  =>  2^62 = 2 (mod p)

    Each partial is folded with the Mersenne identity
    ``z = hi*2^61 + lo => z = hi + lo (mod p)``.

    Args:
        a_hi: ``a >> 31`` (int64 scalar or array, < 2^30).
        a_lo: ``a & (2^31 - 1)`` (int64, < 2^31).
        b: Additive coefficient (int64, < p).
        x_hi: ``x >> 31`` (int64 array, < 2^30).
        x_lo: ``x & (2^31 - 1)`` (int64 array, < 2^31).

    Returns:
        int64 array of ``(a * x + b) mod p``, exact for all inputs —
        verified against the Python big-integer reference in tests.
    """
    p = _DUPLICATE_PRIME
    # Four partial products, each provably < 2^63:
    t0 = a_hi * x_hi          # < 2^60
    t1 = a_hi * x_lo          # < 2^61
    t2 = a_lo * x_hi          # < 2^61
    t3 = a_lo * x_lo          # < 2^62
    s12 = t1 + t2             # < 2^62

    # Mersenne fold of each oversized partial: z = hi*2^61 + lo.
    hi = t3 >> 61
    m3 = (t3 & _MERS_MASK) + hi       # <= 2^61 + 1
    m3 -= p * (m3 >= p)

    hi = s12 >> 61
    m2 = (s12 & _MERS_MASK) + hi      # <= 2^61 + 1
    m2 -= p * (m2 >= p)

    # t0 * 2^62 == t0 * 2 (mod p); t0*2 < 2^61 fits int64.
    term1 = t0 << 1
    term1 -= p * (term1 >= p)

    # m2 * 2^31: split m2 at 2^30 so the shifted part stays < 2^61,
    # and fold the 2^61 carry via the Mersenne identity.
    m2_hi = m2 >> 30
    m2_lo = m2 & _MASK_30
    term2 = (m2_lo << 31) + m2_hi     # <= p
    term2 -= p * (term2 >= p)

    # Sum of four values each < p plus b < p: < 4p + p... (three terms
    # plus b) stays below 2^63 because 4p = 2^63 - 4 < int64 max.
    acc = m3 + term1 + term2 + b      # < 4p < 2^63
    hi = acc >> 61                    # <= 3
    result = (acc & _MERS_MASK) + hi  # <= 2^61 + 3
    result -= p * (result >= p)
    return result


def _vectorized_modmul_add(
    a: int | np.ndarray,
    b: int | np.ndarray,
    x: np.ndarray | int,
) -> np.ndarray:
    """Vectorised overflow-safe ``(a * x + b) mod p`` (R5.4/R5.5).

    Convenience wrapper around
    :func:`_vectorized_modmul_add_split` that accepts unreduced-shaped
    inputs (``a`` odd or not, any layout) and performs the 31-bit
    splits internally. ``a`` and ``b`` must lie in ``[0, p)`` and ``x``
    must already be reduced modulo ``p``.

    Must match the Python big-integer reference
    ``(a * x + b) % p`` exactly; enforced by tests over randomized
    values and adversarial boundary values (R5.7).
    """
    x_arr = np.asarray(x, dtype=np.int64)
    a_arr = np.asarray(a, dtype=np.int64)
    b_arr = np.asarray(b, dtype=np.int64)
    if np.any(a_arr < 0) or np.any(a_arr >= _DUPLICATE_PRIME):
        raise ValueError("a values must lie in [0, p)")
    if np.any(b_arr < 0) or np.any(b_arr >= _DUPLICATE_PRIME):
        raise ValueError("b values must lie in [0, p)")
    if np.any(x_arr < 0) or np.any(x_arr >= _DUPLICATE_PRIME):
        raise ValueError("x values must lie in [0, p)")
    return _vectorized_modmul_add_split(
        a_arr >> 31, a_arr & _MASK_31, b_arr, x_arr >> 31, x_arr & _MASK_31
    )


def _minhash_signature(
    shingles: np.ndarray | list[int],
    a: np.ndarray,
    b: np.ndarray,
) -> np.ndarray:
    """Compute one document's MinHash signature (plan §4.2, §6.2 step 3).

    ``signature[i] = min over h in shingles of (a_i * h + b_i) mod p``
    with ``p = 2^61 - 1``.

    Args:
        shingles: Shingle hashes (uint64 or int64; values are reduced
            modulo ``p`` internally). Must contain at least one value —
            documents with no shingles are excluded from the
            near-duplicate stage by construction (R6) and calling this
            with an empty array is an error, not a signature.
        a: Odd permutation coefficients from :func:`_permutation_parameters`.
        b: Additive coefficients from :func:`_permutation_parameters`.

    Returns:
        int64 array of length ``len(a)`` with values in ``[0, p)``.

    Raises:
        ValueError: If ``shingles`` is empty or ``a``/``b`` mismatch.
    """
    a_arr = np.asarray(a, dtype=np.int64)
    b_arr = np.asarray(b, dtype=np.int64)
    if len(a_arr) != len(b_arr):
        raise ValueError(
            f"a and b must have the same length, got {len(a_arr)} and {len(b_arr)}"
        )
    x = np.asarray(shingles)
    if x.size == 0:
        raise ValueError(
            "minhash signature requires at least one shingle hash; "
            "documents with fewer than DUPLICATE_SHINGLE_SIZE tokens "
            "are excluded from the near-duplicate stage before signing"
        )
    x_reduced = (x.astype(np.uint64) % np.uint64(_DUPLICATE_PRIME)).astype(np.int64)
    # (n_shingles, n_perms) via broadcasting, then per-permutation min.
    values = _vectorized_modmul_add(
        a_arr[None, :], b_arr[None, :], x_reduced[:, None]
    )
    return values.min(axis=0)


def _batch_minhash_signatures(
    flat_reduced: np.ndarray,
    starts: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
) -> np.ndarray:
    """Vectorised signatures for a whole document batch (R5 performance).

    Produces exactly the same result as calling
    :func:`_minhash_signature` per document: the modular arithmetic is
    exact integer math and ``min`` is order-independent. Documents are
    processed in value-chunks for cache locality; the permutation
    parameters are the same reused arrays for every document.

    Args:
        flat_reduced: Concatenated per-document shingle hashes, already
            reduced modulo ``p`` (int64).
        starts: Start offset of each document's slice in ``flat_reduced``
            (strictly increasing int64; every slice is non-empty).
        a: Odd coefficients (length P).
        b: Additive coefficients (length P).

    Returns:
        int64 matrix of shape ``(len(starts), P)``.
    """
    n_docs = len(starts)
    n_perms = len(a)
    signatures = np.full((n_docs, n_perms), _DUPLICATE_PRIME, dtype=np.int64)
    if n_docs == 0 or flat_reduced.size == 0:
        return signatures

    a_hi = a >> 31
    a_lo = a & _MASK_31
    x_hi = flat_reduced >> 31
    x_lo = flat_reduced & _MASK_31

    # Document-aligned value chunks (pure performance; no output effect).
    doc_counts = np.diff(np.append(starts, flat_reduced.size))
    boundaries = [0]
    acc = 0
    for doc_idx in range(n_docs):
        acc += int(doc_counts[doc_idx])
        if acc >= _SIGNATURE_CHUNK_VALUES:
            boundaries.append(doc_idx + 1)
            acc = 0
    if boundaries[-1] != n_docs:
        boundaries.append(n_docs)

    for c in range(len(boundaries) - 1):
        d0, d1 = boundaries[c], boundaries[c + 1]
        s0 = int(starts[d0])
        # Chunk end: the start of the next chunk, or the end of the
        # concatenated array for the final chunk.
        s1 = int(starts[d1]) if d1 < n_docs else flat_reduced.size
        chunk_starts = (starts[d0:d1] - s0).astype(np.int64)
        for j in range(n_perms):
            values = _vectorized_modmul_add_split(
                int(a_hi[j]), int(a_lo[j]), int(b[j]),
                x_hi[s0:s1], x_lo[s0:s1],
            )
            per_doc_min = np.minimum.reduceat(values, chunk_starts)
            col = signatures[d0:d1, j]
            np.minimum(col, per_doc_min, out=col)
    return signatures


def _lsh_band_keys(
    signature: np.ndarray | list[int] | list[list[int]],
    num_bands: int,
    rows_per_band: int,
) -> list[int]:
    """LSH band keys for one signature (plan §4.2, §6.2 step 4).

    The band INDEX is hashed together with the band's signature slice
    (R6): each key is ``blake2b(digest_size=8)`` over the 4-byte
    little-endian band index followed by the slice's int64 bytes, read
    little-endian. Values from different bands therefore cannot
    collide by being treated as the same band. Deterministic across
    processes.

    Args:
        signature: Signature vector of length
            ``num_bands * rows_per_band``.
        num_bands: Number of bands (``DUPLICATE_LSH_BANDS``).
        rows_per_band: Rows per band (``DUPLICATE_LSH_ROWS_PER_BAND``).

    Returns:
        List of ``num_bands`` integer keys.

    Raises:
        ValueError: If the signature length does not equal
            ``num_bands * rows_per_band`` — dimensions are validated
            before banding, never silently truncated (R6).
    """
    sig = np.ascontiguousarray(np.asarray(signature, dtype=np.int64).ravel())
    if sig.size != num_bands * rows_per_band:
        raise ValueError(
            "Signature length does not match the LSH banding dimensions: "
            f"signature has {sig.size} values, but num_bands "
            f"({num_bands}) * rows_per_band ({rows_per_band}) = "
            f"{num_bands * rows_per_band}. Refusing to band an "
            "inconsistent signature."
        )
    keys = []
    for band in range(num_bands):
        start = band * rows_per_band
        chunk = sig[start : start + rows_per_band]
        digest = hashlib.blake2b(
            band.to_bytes(4, "little") + chunk.tobytes(),
            digest_size=8,
        ).digest()
        keys.append(int.from_bytes(digest, byteorder="little"))
    return keys


def _candidate_pairs(
    signatures: np.ndarray,
    num_bands: int,
    rows_per_band: int,
) -> list[tuple[int, int]]:
    """Generate sorted unique LSH candidate pairs (plan §4.2, §6.2).

    Documents sharing any band key become candidates. Candidate pairs
    are LSH bucket collisions — they are NOT verified duplicates; the
    Jaccard verification stage accepts or rejects each one separately.

    Determinism: bucket lists are appended in ascending document order
    and the returned pair list is sorted, so the output never depends
    on dict or set iteration order.

    Args:
        signatures: int64 matrix ``(n_docs, num_bands * rows_per_band)``.
        num_bands: Number of bands.
        rows_per_band: Rows per band.

    Returns:
        Sorted list of unique ``(i, j)`` positional document-index
        pairs with ``i < j``.

    Raises:
        ValueError: If the signature width does not equal
            ``num_bands * rows_per_band`` (validated before banding).
    """
    sigs = np.asarray(signatures, dtype=np.int64)
    if sigs.ndim != 2:
        raise ValueError(
            f"signatures must be a 2-D matrix, got {sigs.ndim} dimension(s)"
        )
    if sigs.shape[1] != num_bands * rows_per_band:
        raise ValueError(
            "Signature width does not match the LSH banding dimensions: "
            f"got {sigs.shape[1]} values per signature, expected "
            f"num_bands ({num_bands}) * rows_per_band ({rows_per_band}) "
            f"= {num_bands * rows_per_band}"
        )
    buckets: dict[int, list[int]] = {}
    for doc in range(sigs.shape[0]):
        for key in _lsh_band_keys(sigs[doc], num_bands, rows_per_band):
            bucket = buckets.get(key)
            if bucket is None:
                buckets[key] = [doc]
            else:
                bucket.append(doc)
    pairs: set[tuple[int, int]] = set()
    for docs in buckets.values():
        # docs is in ascending document order by construction.
        if len(docs) < 2:
            continue
        for i in range(len(docs)):
            for j in range(i + 1, len(docs)):
                pairs.add((docs[i], docs[j]))
    return sorted(pairs)


def _jaccard(set1: set, set2: set) -> float:
    """Exact Jaccard similarity between two sets (plan §4.2, §6.2 step 5).

    Returns 0.0 when either set is empty (two empty or short-document
    shingle sets are not treated as duplicates of each other). The
    acceptance rule at the audit threshold is inclusive:
    ``jaccard >= DUPLICATE_JACCARD_THRESHOLD``.
    """
    if not set1 and not set2:
        return 0.0
    if not set1 or not set2:
        return 0.0
    intersection = len(set1 & set2)
    union = len(set1 | set2)
    return intersection / union


def _union_find_parent(parent: list[int], x: int) -> int:
    """Find with path compression for union-find."""
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def _union_find_union(parent: list[int], rank: list[int], x: int, y: int) -> None:
    """Union by rank for union-find."""
    rx = _union_find_parent(parent, x)
    ry = _union_find_parent(parent, y)
    if rx == ry:
        return
    if rank[rx] < rank[ry]:
        parent[rx] = ry
    elif rank[rx] > rank[ry]:
        parent[ry] = rx
    else:
        parent[ry] = rx
        rank[rx] += 1


def _clusters_from_pairs(
    pairs: list[tuple[int, int]], n_docs: int
) -> list[list[int]]:
    """Connected components of the verified-pair graph (plan §4.2, §6.2).

    Union-find over the accepted pairs; singleton components are
    dropped. Members are sorted ascending and clusters are ordered by
    their smallest member (plan §6.2 determinism convention: cluster
    ids derive from the smallest member row index).

    Args:
        pairs: Verified ``(i, j)`` pairs (positional indices).
        n_docs: Number of documents in the graph's universe.

    Returns:
        List of clusters, each an ascending list of positional indices,
        ordered by smallest member.
    """
    parent = list(range(n_docs))
    rank = [0] * n_docs
    for i, j in pairs:
        _union_find_union(parent, rank, i, j)
    groups: dict[int, list[int]] = {}
    for i in range(n_docs):
        root = _union_find_parent(parent, i)
        if root in groups:
            groups[root].append(i)
        else:
            groups[root] = [i]
    clusters = [sorted(members) for members in groups.values() if len(members) > 1]
    clusters.sort(key=lambda members: members[0])
    return clusters


def _exact_duplicate_groups(cleaned: list[str]) -> list[list[int]]:
    """Independent exact-duplicate pass (R1, plan §5.4/§6.1).

    Groups reviews whose cleaned text is byte-identical:

    1. SHA-256 over each cleaned string encoded as UTF-8.
    2. Groups are assembled in a deterministic (insertion-ordered)
       hash map keyed by digest.
    3. Membership is confirmed to represent byte-identical cleaned
       strings: within each digest group the cleaned strings are
       compared and a (cryptographically improbable) digest collision
       is split by text rather than reported as a duplicate.

    There is no minimum review length: identical short reviews and
    identical empty cleaned strings are exact duplicates. This pass
    shares nothing with the MinHash/LSH near-duplicate stage — it runs
    first and would produce the same output if the near stage were
    removed entirely.

    Args:
        cleaned: Cleaned review strings, in row order.

    Returns:
        Groups of size >= 2, each an ascending list of positional row
        indices, ordered by first member (deterministic).
    """
    groups_by_digest: dict[bytes, list[int]] = {}
    for index, text in enumerate(cleaned):
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        members = groups_by_digest.get(digest)
        if members is None:
            groups_by_digest[digest] = [index]
        else:
            members.append(index)

    result: list[list[int]] = []
    for members in groups_by_digest.values():
        if len(members) < 2:
            continue
        # Confirm byte-identical membership (R1 step 4).
        by_text: dict[str, list[int]] = {}
        for member in members:
            text = cleaned[member]
            if text in by_text:
                by_text[text].append(member)
            else:
                by_text[text] = [member]
        for text_members in by_text.values():
            if len(text_members) >= 2:
                result.append(sorted(text_members))
    result.sort(key=lambda members: members[0])
    return result


def _audit_labels_for(
    row_indices: list[int], label_list: list[str]
) -> list[str]:
    """Labels aligned with row indices (``labels[k]`` is the label of
    the review at positional index ``row_indices[k]``)."""
    return [label_list[i] for i in row_indices]


def duplicate_audit_train(df: pd.DataFrame) -> dict:
    """Within-training-split duplicate audit (plan §4.2, §5.4-5.5, §6).

    Two independent analyses over the supplied training DataFrame:

    * **Exact duplicates** — identical ``clean_text()`` output,
      detected by an independent SHA-256 grouping pass with no minimum
      review length (R1).
    * **Near duplicates** — 5-gram MinHash/LSH candidate pairs verified
      by exact Jaccard >= 0.8 over hashed shingle sets. Every
      exact-group member is strictly excluded from this stage, so the
      exact and near reports are disjoint (R3). Documents with fewer
      than ``DUPLICATE_SHINGLE_SIZE`` tokens are excluded from the near
      stage and counted in ``short_document_exclusion_count`` (R6).

    The input DataFrame is never modified (RSK-06: findings are
    reported, never acted upon). No rows are dropped, filtered or
    relabelled by this audit.

    Args:
        df: DataFrame with ``review`` (text) and ``label`` columns.
            Label values must be the approved sentiment labels
            (``CLASS_LABELS``); anything else fails fast. Extra columns
            are ignored. ``row_indices`` in the output are zero-based
            positional indices into this DataFrame (``df.iloc`` row
            positions), NOT ``df.index`` labels; ``labels[k]`` is the
            label of the review at ``row_indices[k]``.

    Returns:
        Dict with the approved plan §4.2 contract::

            {"exact": DataFrame, "near": DataFrame, "summary": dict}

        ``exact`` columns (ordered):
            ``group_id`` (int, assigned by first member row),
            ``size``, ``row_indices`` (list of ints),
            ``labels`` (list, aligned with ``row_indices``),
            ``cross_label`` (bool — group contains both approved
            sentiment labels).

        ``near`` columns (ordered):
            ``cluster_id`` (int, ordered by smallest member row),
            ``size``, ``row_indices``, ``labels``, ``cross_label``,
            ``min_jaccard`` (float), ``mean_jaccard`` (float). Cluster
            statistics are computed over ALL within-cluster member
            pairs — including transitive pairs that were never accepted
            as verified edges — because a connected component is not
            necessarily a clique (R3).

        ``summary`` exposes: ``total_reviews``,
        ``exact_duplicate_group_count``, ``exact_duplicated_row_count``
        (``sum(size - 1)`` over exact groups),
        ``cross_label_exact_group_count``, ``near_cluster_count``,
        ``near_cluster_member_row_count``,
        ``cross_label_near_cluster_count``,
        ``short_document_exclusion_count``,
        ``near_analysis_document_count``, ``lsh_candidate_pair_count``
        (LSH bucket collisions — never detected duplicates),
        ``jaccard_verified_pair_count``, ``configuration`` (echoed
        constants), ``timings`` (per-stage seconds, see below) and
        ``row_index_semantics`` (the positional-index contract).

        ``timings`` measures each stage in seconds: ``cleaning``,
        ``exact_pass``, ``shingling`` (tokenization, 5-gram
        construction, per-document set assembly),
        ``shingle_hashing`` (blake2b plus cache lookups),
        ``minhash_signatures``, ``lsh_banding``,
        ``jaccard_verification``, ``clustering_statistics`` and
        ``total``.

    Raises:
        TypeError: If ``df`` is not a pandas DataFrame.
        ValueError: If a required column is missing, a label value is
            outside the approved set (only actual ``str`` values
            contained in ``CLASS_LABELS`` are accepted — ``pd.NA``,
            ``None``, ``np.nan``, integers, booleans, unknown strings
            and other types are all rejected descriptively, R8), or the
            duplicate-audit configuration dimensions are inconsistent
            (``DUPLICATE_LSH_BANDS * DUPLICATE_LSH_ROWS_PER_BAND !=
            DUPLICATE_MINHASH_PERMUTATIONS``) — raised before any
            document is processed (R6). An EMPTY DataFrame with valid
            columns is a valid audit input and returns empty results.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            f"duplicate_audit_train expects a pandas DataFrame, got {type(df).__name__}"
        )
    _validate_duplicate_config()

    missing = [c for c in ("review", "label") if c not in df.columns]
    if missing:
        raise ValueError(
            "duplicate_audit_train requires DataFrame column(s) "
            f"{missing}; the audit reports member labels and "
            "cross_label flags, so label information is never omitted "
            "silently (review fixes R2)."
        )

    label_list = df["label"].tolist()
    # R8: null-safe, type-explicit label validation. Only actual ``str``
    # values contained in ``CLASS_LABELS`` are accepted. The membership
    # test runs only after the ``isinstance`` type guard, so pandas/NumPy
    # null sentinels (``pd.NA``, ``None``, ``np.nan``) — whose ``==``
    # comparisons evaluate to ambiguous NA booleans — plus integers,
    # booleans and any other unexpected type are reported as invalid
    # labels via a descriptive ``ValueError`` instead of crashing with
    # ``TypeError: boolean value of NA is ambiguous``. Values are
    # inspected one at a time (never ``set(label_list)``) so unhashable
    # label values cannot break the validation itself; deduplication of
    # the reported offenders keys on ``repr()`` strings, which are
    # always hashable.
    invalid_reprs: list[str] = []
    seen_invalid: set[str] = set()
    for value in label_list:
        if isinstance(value, str) and value in CLASS_LABELS:
            continue
        token = repr(value)
        if token not in seen_invalid:
            seen_invalid.add(token)
            invalid_reprs.append(token)
    if invalid_reprs:
        invalid_reprs.sort()
        raise ValueError(
            "duplicate_audit_train received label value(s) outside the "
            f"approved CLASS_LABELS {list(CLASS_LABELS)}: "
            f"{', '.join(invalid_reprs)}. Only actual string values from "
            "the two approved sentiment labels are accepted (null "
            "sentinels and non-string types are invalid labels)."
        )

    timings: dict[str, float] = {}
    t_total = time.perf_counter()

    n = len(df)
    review_texts = df["review"].tolist()

    # ---------------- Stage 1: cleaning (all reviews, once) -----------
    t_stage = time.perf_counter()
    cleaner = TextCleaner()
    cleaned = cleaner.transform(review_texts)
    timings["cleaning"] = time.perf_counter() - t_stage

    # ------------- Stage 2: exact duplicates (independent) -------------
    t_stage = time.perf_counter()
    exact_groups = _exact_duplicate_groups(cleaned)
    exact_member_positions: set[int] = set()
    for group in exact_groups:
        exact_member_positions.update(group)
    timings["exact_pass"] = time.perf_counter() - t_stage

    # ---------------- Stage 3: tokenization + shingling -----------------
    t_stage = time.perf_counter()
    token_lists = [_tokenize(text) for text in cleaned]
    short_mask = [len(tokens) < DUPLICATE_SHINGLE_SIZE for tokens in token_lists]
    short_document_exclusion_count = sum(short_mask)
    # Strict exclusion (R3): near analysis sees only rows that are
    # neither exact-group members nor short documents.
    pool_positions = [
        position
        for position in range(n)
        if position not in exact_member_positions and not short_mask[position]
    ]
    m = len(pool_positions)
    # Compact storage: per-document unique shingle-hash arrays only.
    # Python sets are built lazily during verification for the (few)
    # documents that actually appear in candidate pairs or clusters —
    # this keeps peak memory well inside the plan §9 budget while
    # verification still computes exact Jaccard over full shingle-hash
    # sets (plan §6.2 step 5).
    doc_unique_hashes: list[np.ndarray] = [
        np.empty(0, dtype=np.int64) for _ in range(m)
    ]
    timings["shingling"] = 0.0
    timings["shingle_hashing"] = 0.0
    if m:
        # Token lists are consumed (freed) as each document is shingled;
        # rows outside the near-analysis pool are released immediately.
        for position in range(n):
            if position in exact_member_positions or short_mask[position]:
                token_lists[position] = None
        for c0 in range(0, m, _SHINGLE_CACHE_CHUNK_DOCS):
            c1 = min(m, c0 + _SHINGLE_CACHE_CHUNK_DOCS)
            # Bounded-memory cache: each unique shingle in this chunk is
            # hashed once (blake2b) and the hashed value is reused
            # wherever the same shingle occurs (R5.3).
            cache: dict[str, int] = {}
            t_chunk = time.perf_counter()
            gram_lists: list[list[str]] = []
            for local in range(c0, c1):
                position = pool_positions[local]
                tokens = token_lists[position]
                token_lists[position] = None  # consume/free
                count = len(tokens) - DUPLICATE_SHINGLE_SIZE + 1
                if count <= 0:
                    gram_lists.append([])
                    continue
                size = DUPLICATE_SHINGLE_SIZE
                gram_lists.append(
                    [" ".join(tokens[i : i + size]) for i in range(count)]
                )
            timings["shingling"] += time.perf_counter() - t_chunk

            t_chunk = time.perf_counter()
            for offset, grams in enumerate(gram_lists):
                local = c0 + offset
                if not grams:
                    continue
                hashes = []
                for gram in grams:
                    value = cache.get(gram)
                    if value is None:
                        value = _hash_shingle(gram)
                        cache[gram] = value
                    hashes.append(value)
                doc_unique_hashes[local] = np.unique(
                    np.array(hashes, dtype=np.uint64)
                )
            timings["shingle_hashing"] += time.perf_counter() - t_chunk
            del cache, gram_lists

    # ------------------ Stage 4: MinHash signatures ---------------------
    t_stage = time.perf_counter()
    a, b = _permutation_parameters(DUPLICATE_MINHASH_PERMUTATIONS, DUPLICATE_HASH_SEED)
    flat_hashes = (
        np.concatenate(doc_unique_hashes)
        if m
        else np.empty(0, dtype=np.uint64)
    )
    # Reduce each shingle hash once; the split values are reused by
    # every permutation (R5.2/R5.3).
    flat_reduced = (flat_hashes % np.uint64(_DUPLICATE_PRIME)).astype(np.int64)
    del flat_hashes
    starts = np.zeros(m, dtype=np.int64)
    if m:
        counts = [int(doc_unique_hashes[i].size) for i in range(m)]
        starts[1:] = np.cumsum(counts)[:-1]
    signatures = _batch_minhash_signatures(flat_reduced, starts, a, b)
    if m and signatures.shape[1] != DUPLICATE_MINHASH_PERMUTATIONS:
        raise ValueError(
            "Computed signature width "
            f"{signatures.shape[1]} does not equal DUPLICATE_MINHASH_PERMUTATIONS "
            f"({DUPLICATE_MINHASH_PERMUTATIONS}); refusing to band."
        )
    # Release the concatenated shingle value array before banding: the
    # per-document unique-hash arrays remain for lazy Jaccard sets.
    del flat_reduced
    timings["minhash_signatures"] = time.perf_counter() - t_stage

    # ---------------- Stage 5: LSH banding + candidates -----------------
    t_stage = time.perf_counter()
    candidate_pairs = _candidate_pairs(
        signatures, DUPLICATE_LSH_BANDS, DUPLICATE_LSH_ROWS_PER_BAND
    )
    timings["lsh_banding"] = time.perf_counter() - t_stage

    # --------------- Stage 6: exact Jaccard verification ----------------
    t_stage = time.perf_counter()
    threshold = DUPLICATE_JACCARD_THRESHOLD
    accepted_pairs: list[tuple[int, int]] = []
    jaccard_cache: dict[tuple[int, int], float] = {}
    # Lazy shingle-set construction: only documents that actually reach
    # verification (or cluster statistics) get a Python set — on the
    # real corpus this is a handful of documents, not all 25,000.
    set_cache: dict[int, set[int]] = {}

    def _doc_set(local_index: int) -> set[int]:
        cached = set_cache.get(local_index)
        if cached is None:
            cached = set(doc_unique_hashes[local_index].tolist())
            set_cache[local_index] = cached
        return cached

    for i, j in candidate_pairs:
        similarity = _jaccard(_doc_set(i), _doc_set(j))
        if similarity >= threshold:
            accepted_pairs.append((i, j))
            jaccard_cache[(i, j)] = similarity
    timings["jaccard_verification"] = time.perf_counter() - t_stage

    # -------------- Stage 7: clustering + statistics (R3) --------------
    t_stage = time.perf_counter()
    local_clusters = _clusters_from_pairs(accepted_pairs, m)

    near_rows: list[dict] = []
    cross_label_near_count = 0
    for local_members in local_clusters:
        row_members = [pool_positions[local] for local in local_members]
        member_labels = _audit_labels_for(row_members, label_list)
        cross = (
            POSITIVE_LABEL in member_labels and NEGATIVE_LABEL in member_labels
        )
        # Statistics over ALL within-cluster member pairs, including
        # transitive pairs that were not verified edges (R3).
        values: list[float] = []
        for x in range(len(local_members)):
            for y in range(x + 1, len(local_members)):
                key = (local_members[x], local_members[y])
                similarity = jaccard_cache.get(key)
                if similarity is None:
                    similarity = _jaccard(_doc_set(key[0]), _doc_set(key[1]))
                values.append(similarity)
        near_rows.append({
            "cluster_id": len(near_rows),
            "size": len(row_members),
            "row_indices": row_members,
            "labels": member_labels,
            "cross_label": cross,
            "min_jaccard": min(values),
            "mean_jaccard": sum(values) / len(values),
        })
        if cross:
            cross_label_near_count += 1
    near_cluster_member_rows = sum(row["size"] for row in near_rows)
    timings["clustering_statistics"] = time.perf_counter() - t_stage

    timings["total"] = time.perf_counter() - t_total

    # -------------------------- Assemble output -------------------------
    exact_rows = []
    cross_label_exact_count = 0
    for group_id, members in enumerate(exact_groups):
        member_labels = _audit_labels_for(members, label_list)
        cross = (
            POSITIVE_LABEL in member_labels and NEGATIVE_LABEL in member_labels
        )
        if cross:
            cross_label_exact_count += 1
        exact_rows.append({
            "group_id": group_id,
            "size": len(members),
            "row_indices": members,
            "labels": member_labels,
            "cross_label": cross,
        })

    if exact_rows:
        exact_df = pd.DataFrame(exact_rows)
    else:
        exact_df = pd.DataFrame({
            "group_id": pd.Series([], dtype="int64"),
            "size": pd.Series([], dtype="int64"),
            "row_indices": pd.Series([], dtype=object),
            "labels": pd.Series([], dtype=object),
            "cross_label": pd.Series([], dtype=bool),
        })

    if near_rows:
        near_df = pd.DataFrame(near_rows)
    else:
        near_df = pd.DataFrame({
            "cluster_id": pd.Series([], dtype="int64"),
            "size": pd.Series([], dtype="int64"),
            "row_indices": pd.Series([], dtype=object),
            "labels": pd.Series([], dtype=object),
            "cross_label": pd.Series([], dtype=bool),
            "min_jaccard": pd.Series([], dtype="float64"),
            "mean_jaccard": pd.Series([], dtype="float64"),
        })

    summary = {
        "total_reviews": n,
        "exact_duplicate_group_count": len(exact_groups),
        "exact_duplicated_row_count": sum(
            len(members) - 1 for members in exact_groups
        ),
        "cross_label_exact_group_count": cross_label_exact_count,
        "near_cluster_count": len(near_rows),
        "near_cluster_member_row_count": near_cluster_member_rows,
        "cross_label_near_cluster_count": cross_label_near_count,
        "short_document_exclusion_count": short_document_exclusion_count,
        "near_analysis_document_count": m,
        "lsh_candidate_pair_count": len(candidate_pairs),
        "jaccard_verified_pair_count": len(accepted_pairs),
        "configuration": {
            "shingle_size": DUPLICATE_SHINGLE_SIZE,
            "minhash_permutations": DUPLICATE_MINHASH_PERMUTATIONS,
            "lsh_bands": DUPLICATE_LSH_BANDS,
            "lsh_rows_per_band": DUPLICATE_LSH_ROWS_PER_BAND,
            "jaccard_threshold": DUPLICATE_JACCARD_THRESHOLD,
            "hash_seed": DUPLICATE_HASH_SEED,
            "prime_modulus": _DUPLICATE_PRIME,
        },
        "timings": {key: timings[key] for key in sorted(timings)},
        "row_index_semantics": (
            "zero-based positional row index into the input DataFrame "
            "(df.iloc position), not the df.index label; labels[k] is "
            "the label of the review at row_indices[k]"
        ),
    }

    return {"exact": exact_df, "near": near_df, "summary": summary}

# ======================================================================
# Phase 3 T5 — Plotting and orchestration (matplotlib only)
# ======================================================================
#
# MATPLOTLIB BACKEND POLICY: this module deliberately does NOT call
# the Matplotlib backend-switching API at import time. Importing
# ``src.eda`` must
# not change the application-wide Matplotlib backend. Selecting a
# headless backend is the responsibility of the entry point (the
# future CLI script or the test harness), which configures the
# backend BEFORE importing any plotting functionality.
#
# Figure contract (approved Phase 3 plan §7.1): every figure is a
# distinct, self-contained analysis. Word-count and character-count
# histograms are SEPARATE figures (fig_02, fig_03); n-gram charts
# always show BOTH classes (negative and positive panels); raw and
# stopword-filtered n-gram charts are computed and plotted as
# genuinely different analyses (fig_05/fig_07 raw, fig_06/fig_08
# filtered); fig_09 shows per-review raw-vs-cleaned character-count
# distributions with the mean reduction, not aggregate totals.

import json
import os
import platform
import re
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from src.config import (
    EDA_CLASS_COLORS,
    EDA_FIGURE_DPI,
    EDA_TOP_K_TERMS,
    EXPECTED_FILE_COUNTS,
    FIGURES_DIR,
)

# ----------------------------------------------------------------------
# Figure size constants (inches)
# ----------------------------------------------------------------------
_FIG_SIZE_SINGLE = (8, 4.5)
_FIG_SIZE_DUAL = (10, 4.5)

# Neutral (non-class) palette for figures that do not encode classes:
# raw-vs-cleaned and duplicate-audit panels must not borrow the
# positive/negative class colours, which would imply a class reading.
_RAW_SERIES_COLOR = "#999999"        # raw text series (fig_09)
_CLEANED_SERIES_COLOR = "#55A868"    # cleaned text series (fig_09)
_EXACT_AUDIT_COLOR = "#8172B2"       # exact-duplicate panel (fig_10)
_NEAR_AUDIT_COLOR = "#CCB974"        # near-duplicate panel (fig_10)

# Unsafe filename characters: path separators, parent references, etc.
_UNSAFE_NAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def _validate_figure_name(name: str) -> None:
    """Reject filenames containing path separators or traversal."""
    if not name or not name.strip():
        raise ValueError("Figure name must not be empty")
    if name != name.strip():
        raise ValueError("Figure name must not have leading or trailing whitespace")
    if "/" in name or "\\" in name:
        raise ValueError(
            f"Figure name must not contain path separators: {name!r}"
        )
    if ".." in name:
        raise ValueError(
            f"Figure name must not contain '..': {name!r}"
        )
    if _UNSAFE_NAME_RE.search(name):
        raise ValueError(
            f"Figure name contains unsafe characters: {name!r}"
        )


def save_fig(
    fig: Figure,
    name: str,
    *,
    output_dir: Path | None = None,
) -> Path:
    """Save a matplotlib Figure as a PNG file.

    The figure is closed reliably — including when ``savefig`` raises
    an error — so no figure leaks into later plots.

    Args:
        fig: Matplotlib Figure instance.
        name: Output filename (a bare filename ending in ``.png``; the
            extension is appended when missing). Path separators,
            ``..`` traversal, empty names and unsafe characters raise
            ``ValueError`` before anything is written.
        output_dir: Destination directory, created when missing.
            Defaults to ``FIGURES_DIR``.

    Returns:
        The :class:`~pathlib.Path` of the saved file.

    Raises:
        ValueError: If the filename is unsafe.
    """
    _validate_figure_name(name)
    if not name.lower().endswith(".png"):
        name = name + ".png"

    target_dir = output_dir if output_dir is not None else FIGURES_DIR
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    target_path = target_dir / name
    try:
        fig.savefig(target_path, dpi=EDA_FIGURE_DPI, bbox_inches="tight")
    finally:
        plt.close(fig)

    return target_path


# ======================================================================
# Plotting functions (each returns a matplotlib Figure)
# ======================================================================


def _empty_panel(ax, message: str) -> None:
    """Render a self-contained empty-state message on one panel."""
    ax.text(
        0.5, 0.5, message,
        transform=ax.transAxes, ha="center", va="center",
        fontsize=11, color="#666666",
    )
    ax.set_axis_off()


def plot_class_balance(balance_df: pd.DataFrame) -> Figure:
    """Bar chart of positive vs negative review counts (fig_01).

    Args:
        balance_df: Output of :func:`class_balance` (columns
            ``label``, ``count``, ``proportion``).

    Returns:
        Matplotlib Figure (single panel).
    """
    fig, ax = plt.subplots(figsize=_FIG_SIZE_SINGLE)
    if balance_df.empty:
        _empty_panel(ax, "No data available.")
        fig.tight_layout()
        return fig

    labels = [str(l) for l in balance_df["label"]]
    counts = [int(c) for c in balance_df["count"]]
    colors = [EDA_CLASS_COLORS.get(l, "#888888") for l in labels]
    bars = ax.bar(labels, counts, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_xlabel("Sentiment class")
    ax.set_ylabel("Review count")
    ax.set_title("Class Balance — Positive vs Negative Reviews")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)
    for bar, count in zip(bars, counts):
        height = bar.get_height()
        ax.annotate(
            f"{count:,}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.tight_layout()
    return fig


def _deterministic_bins(max_value: int, width: int) -> np.ndarray:
    """Deterministic histogram bin edges covering ``[0, max_value]``.

    Bin width is fixed per metric (5 words / 50 characters); at least
    two edges are always produced so empty corpora still render.
    """
    max_edge = max(int(max_value) + 2 * width, 2 * width)
    return np.arange(0, max_edge, width)


def plot_length_hist(length_df: pd.DataFrame, *, metric: str = "words") -> Figure:
    """Class-normalised histogram of ONE cleaned length metric.

    ``metric="words"`` produces the cleaned word-count distribution
    (fig_02); ``metric="chars"`` produces the cleaned character-count
    distribution (fig_03). They are separate, single-panel figures
    representing different measurements — never the same dual-panel
    output saved twice.

    Each class is normalised to its own review count (share of class
    reviews), so overlaying classes of different sizes does not
    misrepresent their shapes.

    Args:
        length_df: Output of :func:`length_distributions`.
        metric: ``"words"`` or ``"chars"``.

    Returns:
        Matplotlib Figure (single panel).

    Raises:
        ValueError: If ``metric`` is not ``"words"`` or ``"chars"``.
    """
    if metric not in ("words", "chars"):
        raise ValueError(
            f"metric must be 'words' or 'chars', got {metric!r}"
        )

    fig, ax = plt.subplots(figsize=_FIG_SIZE_SINGLE)
    if length_df.empty:
        _empty_panel(ax, "No data available.")
        fig.tight_layout()
        return fig

    if metric == "words":
        column = "word_count_clean"
        xlabel = "Cleaned words per review"
        title = "Cleaned Word-Count Distribution by Class"
        bin_width = 5
    else:
        column = "char_count_clean"
        xlabel = "Cleaned characters per review"
        title = "Cleaned Character-Count Distribution by Class"
        bin_width = 50

    max_value = 0
    for label in CLASS_LABELS:
        values = length_df.loc[length_df["label"] == label, column]
        if len(values):
            max_value = max(max_value, int(values.max()))
    bins = _deterministic_bins(max_value, bin_width)

    for label in CLASS_LABELS:
        values = length_df.loc[length_df["label"] == label, column]
        count = len(values)
        if count == 0:
            continue
        ax.hist(
            values,
            bins=bins,
            weights=np.full(count, 1.0 / count),
            alpha=0.6,
            label=f"{label.title()} (n={count:,})",
            color=EDA_CLASS_COLORS[label],
            edgecolor="black",
            linewidth=0.3,
        )

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Share of class reviews")
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def plot_length_box(length_df: pd.DataFrame) -> Figure:
    """Box plot of cleaned word counts by class (fig_04).

    Handles an empty DataFrame and a DataFrame with only one class
    present by plotting the classes that exist.

    Args:
        length_df: Output of :func:`length_distributions`.

    Returns:
        Matplotlib Figure (single panel).
    """
    fig, ax = plt.subplots(figsize=_FIG_SIZE_SINGLE)

    data = []
    labels = []
    colors = []
    for label in CLASS_LABELS:
        values = length_df.loc[
            length_df["label"] == label, "word_count_clean"
        ]
        if len(values) == 0:
            continue
        data.append(values)
        labels.append(label)
        colors.append(EDA_CLASS_COLORS[label])

    if not data:
        _empty_panel(ax, "No data available.")
        fig.tight_layout()
        return fig

    bp = ax.boxplot(
        data, tick_labels=labels, patch_artist=True, showfliers=True
    )
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    for median in bp["medians"]:
        median.set_color("black")
        median.set_linewidth(1.5)

    ax.set_xlabel("Sentiment class")
    ax.set_ylabel("Cleaned words per review")
    ax.set_title("Cleaned Word Count by Class (Box Plot)")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def plot_top_ngrams(
    ngram_frames: dict[str, pd.DataFrame],
    *,
    ngram_kind: str = "unigram",
    variant: str = "raw",
) -> Figure:
    """Horizontal bar chart of top n-grams for BOTH classes.

    Two side-by-side panels — negative and positive — each showing
    that class's top-k n-grams. The figure is one analysis: either the
    raw-frequency view or the NLTK-stopword-filtered (display-only)
    view of the SAME class pair, computed separately by the caller.

    Args:
        ngram_frames: Mapping of subset label ('negative' /
            'positive') to that subset's :func:`top_ngrams` output
            (columns ``term``, ``count``, ``subset``, ``n``). A
            missing or empty frame renders an explicit zero-state
            panel for that class.
        ngram_kind: ``"unigram"`` or ``"bigram"`` (figure titles).
        variant: ``"raw"`` or ``"filtered"`` (figure titles).

    Returns:
        Matplotlib Figure (two panels: negative, positive).

    Raises:
        ValueError: If ``ngram_kind`` or ``variant`` is not one of
            the approved values.
    """
    if ngram_kind not in ("unigram", "bigram"):
        raise ValueError(
            f"ngram_kind must be 'unigram' or 'bigram', got {ngram_kind!r}"
        )
    if variant not in ("raw", "filtered"):
        raise ValueError(
            f"variant must be 'raw' or 'filtered', got {variant!r}"
        )

    variant_note = (
        "Raw Frequencies" if variant == "raw" else
        "NLTK-Filtered (Display-Only)"
    )
    fig, axes = plt.subplots(1, 2, figsize=_FIG_SIZE_DUAL)

    for ax, subset in zip(axes, CLASS_LABELS):
        frame = ngram_frames.get(subset)
        if frame is None or frame.empty:
            ax.set_title(f"Top {ngram_kind.title()}s ({variant}) — {subset.title()}")
            _empty_panel(ax, f"No {ngram_kind}s available for this class.")
            continue

        # Highest count at the top of the horizontal bars; ties are
        # ordered deterministically (count ascending, term descending
        # so the alphabetically-first term sits highest).
        plot_df = frame.sort_values(
            ["count", "term"], ascending=[True, False]
        )
        terms = list(plot_df["term"])
        counts = [int(c) for c in plot_df["count"]]
        color = EDA_CLASS_COLORS[subset]

        bars = ax.barh(
            terms, counts, color=color, edgecolor="black", linewidth=0.3
        )
        ax.set_xlabel("Frequency (count)")
        ax.set_title(f"Top {ngram_kind.title()}s ({variant}) — {subset.title()}")
        ax.grid(axis="x", alpha=0.3, linestyle="--")
        ax.set_axisbelow(True)

        for bar, count in zip(bars, counts):
            width = bar.get_width()
            ax.annotate(
                f"{count:,}",
                xy=(width, bar.get_y() + bar.get_height() / 2),
                xytext=(3, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=8,
            )

    fig.suptitle(
        f"Top {ngram_kind.title()}s by Class — {variant_note}",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def plot_cleaning_effect(length_df: pd.DataFrame) -> Figure:
    """Per-review raw vs cleaned character-count distributions (fig_09).

    Overlays the raw and cleaned per-review character-count
    distributions (each normalised to the review count) and annotates
    the mean per-review character reduction. This is a per-review
    distribution view — NOT aggregate total character counts.

    Args:
        length_df: Output of :func:`length_distributions` (per-review
            ``char_count_raw`` / ``char_count_clean`` columns).

    Returns:
        Matplotlib Figure (single panel).
    """
    fig, ax = plt.subplots(figsize=_FIG_SIZE_SINGLE)
    if length_df.empty:
        _empty_panel(ax, "No data available.")
        fig.tight_layout()
        return fig

    raw = length_df["char_count_raw"]
    cleaned = length_df["char_count_clean"]
    count = len(length_df)
    mean_raw = float(raw.mean()) if count else 0.0
    mean_cleaned = float(cleaned.mean()) if count else 0.0

    max_value = 0
    if count:
        max_value = max(int(raw.max()), int(cleaned.max()))
    bins = _deterministic_bins(max_value, 50)

    ax.hist(
        raw,
        bins=bins,
        weights=np.full(count, 1.0 / count) if count else None,
        alpha=0.6,
        label=f"Raw (mean {mean_raw:,.0f} chars)",
        color=_RAW_SERIES_COLOR,
        edgecolor="black",
        linewidth=0.3,
    )
    ax.hist(
        cleaned,
        bins=bins,
        weights=np.full(count, 1.0 / count) if count else None,
        alpha=0.6,
        label=f"Cleaned (mean {mean_cleaned:,.0f} chars)",
        color=_CLEANED_SERIES_COLOR,
        edgecolor="black",
        linewidth=0.3,
    )

    reduction = mean_raw - mean_cleaned
    pct = (reduction / mean_raw * 100.0) if mean_raw > 0 else 0.0
    ax.annotate(
        f"Mean reduction: {reduction:,.0f} chars per review ({pct:.1f}%)",
        xy=(0.5, 0.95),
        xycoords="axes fraction",
        ha="center",
        va="top",
        fontsize=9,
        color="#444444",
    )

    ax.set_xlabel("Characters per review")
    ax.set_ylabel("Share of reviews")
    ax.set_title("Per-Review Raw vs Cleaned Character-Count Distributions")
    ax.legend()
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def plot_duplicate_audit(audit_result: dict) -> Figure:
    """Exact and near-duplicate size distributions (fig_10).

    Panel 1: histogram of exact-duplicate GROUP SIZES (x: group size,
    y: number of groups). Panel 2: histogram of near-duplicate
    CLUSTER SIZES. Explicit zero-state annotations are shown when no
    groups or clusters exist. Neutral colours are used: these panels
    do not encode sentiment classes.

    Args:
        audit_result: Output of :func:`duplicate_audit_train`
            (dict with ``exact``, ``near`` DataFrames).

    Returns:
        Matplotlib Figure (two panels).
    """
    fig, axes = plt.subplots(1, 2, figsize=_FIG_SIZE_DUAL)

    exact_df = audit_result["exact"]
    near_df = audit_result["near"]

    def _size_distribution_panel(ax, frame, color, singular):
        if frame is None or frame.empty:
            ax.set_title(f"{singular} — Zero State")
            _empty_panel(ax, f"No {singular.lower()}s found.")
            return
        size_counts: dict[int, int] = {}
        for size in frame["size"]:
            size = int(size)
            size_counts[size] = size_counts.get(size, 0) + 1
        sizes = sorted(size_counts)
        ax.bar(
            [str(s) for s in sizes],
            [size_counts[s] for s in sizes],
            color=color,
            edgecolor="black",
            linewidth=0.3,
        )
        ax.set_xlabel(f"{singular} size (reviews)")
        ax.set_ylabel(f"Number of {singular.lower()}s")
        ax.set_title(f"{singular} Size Distribution")
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        ax.set_axisbelow(True)

    _size_distribution_panel(
        axes[0], exact_df, _EXACT_AUDIT_COLOR, "Exact Duplicate Group"
    )
    _size_distribution_panel(
        axes[1], near_df, _NEAR_AUDIT_COLOR, "Near-Duplicate Cluster"
    )

    fig.tight_layout()
    return fig


def plot_rating_distribution(rating_df: pd.DataFrame) -> Figure:
    """Rating histogram by class (fig_11; ratings 1-10).

    Args:
        rating_df: Output of :func:`rating_distribution` (columns
            ``rating``, ``label``, ``count``).

    Returns:
        Matplotlib Figure (single panel).
    """
    fig, ax = plt.subplots(figsize=_FIG_SIZE_SINGLE)

    if rating_df is None or rating_df.empty:
        _empty_panel(ax, "No rating data available.")
        fig.tight_layout()
        return fig

    ratings = range(1, 11)
    neg_counts = []
    pos_counts = []
    for r in ratings:
        row_neg = rating_df[
            (rating_df["rating"] == r) & (rating_df["label"] == NEGATIVE_LABEL)
        ]
        row_pos = rating_df[
            (rating_df["rating"] == r) & (rating_df["label"] == POSITIVE_LABEL)
        ]
        neg_counts.append(int(row_neg["count"].iloc[0]) if len(row_neg) else 0)
        pos_counts.append(int(row_pos["count"].iloc[0]) if len(row_pos) else 0)

    x = list(ratings)
    width = 0.35
    ax.bar(
        [i - width / 2 for i in x], neg_counts, width,
        label="Negative", color=EDA_CLASS_COLORS[NEGATIVE_LABEL],
        edgecolor="black", linewidth=0.3
    )
    ax.bar(
        [i + width / 2 for i in x], pos_counts, width,
        label="Positive", color=EDA_CLASS_COLORS[POSITIVE_LABEL],
        edgecolor="black", linewidth=0.3
    )

    ax.set_xlabel("Rating (1-10)")
    ax.set_ylabel("Review count")
    ax.set_title("Rating Distribution by Class")
    ax.set_xticks(list(ratings))
    ax.legend()
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)

    fig.tight_layout()
    return fig


# ======================================================================
# Report and JSON helpers
# ======================================================================


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Convert a DataFrame to a markdown table without external deps.

    Replaces ``DataFrame.to_markdown()`` which requires the optional
    ``tabulate`` package (not a pinned dependency).
    """
    if df is None or df.empty:
        return "*(no data)*"
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    separator = "| " + " | ".join("---" for _ in cols) + " |"
    rows = []
    for _, row in df.iterrows():
        cells = [str(row[c]) for c in cols]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, separator] + rows)


def _json_serializable(obj):
    """Convert NumPy/pandas scalar types to JSON-native Python types.

    NaN and Infinity (NumPy floating OR plain Python float) are
    mapped to ``None`` so that ``json.dump(..., allow_nan=False)``
    always emits standards-compliant JSON.
    """
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        if val != val:  # NaN
            return None
        if val in (float("inf"), float("-inf")):
            return None
        return val
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    if isinstance(obj, dict):
        return {str(k): _json_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_serializable(v) for v in obj]
    if isinstance(obj, bool) or isinstance(obj, int) or isinstance(obj, str) or obj is None:
        return obj
    if isinstance(obj, float):
        if obj != obj or obj in (float("inf"), float("-inf")):
            return None
        return obj
    return str(obj)


def _figure_link(saved_path: Path, report_dir: Path) -> str:
    """Markdown link target for a saved figure, relative to the report.

    The findings report links must resolve from the directory that
    CONTAINS the report — not from an assumed layout. The relative
    path is computed from the actual saved location and always uses
    forward slashes so the links work in any Markdown renderer.
    """
    try:
        relative = saved_path.relative_to(report_dir)
    except ValueError:
        relative = Path(os.path.relpath(saved_path, report_dir))
    return Path(relative).as_posix()


def _environment_info() -> dict:
    """Library and platform versions recorded in the JSON summary."""
    import pandas
    import numpy
    import sklearn

    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "pandas": pandas.__version__,
        "numpy": numpy.__version__,
        "scikit_learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
        "matplotlib_backend": matplotlib.get_backend(),
    }
    try:
        import nltk
        info["nltk"] = nltk.__version__
    except Exception:
        info["nltk"] = None
    return info


def _class_balance_check(pos_count: int, neg_count: int) -> dict:
    """Class-balance validation against the approved expected counts.

    The check compares the observed class counts with the project's
    approved expected counts in configuration (``train/pos`` and
    ``train/neg``), NOT a broad tolerance: an incorrect dataset must
    be flagged, not silently absorbed. ``pairwise_balanced`` is kept
    as a secondary, purely descriptive observation.
    """
    expected_pos = int(EXPECTED_FILE_COUNTS["train/pos"])
    expected_neg = int(EXPECTED_FILE_COUNTS["train/neg"])
    return {
        "positive_count": int(pos_count),
        "negative_count": int(neg_count),
        "expected_positive_count": expected_pos,
        "expected_negative_count": expected_neg,
        "positive_matches_expected": pos_count == expected_pos,
        "negative_matches_expected": neg_count == expected_neg,
        "matches_expected_counts": (
            pos_count == expected_pos and neg_count == expected_neg
        ),
        "pairwise_balanced": pos_count == neg_count,
    }


# The nine approved per-class review-length statistics (Phase 3 plan
# §5.2), computed for each of the four per-review metrics.
_LENGTH_STAT_KEYS = (
    "mean", "median", "std", "min", "p5", "p25", "p75", "p95", "max",
)

_LENGTH_METRICS = (
    "word_count_raw", "word_count_clean",
    "char_count_raw", "char_count_clean",
)


def _length_stats_by_class(length_df: pd.DataFrame) -> dict:
    """Per-class review-length statistics for the JSON summary and report.

    For each sentiment class and each approved metric
    (``word_count_raw``, ``word_count_clean``, ``char_count_raw``,
    ``char_count_clean``) ALL NINE statistics required by the Phase 3
    plan (§5.2) are computed from the ACTUAL per-review values in
    ``length_df`` (output of :func:`length_distributions`):
    mean, median, standard deviation, minimum, 5th percentile, 25th
    percentile, 75th percentile, 95th percentile and maximum.

    Documented conventions:

    * Standard deviation is the SAMPLE standard deviation
      (``ddof=1``, the pandas/NumPy default). A class with fewer than
      two reviews has an undefined sample standard deviation; ``std``
      is reported as ``None`` (JSON ``null``; rendered ``n/a`` in the
      report) rather than a fabricated ``0.0``.
    * Percentiles use linear interpolation (the NumPy/pandas default);
      for a single-review class every percentile equals that review's
      value.
    * A class with no reviews at all yields ``None`` for the whole
      class entry (the pre-existing convention, kept).

    Args:
        length_df: Per-review length metrics (columns ``label`` plus
            the four metric columns).

    Returns:
        Dict keyed by class label. Each value is ``None`` (empty
        class) or a dict with the review count ``"n"`` and one entry
        per metric, each containing the nine statistics.
    """
    result: dict[str, dict | None] = {}
    for label in CLASS_LABELS:
        subset = length_df[length_df["label"] == label]
        if subset.empty:
            result[label] = None
            continue
        n = len(subset)
        stats: dict = {"n": int(n)}
        for column in _LENGTH_METRICS:
            series = subset[column]
            stats[column] = {
                "mean": round(float(series.mean()), 3),
                "median": round(float(series.median()), 3),
                "std": (
                    round(float(series.std(ddof=1)), 3) if n >= 2 else None
                ),
                "min": round(float(series.min()), 3),
                "p5": round(float(series.quantile(0.05)), 3),
                "p25": round(float(series.quantile(0.25)), 3),
                "p75": round(float(series.quantile(0.75)), 3),
                "p95": round(float(series.quantile(0.95)), 3),
                "max": round(float(series.max()), 3),
            }
        result[label] = stats
    return result


def _format_length_stat(value: float | None) -> str:
    """Render one length statistic in the Markdown findings table.

    ``None`` (undefined sample std for n < 2) renders as ``n/a``;
    integral values render without a decimal tail; other values keep
    their three-decimal rounding.
    """
    if value is None:
        return "n/a"
    if float(value).is_integer():
        return f"{int(value):,}"
    return f"{value:,.3f}".rstrip("0").rstrip(".")


def _length_stats_markdown_table(stats: dict) -> str:
    """One Markdown table for one class: rows = metrics, columns = the
    nine statistics."""
    header = "| Metric | " + " | ".join(_LENGTH_STAT_KEYS) + " |"
    separator = "| " + " | ".join("---" for _ in range(len(_LENGTH_STAT_KEYS) + 1)) + " |"
    rows = []
    for metric in _LENGTH_METRICS:
        cells = [
            _format_length_stat(stats[metric][key])
            for key in _LENGTH_STAT_KEYS
        ]
        rows.append(f"| {metric} | " + " | ".join(cells) + " |")
    return "\n".join([header, separator] + rows)


# ======================================================================
# Orchestrator
# ======================================================================


def run_eda_analysis(
    df: pd.DataFrame,
    *,
    figures_dir: Path | str,
    report_path: Path | str | None = None,
    summary_path: Path | str | None = None,
    rating_df: pd.DataFrame | None = None,
    cache_sha256: str | None = None,
) -> dict:
    """Run the full Phase 3 EDA pipeline on a labelled training DataFrame.

    Computes aggregations, generates every figure via
    :func:`save_fig`, writes a Markdown findings report whose figure
    links resolve relative to the report's own directory, and writes
    a machine-readable JSON summary. The returned ``summary`` is
    exactly the dictionary serialized to disk.

    Raw and stopword-filtered n-gram analyses are computed and
    reported SEPARATELY (fig_05/fig_07 raw; fig_06/fig_08 filtered,
    the filtered pair only when NLTK stopwords are available).
    fig_02 (word counts) and fig_03 (character counts) are distinct
    single-panel figures. fig_09 shows per-review raw-vs-cleaned
    character-count distributions.

    Timing semantics: every stage is measured with
    ``time.perf_counter()``. ``total_elapsed_seconds`` is the EDA
    orchestrator elapsed time: it begins inside ``run_eda_analysis``
    (the CLI entry point has already loaded the training
    cache/DataFrame and any rating metadata before the orchestrator
    is called), covers all analysis stages plus construction of
    report sections 1-7, and is captured immediately BEFORE the final
    performance section is constructed and the findings report file
    is written — so the performance-section formatting, the report
    file write and the JSON summary serialization are all EXCLUDED
    from the total. The ``report_writing`` stage timer starts BEFORE
    report-content construction begins and stops after the report
    file write, so its measured window OVERLAPS the total; stage
    durations and the total are not independent sequential durations
    and must not be added together. The Markdown performance section
    and the JSON ``total_elapsed_seconds`` report the SAME
    measurement with the SAME boundary. The returned ``summary`` is
    exactly the dictionary serialized to disk, so the two never
    disagree.

    Args:
        df: Labelled training DataFrame with ``review`` and ``label``
            columns. Not modified by this function.
        figures_dir: Directory for saved PNG figures.
        report_path: Output path for the findings report. Defaults to
            ``reports/eda_findings.md``.
        summary_path: Output path for the JSON summary. Defaults to
            ``reports/eda_summary.json``.
        rating_df: Optional DataFrame with ``rating`` and ``label``
            columns for the rating-distribution analysis. When
            omitted, no rating figure is fabricated and the
            not-supplied status is recorded explicitly.
        cache_sha256: Optional SHA-256 of the training cache file,
            supplied by the CLI entry point.

    Returns:
        Dictionary with the computed results (``balance``,
        ``length``, ``ngrams``, ``cleaning``, ``audit``, ``rating``,
        ``figures``), the serialized ``summary`` dict, ``timings``
        (identical to ``summary["timings"]``), and the output paths.
    """
    import time as _time

    t_total = _time.perf_counter()
    timings: dict[str, float] = {}

    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    if report_path is None:
        report_path = Path("reports") / "eda_findings.md"
    else:
        report_path = Path(report_path)
    if summary_path is None:
        summary_path = Path("reports") / "eda_summary.json"
    else:
        summary_path = Path(summary_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    report_dir = report_path.parent

    # ---------------- Stage: class balance ----------------
    t_stage = _time.perf_counter()
    balance_df = class_balance(df)
    timings["class_balance"] = _time.perf_counter() - t_stage

    # ---------------- Stage: length distributions ----------------
    t_stage = _time.perf_counter()
    length_df = length_distributions(df)
    timings["length_distributions"] = _time.perf_counter() - t_stage

    # ---------------- Stage: top n-grams (raw AND filtered) ----------------
    t_stage = _time.perf_counter()
    stopwords_set = get_display_stopwords()
    stopwords_available = stopwords_set is not None

    # RAW results: no stopword filtering — always computed.
    raw_ngrams: dict[str, pd.DataFrame] = {}
    for subset in CLASS_LABELS:
        for n_val in (1, 2):
            raw_ngrams[f"{subset}_n{n_val}"] = top_ngrams(
                df, subset=subset, n=n_val, k=EDA_TOP_K_TERMS,
                stopwords=None,
            )
    # FILTERED results: computed separately, only when the NLTK
    # stopword list is available. Never a relabelled copy of the raw
    # results.
    filtered_ngrams: dict[str, pd.DataFrame] = {}
    if stopwords_available:
        for subset in CLASS_LABELS:
            for n_val in (1, 2):
                filtered_ngrams[f"{subset}_n{n_val}"] = top_ngrams(
                    df, subset=subset, n=n_val, k=EDA_TOP_K_TERMS,
                    stopwords=stopwords_set,
                )
    timings["ngrams"] = _time.perf_counter() - t_stage

    # ---------------- Stage: cleaning effect ----------------
    t_stage = _time.perf_counter()
    cleaning_result = cleaning_before_after(df)
    timings["cleaning_effect"] = _time.perf_counter() - t_stage

    # ---------------- Stage: duplicate audit ----------------
    t_stage = _time.perf_counter()
    audit_result = duplicate_audit_train(df)
    timings["duplicate_audit"] = _time.perf_counter() - t_stage

    # ---------------- Stage: rating distribution (optional) ----------------
    rating_result = None
    if rating_df is not None:
        t_stage = _time.perf_counter()
        rating_result = rating_distribution(rating_df)
        timings["rating_distribution"] = _time.perf_counter() - t_stage

    # ---------------- Stage: plot generation ----------------
    t_stage = _time.perf_counter()
    figure_infos: list[dict] = []

    def _add_figure(name: str, fig) -> None:
        saved_path = save_fig(fig, f"{name}.png", output_dir=figures_dir)
        figure_infos.append({
            "name": name,
            "file": saved_path.name,
            "path": str(saved_path),
            "link": _figure_link(saved_path, report_dir),
        })

    _add_figure("fig_01_class_balance", plot_class_balance(balance_df))
    _add_figure(
        "fig_02_length_words_hist",
        plot_length_hist(length_df, metric="words"),
    )
    _add_figure(
        "fig_03_length_chars_hist",
        plot_length_hist(length_df, metric="chars"),
    )
    _add_figure("fig_04_length_box", plot_length_box(length_df))

    for n_val, kind in ((1, "unigram"), (2, "bigram")):
        raw_frames = {
            subset: raw_ngrams[f"{subset}_n{n_val}"]
            for subset in CLASS_LABELS
        }
        _add_figure(
            f"fig_{'05' if n_val == 1 else '07'}_top_{kind}s",
            plot_top_ngrams(
                raw_frames, ngram_kind=kind, variant="raw"
            ),
        )
        if stopwords_available:
            filtered_frames = {
                subset: filtered_ngrams[f"{subset}_n{n_val}"]
                for subset in CLASS_LABELS
            }
            _add_figure(
                f"fig_{'06' if n_val == 1 else '08'}_top_{kind}s_filtered",
                plot_top_ngrams(
                    filtered_frames, ngram_kind=kind, variant="filtered"
                ),
            )

    _add_figure("fig_09_cleaning_effect", plot_cleaning_effect(length_df))
    _add_figure("fig_10_duplicate_audit", plot_duplicate_audit(audit_result))
    if rating_result is not None:
        _add_figure(
            "fig_11_rating_distribution",
            plot_rating_distribution(rating_result),
        )
    timings["plot_generation"] = _time.perf_counter() - t_stage

    # ---------------- Stage: findings report ----------------
    t_stage = _time.perf_counter()
    total_reviews = len(df)
    pos_count = int((df["label"] == POSITIVE_LABEL).sum())
    neg_count = int((df["label"] == NEGATIVE_LABEL).sum())
    balance_check = _class_balance_check(pos_count, neg_count)
    links = {info["name"]: info["link"] for info in figure_infos}
    env = _environment_info()
    audit_summary = audit_result["summary"]

    lines: list[str] = []
    lines.append("# ReviewSense Phase 3 — EDA Findings Report")
    lines.append("")
    lines.append(f"Generated: {datetime.now().isoformat()}")
    lines.append("")
    lines.append(f"- Training row count: {total_reviews:,}")
    lines.append(f"- Positive reviews: {pos_count:,}")
    lines.append(f"- Negative reviews: {neg_count:,}")
    if cache_sha256:
        lines.append(f"- Training cache SHA-256: {cache_sha256}")
    lines.append(f"- Python: {env['python']} on {env['platform']}")
    lines.append(
        "- Libraries: pandas {}, NumPy {}, scikit-learn {}, "
        "matplotlib {} (backend {}), NLTK {}".format(
            env["pandas"], env["numpy"], env["scikit_learn"],
            env["matplotlib"], env["matplotlib_backend"],
            env["nltk"] if env["nltk"] is not None else "not available",
        )
    )
    lines.append(
        f"- Word counting (approved plan §5.2): raw view = whitespace "
        f"split of the original review; cleaned view = `[a-z']+` tokens "
        f"of the production-cleaned text. Top-k = {EDA_TOP_K_TERMS}."
    )
    lines.append(
        "- Duplicate audit: 5-word shingles, MinHash 128 permutations, "
        f"LSH {DUPLICATE_LSH_BANDS} bands × {DUPLICATE_LSH_ROWS_PER_BAND} rows, "
        f"exact Jaccard ≥ {DUPLICATE_JACCARD_THRESHOLD}, seed "
        f"{DUPLICATE_HASH_SEED}"
    )
    lines.append(f"- Stopwords available: {stopwords_available}")
    lines.append("")

    # ---- 1. Class balance ----
    lines.append("## 1. Class Balance")
    lines.append("")
    lines.append(_df_to_markdown(balance_df))
    lines.append("")
    if balance_check["matches_expected_counts"]:
        lines.append(
            f"Class counts match the approved expected counts in "
            f"configuration ({balance_check['expected_positive_count']:,} "
            f"positive / {balance_check['expected_negative_count']:,} "
            f"negative)."
        )
    else:
        lines.append(
            f"Observed class counts ({pos_count:,} positive / "
            f"{neg_count:,} negative) do NOT match the approved expected "
            f"counts in configuration "
            f"({balance_check['expected_positive_count']:,} / "
            f"{balance_check['expected_negative_count']:,}). On the full "
            "training cache this would be a data-integrity finding "
            "requiring investigation; on a synthetic or partial demo "
            "corpus the mismatch is expected."
        )
    lines.append("")
    lines.append(f"![Class balance]({links['fig_01_class_balance']})")
    lines.append("")

    # ---- 2. Review length ----
    lines.append("## 2. Review Length")
    lines.append("")
    lines.append(
        "Word counting (approved plan §5.2): the raw view is a "
        "whitespace split of the original review; the cleaned view is "
        "the `[a-z']+` token count of the production-cleaned text. "
        "Character counting is `str.len()`. All statistics below are "
        "computed from the actual per-review values."
    )
    lines.append("")
    length_by_class = _length_stats_by_class(length_df)
    for label in CLASS_LABELS:
        stats = length_by_class[label]
        if stats is None:
            lines.append(f"### {label.title()}")
            lines.append("")
            lines.append(f"- {label.title()}: no reviews.")
            lines.append("")
            continue
        lines.append(f"### {label.title()} (n={stats['n']:,})")
        lines.append("")
        lines.append(_length_stats_markdown_table(stats))
        lines.append("")
    lines.append(
        "*Conventions:* std is the sample standard deviation (ddof=1); "
        "`n/a` marks the undefined standard deviation of a class with "
        "fewer than two reviews. Percentiles use linear interpolation "
        "(NumPy/pandas default)."
    )
    lines.append("")
    for label in CLASS_LABELS:
        stats = length_by_class[label]
        if stats is None:
            continue
        lines.append(
            f"- {label.title()} (n={stats['n']:,}): "
            f"mean {stats['word_count_clean']['mean']:.1f} / median "
            f"{stats['word_count_clean']['median']:.0f} cleaned words; "
            f"mean {stats['char_count_clean']['mean']:.0f} / median "
            f"{stats['char_count_clean']['median']:.0f} cleaned characters."
        )
    lines.append("")
    lines.append(
        "*Observation:* the word-count and character-count distributions "
        "are reported as two separate figures below; the box plot shows "
        "the cleaned word-count spread per class."
    )
    lines.append("")
    lines.append(
        f"![Cleaned word-count distribution]({links['fig_02_length_words_hist']})"
    )
    lines.append("")
    lines.append(
        f"![Cleaned character-count distribution]({links['fig_03_length_chars_hist']})"
    )
    lines.append("")
    lines.append(f"![Cleaned word-count box plot]({links['fig_04_length_box']})")
    lines.append("")

    # ---- 3. Frequent terms ----
    lines.append("## 3. Frequent Terms")
    lines.append("")
    lines.append(
        "Raw and stopword-filtered views are computed as separate "
        "analyses. Each figure shows both classes side by side."
    )
    lines.append("")

    def _ngram_tables(results: dict[str, pd.DataFrame], label: str) -> None:
        for subset in CLASS_LABELS:
            for n_val in (1, 2):
                kind = "unigram" if n_val == 1 else "bigram"
                key = f"{subset}_n{n_val}"
                lines.append(f"### {subset.title()} top {kind}s ({label})")
                lines.append("")
                frame = results.get(key)
                if frame is not None and not frame.empty:
                    lines.append(_df_to_markdown(frame.head(10)))
                else:
                    lines.append("*No terms available.*")
                lines.append("")

    _ngram_tables(raw_ngrams, "raw")
    lines.append(
        f"![Top unigrams, raw, both classes]({links['fig_05_top_unigrams']})"
    )
    lines.append("")
    lines.append(
        f"![Top bigrams, raw, both classes]({links['fig_07_top_bigrams']})"
    )
    lines.append("")

    if stopwords_available:
        _ngram_tables(filtered_ngrams, "stopword-filtered")
        lines.append(
            f"![Top unigrams, filtered, both classes]"
            f"({links['fig_06_top_unigrams_filtered']})"
        )
        lines.append("")
        lines.append(
            f"![Top bigrams, filtered, both classes]"
            f"({links['fig_08_top_bigrams_filtered']})"
        )
        lines.append("")
        lines.append(
            "*Note: NLTK stopword filtering is display-only. In the saved "
            "run, the observed NLTK English stopword members among the "
            "checked negation words were `no`, `nor` and `not`; `never` "
            "was not a member in that recorded execution. The filtered "
            "charts therefore omit n-grams containing those observed "
            "stopword members, but this does not mean that all negation "
            "information is removed: the raw views remain unfiltered, and "
            "the approved production preprocessing (D-01) does not remove "
            "stopwords and preserves negation. The recorded membership is "
            "an environment-specific observation from the saved run, not a "
            "universal guarantee about every NLTK installation.*"
        )
        lines.append("")
    else:
        lines.append(
            "*Note: NLTK stopwords were unavailable, so the "
            "stopword-filtered analyses and figures (fig_06, fig_08) were "
            "not generated. Raw views are unaffected.*"
        )
        lines.append("")

    # ---- 4. Cleaning effect ----
    lines.append("## 4. Cleaning Effect")
    lines.append("")
    agg = cleaning_result["aggregate"]
    lines.append(f"- Total reviews: {agg['total_reviews']:,}")
    lines.append(f"- Changed reviews: {agg['changed_reviews']:,}")
    lines.append(f"- Raw characters (total): {agg['raw_char_count']:,}")
    lines.append(f"- Cleaned characters (total): {agg['cleaned_char_count']:,}")
    lines.append(f"- Characters removed (total): {agg['chars_removed']:,}")
    lines.append(f"- Percentage removed: {agg['pct_chars_removed']:.2f}%")
    lines.append("")
    lines.append("Aggregate measurements (approved plan §5.6):")
    lines.append("")
    lines.append(
        f"- Mean characters removed per review: "
        f"{agg['mean_chars_removed_per_review']:.4f}"
    )
    lines.append(
        f"- Median characters removed per review: "
        f"{agg['median_chars_removed_per_review']:.4f}"
    )
    lines.append(
        f"- Mean token-count delta per review: "
        f"{agg['mean_token_count_delta_per_review']:.4f}"
    )
    lines.append(
        f"- Reviews containing at least one HTML tag: "
        f"{agg['pct_reviews_with_html_tag']:.2f}%"
    )
    lines.append(
        f"- Reviews containing at least one HTML entity: "
        f"{agg['pct_reviews_with_html_entity']:.2f}%"
    )
    lines.append(
        f"- Markup share of total raw characters: "
        f"{agg['markup_share_of_raw_chars']:.2f}% "
        f"({agg['markup_char_count']:,} markup characters)"
    )
    lines.append("")
    lines.append(
        "*Definitions:* characters removed per review is "
        "`len(raw) − len(cleaned)` on the production-cleaner output; the "
        "mean token-count delta per review is "
        "`word_count_raw − word_count_clean` (whitespace-split raw count "
        "minus `[a-z']+` cleaned count — the two approved plan §5.2 "
        "counting rules). Tag/entity detection applies `<[^>]+>` and "
        "`&[a-z#0-9]+;` to the ORIGINAL raw text. The markup share "
        "counts characters inside the UNION of detected tag and entity "
        "match spans (overlapping and adjacent intervals merged, so an "
        "entity nested inside a tag is counted once, never twice) and is "
        "deliberately NOT the total character reduction: "
        "whitespace normalisation and entity decoding also change "
        "character counts (e.g. `&amp;` contributes 5 markup characters "
        "but only 4 removed characters once decoded to `&`)."
    )
    lines.append("")
    lines.append(
        "*Observation:* fig_09 shows the per-review raw vs cleaned "
        "character-count distributions and the mean per-review reduction."
    )
    lines.append("")
    lines.append(f"![Cleaning effect]({links['fig_09_cleaning_effect']})")
    lines.append("")
    lines.append("### Synthetic before/after examples")
    lines.append("")
    for ex in cleaning_result["examples"]:
        lines.append(f"- Raw: `{ex['raw']}`")
        lines.append(f"  Cleaned: `{ex['cleaned']}`")
    lines.append("")
    lines.append(
        "*All examples are synthetic — never sampled from real reviews.*"
    )
    lines.append("")

    # ---- 5. Duplicate audit ----
    lines.append("## 5. Duplicate Audit (Descriptive Diagnostics)")
    lines.append("")
    lines.append(
        f"- Total reviews audited: {audit_summary['total_reviews']:,}"
    )
    lines.append(
        f"- Exact duplicate groups: "
        f"{audit_summary['exact_duplicate_group_count']}"
    )
    lines.append(
        f"- Exact duplicated rows: "
        f"{audit_summary['exact_duplicated_row_count']}"
    )
    lines.append(
        f"- Cross-label exact groups: "
        f"{audit_summary['cross_label_exact_group_count']}"
    )
    lines.append(
        f"- Near-duplicate clusters: {audit_summary['near_cluster_count']}"
    )
    lines.append(
        f"- Near cluster member rows: "
        f"{audit_summary['near_cluster_member_row_count']}"
    )
    lines.append(
        f"- Cross-label near clusters: "
        f"{audit_summary['cross_label_near_cluster_count']}"
    )
    lines.append(
        f"- LSH candidate pairs: {audit_summary['lsh_candidate_pair_count']}"
    )
    lines.append(
        f"- Jaccard-verified pairs: "
        f"{audit_summary['jaccard_verified_pair_count']}"
    )
    lines.append(
        f"- Short document exclusions: "
        f"{audit_summary['short_document_exclusion_count']}"
    )
    lines.append("")
    lines.append(
        f"**Thresholds:** shingle size "
        f"{DUPLICATE_SHINGLE_SIZE}; MinHash permutations "
        f"{DUPLICATE_MINHASH_PERMUTATIONS}; LSH {DUPLICATE_LSH_BANDS} bands "
        f"× {DUPLICATE_LSH_ROWS_PER_BAND} rows; exact Jaccard ≥ "
        f"{DUPLICATE_JACCARD_THRESHOLD}; hash seed {DUPLICATE_HASH_SEED}."
    )
    lines.append("")
    lines.append(
        "**Limitations:** (1) candidate recall at exactly J = 0.8 is "
        "approximately 95% by LSH design; (2) paraphrases and semantic "
        "rewrites below the threshold are not detected — this is a lexical "
        "audit; (3) results depend on the shingle size; (4) cross-split "
        "overlap is out of scope here and belongs to the final evaluation; "
        "(5) cross-label duplicate groups, when present, indicate label "
        "noise in the source data."
    )
    lines.append("")
    lines.append(f"![Duplicate audit]({links['fig_10_duplicate_audit']})")
    lines.append("")
    lines.append(
        "**RSK-06:** this audit is a descriptive diagnostic. No records "
        "are removed, no data is modified, and no Phase 4 modelling "
        "decision is triggered or altered by these findings."
    )
    lines.append("")

    # ---- 6. Rating sanity (optional) ----
    lines.append("## 6. Rating Sanity")
    lines.append("")
    if rating_result is not None:
        lines.append(
            "Rating metadata was supplied; the distribution below was "
            "computed from it, separately from the sentiment-label "
            "analyses."
        )
        lines.append("")
        lines.append(_df_to_markdown(rating_result))
        lines.append("")
        lines.append(
            f"![Rating distribution]({links['fig_11_rating_distribution']})"
        )
        lines.append(
            "*Convention check: negative ratings must be 1-4 and positive "
            "ratings 7-10; ratings 5-6 must be absent.*"
        )
    else:
        lines.append(
            "*Rating metadata not supplied — the rating analysis and "
            "fig_11 were not computed and no rating figure is fabricated.*"
        )
    lines.append("")

    # ---- 7. Implications ----
    lines.append("## 7. Implications for Phase 4 (Informative Only)")
    lines.append("")
    lines.append("*Observations (training split only):*")
    lines.append(
        f"- Observed class counts: {pos_count:,} positive / "
        f"{neg_count:,} negative."
    )
    # Single-class honesty: a class with no reviews is stated as such
    # (never a fabricated 0-valued distribution, never None access).
    pos_stats = length_by_class[POSITIVE_LABEL]
    neg_stats = length_by_class[NEGATIVE_LABEL]
    if pos_stats is not None and neg_stats is not None:
        lines.append(
            f"- Mean cleaned review length: "
            f"{pos_stats['word_count_clean']['mean']:.1f} "
            f"words (positive), "
            f"{neg_stats['word_count_clean']['mean']:.1f} "
            f"words (negative)."
        )
    else:
        for label, stats in (
            (POSITIVE_LABEL, pos_stats), (NEGATIVE_LABEL, neg_stats)
        ):
            if stats is None:
                lines.append(
                    f"- Mean cleaned review length ({label}): not "
                    f"available — the training DataFrame contains no "
                    f"{label} reviews, so no {label} length statistics "
                    f"exist (none are fabricated)."
                )
            else:
                lines.append(
                    f"- Mean cleaned review length ({label}): "
                    f"{stats['word_count_clean']['mean']:.1f} words "
                    f"(only class present)."
                )
    lines.append(
        f"- Duplicate audit: {audit_summary['exact_duplicate_group_count']} "
        f"exact group(s), {audit_summary['near_cluster_count']} "
        f"near cluster(s)."
    )
    lines.append("")
    lines.append("*Informative-only notes — no decisions are made here:*")
    lines.append(
        "- The review-length spread is context for the Phase 4 "
        "feature-grid finalisation (e.g. `min_df` behaviour on a corpus "
        "whose lengths span two orders of magnitude)."
    )
    lines.append(
        "- In the saved run, the unigram `not` is visible in the negative "
        "raw unigram top-20 (16,348 occurrences), and no negation-bearing "
        "bigram appears in either class's displayed raw top-20 bigram "
        "table. This is a top-20 visibility observation, not evidence "
        "that negation-bearing bigrams never occur elsewhere in the full "
        "dataset; the raw views remain unfiltered and the approved "
        "production preprocessing (D-01) preserves negation."
    )
    lines.append(
        "- Duplicate findings are descriptive diagnostics only; they do "
        "not remove data and do not alter any Phase 4 modelling decision "
        "(RSK-06)."
    )
    lines.append("")

    # ---------------- Performance measurements (report §8) ----------------
    # Timing boundary: total_elapsed is captured HERE — after all
    # analysis, figure generation and report-content preparation
    # (sections 1-7), and immediately BEFORE this performance section
    # is appended and the report file is written. The
    # performance-section formatting, the report file write and the
    # JSON summary write are therefore EXCLUDED from the total. The
    # report_writing stage timer (started above, before section 1
    # construction) is still running here, so its measured window
    # OVERLAPS the total — the two are not independent sequential
    # durations. The same measured value is used in the Markdown
    # section below and in summary["total_elapsed_seconds"], with
    # identical documented boundaries (JSON and Markdown timing
    # values are consistent in meaning by construction — one
    # measurement, one boundary).
    total_elapsed = _time.perf_counter() - t_total

    lines.append("## 8. Performance Measurements")
    lines.append("")
    lines.append(
        "All timings are wall-clock seconds measured with "
        "`time.perf_counter()` in the environment recorded in the "
        "header above (actual measurements — not estimates)."
    )
    lines.append("")
    lines.append(
        f"- Duplicate-audit runtime: "
        f"{timings['duplicate_audit']:.4f} s"
    )
    lines.append(
        f"- Duplicate-audit candidate pairs (LSH): "
        f"{audit_summary['lsh_candidate_pair_count']:,}"
    )
    lines.append(
        f"- Duplicate-audit verified pairs (Jaccard ≥ "
        f"{DUPLICATE_JACCARD_THRESHOLD}): "
        f"{audit_summary['jaccard_verified_pair_count']:,}"
    )
    lines.append(
        f"- EDA orchestrator elapsed time (inside `run_eda_analysis`): "
        f"{total_elapsed:.4f} s"
    )
    lines.append("")
    lines.append(
        "*Timing boundaries:* stage durations (class balance, length "
        "distributions, n-grams, cleaning effect, duplicate audit, "
        "rating distribution when supplied, plot generation, report "
        "writing) are recorded in `timings` in `eda_summary.json`. The "
        "EDA orchestrator elapsed time begins inside "
        "`run_eda_analysis` — after the CLI entry point has loaded "
        "the training cache/DataFrame and any rating metadata — and "
        "is captured immediately before this performance section is "
        "appended and the findings report is written to disk; the "
        "performance-section formatting, the report file write and "
        "the JSON summary serialization are EXCLUDED from the total. "
        "The `report_writing` timer spans report-content construction "
        "plus the final Markdown write, so its measured window "
        "OVERLAPS the total; stage durations and the total are not "
        "independent sequential stages and must not be added "
        "together. The duplicate-audit runtime above and the "
        "orchestrator elapsed time are the same measurements as "
        "`timings[\"duplicate_audit\"]` and "
        "`total_elapsed_seconds` in `eda_summary.json` (the JSON "
        "carries them at the recorded precision)."
    )
    lines.append("")

    with open(report_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))
    timings["report_writing"] = _time.perf_counter() - t_stage

    # ---------------- Stage: JSON summary ----------------
    # total_elapsed was measured immediately BEFORE the performance
    # section was appended and the report file was written (see the
    # boundary note above); the report file write, the
    # performance-section formatting and the JSON file's own write are
    # excluded by construction, while the report_writing timer's
    # window overlaps the total (it started before section 1
    # construction). The dict returned in result["summary"] is
    # exactly what is serialized, so the JSON on disk and the
    # Markdown performance section report the SAME measurement and
    # can never disagree.

    ngram_top_terms: dict[str, list] = {}
    for key, frame in raw_ngrams.items():
        ngram_top_terms[f"{key}_raw"] = _json_serializable(
            frame[["term", "count"]].to_dict("records")
        )
    for key, frame in filtered_ngrams.items():
        ngram_top_terms[f"{key}_filtered"] = _json_serializable(
            frame[["term", "count"]].to_dict("records")
        )

    summary_dict = {
        "dataset_row_count": total_reviews,
        "positive_count": pos_count,
        "negative_count": neg_count,
        "class_balance_check": balance_check,
        "length_summary": {
            "methodology": (
                "Approved plan §5.2 word counting: word_count_raw is "
                "the whitespace-split count of the original raw review; "
                "word_count_clean is the [a-z']+ token count of the "
                "production-cleaned text. Character counting is "
                "str.len(). All statistics are computed from the actual "
                "per-review values."
            ),
            "statistic_conventions": (
                "std is the sample standard deviation (ddof=1); classes "
                "with fewer than two reviews report std=null (undefined, "
                "never fabricated). Percentiles use linear interpolation "
                "(NumPy/pandas default). A class with no reviews is null."
            ),
            "mean_word_count_raw": (
                float(length_df["word_count_raw"].mean())
                if not length_df.empty else 0.0
            ),
            "mean_word_count_clean": (
                float(length_df["word_count_clean"].mean())
                if not length_df.empty else 0.0
            ),
            "mean_char_count_raw": (
                float(length_df["char_count_raw"].mean())
                if not length_df.empty else 0.0
            ),
            "mean_char_count_clean": (
                float(length_df["char_count_clean"].mean())
                if not length_df.empty else 0.0
            ),
            "by_class": _json_serializable(length_by_class),
        },
        "cleaning_aggregate": _json_serializable(cleaning_result["aggregate"]),
        "duplicate_audit": {
            "total_reviews": audit_summary["total_reviews"],
            "exact_duplicate_group_count": (
                audit_summary["exact_duplicate_group_count"]
            ),
            "exact_duplicated_row_count": (
                audit_summary["exact_duplicated_row_count"]
            ),
            "cross_label_exact_group_count": (
                audit_summary["cross_label_exact_group_count"]
            ),
            "near_cluster_count": audit_summary["near_cluster_count"],
            "near_cluster_member_row_count": (
                audit_summary["near_cluster_member_row_count"]
            ),
            "cross_label_near_cluster_count": (
                audit_summary["cross_label_near_cluster_count"]
            ),
            "near_analysis_document_count": (
                audit_summary["near_analysis_document_count"]
            ),
            "lsh_candidate_pair_count": (
                audit_summary["lsh_candidate_pair_count"]
            ),
            "jaccard_verified_pair_count": (
                audit_summary["jaccard_verified_pair_count"]
            ),
            "short_document_exclusion_count": (
                audit_summary["short_document_exclusion_count"]
            ),
            "configuration": audit_summary["configuration"],
            "row_index_semantics": audit_summary["row_index_semantics"],
        },
        "ngram_top_terms": ngram_top_terms,
        "figures": figure_infos,
        "rating": {
            "available": rating_result is not None,
            "status": (
                "computed" if rating_result is not None else "not_supplied"
            ),
            "distribution": (
                _json_serializable(rating_result.to_dict("records"))
                if rating_result is not None else None
            ),
        },
        "training_cache_sha256": cache_sha256,
        "stopwords_available": stopwords_available,
        "environment": env,
        "timings": {k: round(v, 6) for k, v in timings.items()},
        "total_elapsed_seconds": round(total_elapsed, 6),
        "timing_semantics": (
            "Stage timings are wall-clock seconds (time.perf_counter); "
            "report_writing measures report-content construction plus "
            "the report file write. total_elapsed_seconds is the EDA "
            "orchestrator elapsed time: it begins inside "
            "run_eda_analysis (after the CLI has loaded the training "
            "cache/DataFrame and any rating metadata), includes all "
            "analysis stages and construction of report sections 1-7, "
            "and is captured immediately before the final performance "
            "section is constructed and the findings report file is "
            "written — the performance-section formatting, the report "
            "file write and this JSON file's own write/serialization "
            "are excluded. The report_writing timer spans "
            "report-content construction plus the final Markdown "
            "write, so its measured window OVERLAPS the total; stage "
            "timings and the total are not independent sequential "
            "durations and must not be added together. The Markdown "
            "report's performance section reports the same "
            "measurements (timings['duplicate_audit'] and "
            "total_elapsed_seconds) with the same boundary. The "
            "returned summary and the JSON on disk are identical."
        ),
        "configuration": {
            "eda_figure_dpi": EDA_FIGURE_DPI,
            "eda_top_k_terms": EDA_TOP_K_TERMS,
            "class_colors": EDA_CLASS_COLORS,
            "duplicate_shingle_size": DUPLICATE_SHINGLE_SIZE,
            "duplicate_minhash_permutations": DUPLICATE_MINHASH_PERMUTATIONS,
            "duplicate_lsh_bands": DUPLICATE_LSH_BANDS,
            "duplicate_lsh_rows_per_band": DUPLICATE_LSH_ROWS_PER_BAND,
            "duplicate_jaccard_threshold": DUPLICATE_JACCARD_THRESHOLD,
            "duplicate_hash_seed": DUPLICATE_HASH_SEED,
        },
    }

    with open(summary_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(
            _json_serializable(summary_dict), f,
            indent=2, ensure_ascii=False, allow_nan=False,
        )

    return {
        "balance": balance_df,
        "length": length_df,
        "ngrams": {"raw": raw_ngrams, "filtered": filtered_ngrams},
        "cleaning": cleaning_result,
        "audit": audit_result,
        "rating": rating_result,
        "figures": figure_infos,
        "summary": summary_dict,
        "timings": summary_dict["timings"],
        "report_path": str(report_path),
        "summary_path": str(summary_path),
    }
