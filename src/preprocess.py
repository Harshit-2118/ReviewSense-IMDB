"""
Stage 2 — Stateless text preprocessing for ReviewSense.

Provides:
- clean_text(): a pure per-document cleaning function that applies, in a
  fixed order: HTML entity unescaping, HTML tag removal (including
  <br />), lowercasing, and whitespace normalisation.
- TextCleaner: a scikit-learn transformer (BaseEstimator + TransformerMixin)
  that wraps clean_text() so it can be embedded as the first step of every
  model pipeline (C-15).

No corpus-level state is ever learned (rule L-08).
"""

from __future__ import annotations

import html
import re
from typing import Iterable

from sklearn.base import BaseEstimator, TransformerMixin

# Negation words that must be preserved verbatim through cleaning.
_NEGATION_WORDS = frozenset({"not", "no", "never"})

# Compiled once for efficiency; does not depend on corpus content.
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Clean a single review document.

    Operations are applied in this fixed order:

    1. HTML entity unescaping (``html.unescape``) — decodes entities such
       as ``&lt;`` / ``&gt;`` before tag stripping so that entity-encoded
       tags like ``&lt;br /&gt;`` become visible to the tag remover.
    2. HTML tag removal — every ``<...>`` construct, including ``<br />``,
       is stripped.
    3. Lowercasing.
    4. Whitespace normalisation — runs of whitespace collapse to a single
       space; leading/trailing whitespace is removed.

    Negation words (``not``, ``no``, ``never``) are preserved — no
    stopword removal, stemming, or lemmatisation is performed.

    Args:
        text: Raw review text.

    Returns:
        Cleaned text.
    """
    if not isinstance(text, str):
        text = str(text)

    # 1. HTML entity unescaping (must happen before tag stripping).
    text = html.unescape(text)

    # 2. HTML tag removal (including <br /> and entity-encoded tags now
    #    decoded into literal tags by step 1).
    text = _HTML_TAG_RE.sub("", text)

    # 3. Lowercasing.
    text = text.lower()

    # 4. Whitespace normalisation.
    text = _WHITESPACE_RE.sub(" ", text).strip()

    return text


class TextCleaner(BaseEstimator, TransformerMixin):
    """Stateless scikit-learn transformer wrapping :func:`clean_text`.

    ``fit()`` returns ``self`` and learns no corpus-level state, so the
    transformer is safe to use inside a :class:`sklearn.pipeline.Pipeline`
    without introducing data leakage (rule L-08).

    The class is importable as ``src.preprocess.TextCleaner`` so that
    future ``joblib`` serialised artifacts can load it (RSK-13).
    """

    def fit(self, X: Iterable[str], y=None) -> "TextCleaner":
        """Learn nothing; return self for pipeline compatibility.

        Args:
            X: Iterable of raw text documents (ignored — no state learned).
            y: Ignored.

        Returns:
            self
        """
        # Deliberately no corpus-level statistics are computed here.
        return self

    def transform(self, X: Iterable[str]) -> list[str]:
        """Apply :func:`clean_text` to every document.

        Args:
            X: Iterable of raw text documents.

        Returns:
            List of cleaned documents, in the same order as ``X``.
        """
        return [clean_text(doc) for doc in X]

    def fit_transform(self, X: Iterable[str], y=None) -> list[str]:
        """Fit (no-op) and transform in one call."""
        self.fit(X, y)
        return self.transform(X)
