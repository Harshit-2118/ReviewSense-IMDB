"""Tests for src/eda.py using synthetic fixtures only.

These tests verify the EDA aggregation functions using synthetic data,
both in-memory DataFrames and the synthetic fixture corpus in
tests/fixtures/aclImdb/. No official IMDB review contents are used.

T6 — Headless EDA CLI tests are also included in this module.
"""

import subprocess
import importlib
import inspect
from pathlib import Path

import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock

import matplotlib
matplotlib.use("Agg")  # headless backend, selected by this entry point
# BEFORE importing src.eda's plotting functionality

from src.eda import (
    _mod_add,
    _mod_mul,
    _tokenize,
    class_balance,
    cleaning_before_after,
    duplicate_audit_train,
    length_distributions,
    rating_distribution,
    top_ngrams,
    get_display_stopwords,
    _markup_char_count,
    _markup_spans,
    _merge_intervals,
)
from src.config import CLASS_LABELS, DUPLICATE_JACCARD_THRESHOLD
from scripts.run_eda import (
    main,
    build_parser,
    calculate_sha256,
    load_training_dataframe,
    load_rating_metadata,
    print_summary,
    DEFAULT_CACHE_PATH,
    DEFAULT_REPORT_PATH,
    DEFAULT_SUMMARY_PATH,
    DATASET_DIR,
    FIGURES_DIR,
)
from src.data import from_processed_cache, load_training_split, to_processed_cache


# ---------------------------------------------------------------------
# Tokenization tests
# ---------------------------------------------------------------------


class TestTokenize:
    """Tests for the EDA display tokenizer _tokenize()."""

    def test_lowercase(self):
        assert _tokenize("HELLO World") == ["hello", "world"]

    def test_punctuation_excluded(self):
        assert _tokenize("Hello, world!") == ["hello", "world"]
        assert _tokenize("test@example.com") == ["test", "example", "com"]

    def test_apostrophes_kept(self):
        assert _tokenize("don't stop") == ["don't", "stop"]
        assert _tokenize("can't won't") == ["can't", "won't"]

    def test_digits_excluded(self):
        assert _tokenize("version 2.0") == ["version"]
        assert _tokenize("2024 year") == ["year"]

    def test_empty_input(self):
        assert _tokenize("") == []
        assert _tokenize("   ") == []

    def test_html_markup_bearing_text(self):
        # HTML tags and entities should be handled by clean_text before
        # tokenization; tokenizer just splits on the cleaned text
        assert _tokenize("hello world") == ["hello", "world"]
        assert _tokenize("great movie") == ["great", "movie"]


# ---------------------------------------------------------------------
# Class balance tests
# ---------------------------------------------------------------------


class TestClassBalance:
    """Tests for class_balance()."""

    def test_balanced_data(self):
        df = pd.DataFrame({
            "label": ["positive"] * 50 + ["negative"] * 50,
            "review": ["text"] * 100,
        })
        result = class_balance(df)
        assert len(result) == 2
        assert list(result["label"]) == ["negative", "positive"]
        assert list(result["count"]) == [50, 50]
        assert list(result["proportion"]) == [0.5, 0.5]

    def test_imbalanced_data(self):
        df = pd.DataFrame({
            "label": ["positive"] * 80 + ["negative"] * 20,
            "review": ["text"] * 100,
        })
        result = class_balance(df)
        assert list(result["count"]) == [20, 80]
        assert list(result["proportion"]) == [0.2, 0.8]

    def test_empty_dataframe_raises(self):
        df = pd.DataFrame(columns=["label", "review"])
        with pytest.raises(ValueError, match="empty"):
            class_balance(df)

    def test_missing_label_column_raises(self):
        df = pd.DataFrame({"review": ["text"] * 10})
        with pytest.raises(ValueError, match="Missing required column: 'label'"):
            class_balance(df)

    def test_invalid_label_raises(self):
        df = pd.DataFrame({
            "label": ["positive", "neutral", "negative"],
            "review": ["a", "b", "c"],
        })
        with pytest.raises(ValueError, match="Invalid label"):
            class_balance(df)

    def test_null_label_raises(self):
        df = pd.DataFrame({
            "label": ["positive", None, "negative"],
            "review": ["a", "b", "c"],
        })
        with pytest.raises(ValueError, match="Invalid label"):
            class_balance(df)

    def test_mixed_invalid_labels_raises(self):
        df = pd.DataFrame({
            "label": ["positive", 123, None, "neutral", True],
            "review": ["a", "b", "c", "d", "e"],
        })
        with pytest.raises(ValueError, match="Invalid label"):
            class_balance(df)

    def test_pandas_na_label_raises(self):
        df = pd.DataFrame({
            "label": ["positive", pd.NA, "negative"],
            "review": ["a", "b", "c"],
        })
        with pytest.raises(ValueError, match="Invalid label"):
            class_balance(df)

    def test_single_class_present(self):
        df = pd.DataFrame({
            "label": ["positive"] * 10,
            "review": ["text"] * 10,
        })
        result = class_balance(df)
        assert len(result) == 1
        assert result.iloc[0]["label"] == "positive"
        assert result.iloc[0]["count"] == 10
        assert result.iloc[0]["proportion"] == 1.0


# ---------------------------------------------------------------------
# Length distributions tests
# ---------------------------------------------------------------------


class TestLengthDistributions:
    """Tests for length_distributions()."""

    def test_basic_counts(self):
        df = pd.DataFrame({
            "review": ["Hello world", "Good movie", "Bad"],
            "label": ["positive", "positive", "negative"],
        })
        result = length_distributions(df)
        assert len(result) == 3
        assert list(result.columns) == [
            "label", "word_count_raw", "word_count_clean",
            "char_count_raw", "char_count_clean"
        ]

    def test_html_tags_excluded_from_cleaned(self):
        df = pd.DataFrame({
            "review": ["Hello <br /> world", "Good <b>movie</b>"],
            "label": ["positive", "positive"],
        })
        result = length_distributions(df)
        # Cleaned version should have tags removed
        assert result.iloc[0]["word_count_clean"] == 2  # "hello world"
        assert result.iloc[1]["word_count_clean"] == 2  # "good movie"

    def test_entity_decoding(self):
        """Genuine HTML entity-bearing input decoded by clean_text()."""
        df = pd.DataFrame({
            "review": ["Good &amp; great", "Bad &lt; movie"],
            "label": ["positive", "negative"],
        })
        result = length_distributions(df)
        # clean_text() unescapes entities then strips tags:
        # "Good &amp; great" -> "Good & great" -> tokens: good, great = 2
        # "Bad &lt; movie" -> "Bad < movie" -> tokens: bad, movie = 2
        assert result.iloc[0]["word_count_clean"] == 2
        assert result.iloc[1]["word_count_clean"] == 2

    def test_whitespace_normalisation(self):
        df = pd.DataFrame({
            "review": ["Hello    world", "Good\tmovie\n"],
            "label": ["positive", "positive"],
        })
        result = length_distributions(df)
        # Multiple spaces/newlines collapsed
        assert result.iloc[0]["word_count_clean"] == 2
        assert result.iloc[1]["word_count_clean"] == 2

    def test_empty_string_review(self):
        df = pd.DataFrame({
            "review": ["", "Hello world"],
            "label": ["positive", "positive"],
        })
        result = length_distributions(df)
        assert result.iloc[0]["word_count_raw"] == 0
        assert result.iloc[0]["word_count_clean"] == 0
        assert result.iloc[0]["char_count_raw"] == 0
        assert result.iloc[0]["char_count_clean"] == 0

    def test_unicode_review(self):
            """Unicode accented characters produce five tokens via [a-z']+."""
            df = pd.DataFrame({
                "review": ["café résumé naïve", "Good movie"],
                "label": ["positive", "positive"],
            })
            result = length_distributions(df)
            # [a-z']+ excludes accented chars: café→caf, résumé→r sum ve, naïve→na ve = 5
            assert result.iloc[0]["word_count_clean"] == 5

    def test_unicode_tokenize_explicit(self):
        """Explicit tokenization result for Unicode text."""
        tokens = _tokenize("café résumé naïve")
        assert tokens == ["caf", "r", "sum", "na", "ve"]
        assert len(tokens) == 5

    def test_raw_word_count_uses_whitespace_split(self):
        """Approved plan §5.2: word_count_raw is a WHITESPACE-SPLIT
        count of the original raw review; word_count_clean is the
        [a-z']+ token count of the production-cleaned text.

        Raw: "Hello <br /> world" -> ["Hello", "<br", "/>", "world"] = 4
        Cleaned: "hello world" -> [hello, world] = 2
        """
        df = pd.DataFrame({
            "review": ["Hello <br /> world", "Good movie"],
            "label": ["positive", "positive"],
        })
        result = length_distributions(df)
        assert result.iloc[0]["word_count_raw"] == 4
        assert result.iloc[0]["word_count_clean"] == 2
        # No markup: the two rules agree on simple prose.
        assert result.iloc[1]["word_count_raw"] == 2
        assert result.iloc[1]["word_count_clean"] == 2

    def test_raw_cleaned_distinction_html_markup(self):
        """HTML markup drives the raw/cleaned word-count distinction:
        tag fragments count as whitespace words in the raw view and
        disappear from the cleaned view."""
        df = pd.DataFrame({
            "review": ["a <br /> <br /> test", "<b>great</b> movie"],
            "label": ["positive", "positive"],
        })
        result = length_distributions(df)
        # ["a", "<br", "/>", "<br", "/>", "test"] = 6 raw words
        assert result.iloc[0]["word_count_raw"] == 6
        # cleaned "a test" -> [a, test] = 2
        assert result.iloc[0]["word_count_clean"] == 2
        # ["<b>great</b>", "movie"] = 2 raw words (punctuation does not
        # split the whitespace token)
        assert result.iloc[1]["word_count_raw"] == 2
        # cleaned "great movie" -> [great, movie] = 2
        assert result.iloc[1]["word_count_clean"] == 2

    def test_raw_cleaned_distinction_entities_digits_punctuation(self):
        """Entities, digits and punctuation separate the two counting
        rules: they survive the whitespace split but are excluded by
        the [a-z']+ token pattern on the cleaned text."""
        df = pd.DataFrame({
            "review": ["Good &amp; great, 123 times!"],
            "label": ["positive"],
        })
        result = length_distributions(df)
        # ["Good", "&amp;", "great,", "123", "times!"] = 5 raw words
        assert result.iloc[0]["word_count_raw"] == 5
        # cleaned "good & great, 123 times!" -> [good, great, times] = 3
        assert result.iloc[0]["word_count_clean"] == 3

    def test_raw_word_count_is_not_the_display_tokenizer(self):
        """The raw view must NOT silently reuse the [a-z']+ tokenizer:
        on markup-bearing text the two rules give different counts."""
        df = pd.DataFrame({
            "review": ["Hello <br /> world"],
            "label": ["positive"],
        })
        result = length_distributions(df)
        assert _tokenize("Hello <br /> world") == ["hello", "br", "world"]
        # Whitespace split (4) differs from the tokenizer count (3):
        assert result.iloc[0]["word_count_raw"] == 4
        assert result.iloc[0]["word_count_raw"] != len(
            _tokenize("Hello <br /> world")
        )

    def test_character_counts(self):
        df = pd.DataFrame({
            "review": ["Hi", "Hello"],
            "label": ["positive", "positive"],
        })
        result = length_distributions(df)
        assert result.iloc[0]["char_count_raw"] == 2
        assert result.iloc[1]["char_count_raw"] == 5


# ---------------------------------------------------------------------
# Per-class review-length statistics (approved plan §5.2: nine
# statistics for all four metrics, computed from per-review values)
# ---------------------------------------------------------------------


class TestLengthStatsByClass:
    """Tests for _length_stats_by_class()."""

    def _stats_df(self) -> pd.DataFrame:
        """Hand-computable corpus: negative reviews yield
        word_count_raw values [10, 20, 30, 40] and char_count_raw
        values [1, 2, 3, 4]; positive yields single values."""
        return pd.DataFrame({
            "label": [
                "negative", "negative", "negative", "negative",
                "positive",
            ],
            "word_count_raw": [10, 20, 30, 40, 7],
            "word_count_clean": [10, 19, 29, 39, 7],
            "char_count_raw": [1, 2, 3, 4, 9],
            "char_count_clean": [1, 2, 3, 4, 9],
        })

    def test_all_nine_statistics_present(self):
        stats = _length_stats_by_class(self._stats_df())
        expected_keys = {
            "mean", "median", "std", "min",
            "p5", "p25", "p75", "p95", "max",
        }
        for label in CLASS_LABELS:
            for metric in (
                "word_count_raw", "word_count_clean",
                "char_count_raw", "char_count_clean",
            ):
                assert set(stats[label][metric].keys()) == expected_keys

    def test_hand_computed_values(self):
        """Negative class word_count_raw = [10, 20, 30, 40]:
        mean 25, median 25, sample std sqrt(500/3), min 10, max 40,
        p5 11.5, p25 17.5, p75 32.5, p95 38.5 (linear interpolation)."""
        stats = _length_stats_by_class(self._stats_df())
        values = stats["negative"]["word_count_raw"]
        assert values["mean"] == 25.0
        assert values["median"] == 25.0
        assert values["std"] == pytest.approx(
            (500.0 / 3.0) ** 0.5, abs=1e-3
        )
        assert values["min"] == 10.0
        assert values["max"] == 40.0
        # Linear interpolation: position = q * (n - 1)
        assert values["p5"] == pytest.approx(11.5)
        assert values["p25"] == pytest.approx(17.5)
        assert values["p75"] == pytest.approx(32.5)
        assert values["p95"] == pytest.approx(38.5)

    def test_statistics_from_actual_per_review_values(self):
        """The statistics equal recomputation from the raw per-review
        values (not, e.g., from aggregate totals)."""
        stats = _length_stats_by_class(self._stats_df())
        per_review = [10, 20, 30, 40]
        assert stats["negative"]["word_count_raw"]["mean"] == (
            pytest.approx(sum(per_review) / len(per_review))
        )
        assert stats["negative"]["word_count_raw"]["max"] == max(per_review)
        assert stats["negative"]["char_count_raw"]["median"] == (
            pytest.approx(2.5)
        )

    def test_single_review_class_std_is_none(self):
        """Documented convention: sample std is undefined for n < 2 and
        is reported as None, never fabricated as 0.0."""
        stats = _length_stats_by_class(self._stats_df())
        pos = stats["positive"]
        for metric in (
            "word_count_raw", "word_count_clean",
            "char_count_raw", "char_count_clean",
        ):
            assert pos[metric]["std"] is None
            # Every defined statistic equals the single review's value.
            assert pos[metric]["mean"] == pos[metric]["max"]
            assert pos[metric]["min"] == pos[metric]["max"]
            assert pos[metric]["p25"] == pos[metric]["p95"]

    def test_empty_class_is_none(self):
        length_df = pd.DataFrame({
            "label": ["negative", "negative"],
            "word_count_raw": [3, 5],
            "word_count_clean": [3, 5],
            "char_count_raw": [10, 20],
            "char_count_clean": [10, 20],
        })
        stats = _length_stats_by_class(length_df)
        assert stats["negative"] is not None
        assert stats["positive"] is None


# ---------------------------------------------------------------------
# Tokenization helper tests (used by n-grams)
# ---------------------------------------------------------------------


class TestTokenizeForNgrams:
    """Tests that the tokenization used by top_ngrams works correctly."""

    def test_apostrophes_in_tokens(self):
        # "don't" should be one token for n-gram purposes
        tokens = _tokenize("don't stop")
        assert "don't" in tokens

    def test_digits_excluded(self):
        tokens = _tokenize("version 2.0")
        assert "2" not in tokens
        assert "0" not in tokens


# ---------------------------------------------------------------------
# Top n-grams tests
# ---------------------------------------------------------------------


class TestTopNgrams:
    """Tests for top_ngrams()."""

    def _make_test_df(self):
        """Create a synthetic test DataFrame."""
        return pd.DataFrame({
            "review": [
                "not good movie",      # positive 0
                "great film",          # positive 1
                "bad movie",           # negative 0
                "terrible film",       # negative 1
                "not recommended",     # negative 2
            ],
            "label": [
                "positive", "positive",
                "negative", "negative", "negative",
            ],
        })

    def test_unigrams_positive(self):
        df = self._make_test_df()
        result = top_ngrams(df, subset="positive", n=1, k=5)
        assert len(result) <= 5
        assert list(result.columns) == ["term", "count", "subset", "n"]
        assert all(result["subset"] == "positive")
        assert all(result["n"] == 1)

    def test_bigrams_positive(self):
        df = self._make_test_df()
        result = top_ngrams(df, subset="positive", n=2, k=5)
        assert len(result) <= 5
        assert all(result["n"] == 2)

    def test_unigrams_negative(self):
        df = self._make_test_df()
        result = top_ngrams(df, subset="negative", n=1, k=10)
        assert len(result) == 6  # 3 negative reviews produce 6 unique unigrams
        assert all(result["subset"] == "negative")

    def test_negation_preserved_in_raw(self):
        """Negation words should appear in raw-frequency view."""
        df = pd.DataFrame({
            "review": ["not good", "not bad", "never again"],
            "label": ["negative", "negative", "negative"],
        })
        result = top_ngrams(df, subset="negative", n=1, k=10)
        terms = set(result["term"])
        assert "not" in terms
        assert "never" in terms

    def test_stopword_filtering(self):
        """Stopword filtering should remove n-grams containing stopwords."""
        df = pd.DataFrame({
            "review": ["the good movie", "a great film"],
            "label": ["positive", "positive"],
        })
        result_raw = top_ngrams(df, subset="positive", n=1, k=10, stopwords=None)
        result_filtered = top_ngrams(df, subset="positive", n=1, k=10, stopwords={"the", "a"})

        # Raw should include "the" and "a"
        raw_terms = set(result_raw["term"])
        assert "the" in raw_terms or "a" in raw_terms

        # Filtered should exclude them
        filtered_terms = set(result_filtered["term"])
        assert "the" not in filtered_terms
        assert "a" not in filtered_terms

    def test_bigram_negation(self):
        """Bigrams should capture negation phrases."""
        df = pd.DataFrame({
            "review": ["not good", "not bad", "not great"],
            "label": ["negative", "negative", "negative"],
        })
        result = top_ngrams(df, subset="negative", n=2, k=5)
        terms = set(result["term"])
        assert "not good" in terms or "not bad" in terms

    def test_deterministic_tie_breaking(self):
        """Counts equal -> sort by term ascending."""
        df = pd.DataFrame({
            "review": ["apple banana", "banana apple"],
            "label": ["positive", "positive"],
        })
        result = top_ngrams(df, subset="positive", n=1, k=10)
        # Both "apple" and "banana" have count 2, should be sorted alphabetically
        terms = list(result["term"])
        assert terms == sorted(terms)

    def test_k_truncation(self):
        df = self._make_test_df()
        result = top_ngrams(df, subset="positive", n=1, k=2)
        assert len(result) <= 2

    def test_k_larger_than_vocab(self):
        df = self._make_test_df()
        result = top_ngrams(df, subset="positive", n=1, k=100)
        # Should return all available terms, not error
        assert len(result) > 0

    def test_invalid_subset_raises(self):
        df = self._make_test_df()
        with pytest.raises(ValueError, match="Invalid subset"):
            top_ngrams(df, subset="neutral", n=1, k=5)

    def test_invalid_n_raises(self):
        df = self._make_test_df()
        with pytest.raises(ValueError, match="n must be 1 or 2"):
            top_ngrams(df, subset="positive", n=3, k=5)

    def test_invalid_k_raises(self):
        df = self._make_test_df()
        with pytest.raises(ValueError, match="k must be a positive integer"):
            top_ngrams(df, subset="positive", n=1, k=0)
        with pytest.raises(ValueError, match="k must be a positive integer"):
            top_ngrams(df, subset="positive", n=1, k=-1)

    def test_empty_class_subset(self):
        df = pd.DataFrame({
            "review": ["great movie"],
            "label": ["positive"],
        })
        result = top_ngrams(df, subset="negative", n=1, k=5)
        assert len(result) == 0
        assert list(result.columns) == ["term", "count", "subset", "n"]

    def test_unrelated_valueerror_propagates(self, monkeypatch):
        """An unrelated ValueError from sklearn must propagate, not be swallowed."""
        import src.eda as eda_module

        def failing_fit_transform(*args, **kwargs):
            raise ValueError("some unrelated sklearn error")

        monkeypatch.setattr(eda_module.CountVectorizer, "fit_transform", failing_fit_transform)

        df = pd.DataFrame({
            "review": ["great movie"],
            "label": ["positive"],
        })
        with pytest.raises(ValueError, match="some unrelated sklearn error"):
            top_ngrams(df, subset="positive", n=1, k=5)

    def test_bigram_counting_correct(self):
        """Verify bigrams are counted correctly."""
        df = pd.DataFrame({
            "review": ["not good movie", "not good film"],
            "label": ["negative", "negative"],
        })
        result = top_ngrams(df, subset="negative", n=2, k=5)
        terms = set(result["term"])
        # "not good" appears twice
        assert "not good" in terms


# ---------------------------------------------------------------------
# NLTK stopwords tests
# ---------------------------------------------------------------------


class TestGetDisplayStopwords:
    """Tests for get_display_stopwords()."""

    def test_returns_set_when_available(self, monkeypatch):
        """Should return a set when NLTK corpus is available."""
        mock_stopwords = MagicMock()
        mock_stopwords.words.return_value = ["the", "a", "an", "and", "or", "but"]

        import nltk.corpus
        monkeypatch.setattr(nltk.corpus, "stopwords", mock_stopwords)

        # Reset state machine
        get_display_stopwords._attempted = False
        get_display_stopwords._cache = None

        result = get_display_stopwords()
        assert isinstance(result, set)
        assert "the" in result
        assert "a" in result

    def test_returns_none_when_unavailable(self, monkeypatch):
        """Should return None gracefully when NLTK corpus is unavailable."""
        import nltk.corpus
        mock_stopwords = MagicMock()
        mock_stopwords.words.side_effect = LookupError("not found")
        monkeypatch.setattr(nltk.corpus, "stopwords", mock_stopwords)
        monkeypatch.setattr(nltk, "download", lambda *args, **kwargs: None)

        # Reset state machine
        get_display_stopwords._attempted = False
        get_display_stopwords._cache = None

        result = get_display_stopwords()
        assert result is None

    def test_caches_result(self, monkeypatch):
        """Should cache the result after first call."""
        mock_stopwords = MagicMock()
        mock_stopwords.words.return_value = ["the", "a"]

        import nltk.corpus
        monkeypatch.setattr(nltk.corpus, "stopwords", mock_stopwords)

        # Reset state machine
        get_display_stopwords._attempted = False
        get_display_stopwords._cache = None

        result1 = get_display_stopwords()
        result2 = get_display_stopwords()

        assert result1 is result2  # Same object (cached)
        assert mock_stopwords.words.call_count == 1

    def test_one_download_attempt_only(self, monkeypatch):
        """After an unavailable corpus, subsequent calls make zero more download attempts."""
        import nltk.corpus
        call_count = {"download": 0}

        def failing_download(*args, **kwargs):
            call_count["download"] += 1
            raise Exception("download failed")

        mock_stopwords = MagicMock()
        mock_stopwords.words.side_effect = LookupError("not found")
        monkeypatch.setattr(nltk.corpus, "stopwords", mock_stopwords)
        monkeypatch.setattr(nltk, "download", failing_download)

        # Reset state machine
        get_display_stopwords._attempted = False
        get_display_stopwords._cache = None

        # Two calls should result in exactly one download attempt
        result1 = get_display_stopwords()
        result2 = get_display_stopwords()

        assert result1 is None
        assert result2 is None
        assert call_count["download"] == 1


# ---------------------------------------------------------------------
# Additional robustness tests
# ---------------------------------------------------------------------


class TestTopNgramsRobustness:
    """Robustness tests for top_ngrams()."""

    def test_empty_or_punctuation_only_subset(self):
        """Subset with only empty/punctuation reviews returns empty DataFrame, no sklearn error."""
        df = pd.DataFrame({
            "review": ["...", "!!!", "... ???", "", "   "],
            "label": ["positive", "positive", "positive", "negative", "negative"],
        })
        result = top_ngrams(df, subset="positive", n=1, k=5)
        assert len(result) == 0
        assert list(result.columns) == ["term", "count", "subset", "n"]

        result2 = top_ngrams(df, subset="negative", n=2, k=5)
        assert len(result2) == 0
        assert list(result2.columns) == ["term", "count", "subset", "n"]


# ---------------------------------------------------------------------
# Integration tests (using the fixture corpus pattern)
# ---------------------------------------------------------------------


class TestEdaIntegration:
    """End-to-end tests using the existing fixture corpus."""

    @pytest.fixture
    def fixture_df(self):
        """Load the synthetic fixture corpus."""
        from src.data import load_training_split
        from pathlib import Path
        fixture_root = Path(__file__).parent / "fixtures" / "aclImdb"
        return load_training_split(fixture_root)

    def test_class_balance_on_fixture(self, fixture_df):
        result = class_balance(fixture_df)
        assert len(result) == 2
        assert result["count"].sum() == len(fixture_df)

    def test_length_distributions_on_fixture(self, fixture_df):
        result = length_distributions(fixture_df)
        assert len(result) == len(fixture_df)
        assert all(result["word_count_raw"] >= 0)
        assert all(result["word_count_clean"] >= 0)

    def test_top_ngrams_on_fixture(self, fixture_df):
        result = top_ngrams(fixture_df, subset="positive", n=1, k=10)
        assert len(result) > 0
        assert all(result["subset"] == "positive")

    def test_stopwords_skipped_when_unavailable(self, fixture_df, monkeypatch):
        """When NLTK unavailable, stopword filtering is skipped."""
        import nltk.corpus
        mock_stopwords = MagicMock()
        mock_stopwords.words.side_effect = LookupError("not found")
        monkeypatch.setattr(nltk.corpus, "stopwords", mock_stopwords)
        monkeypatch.setattr(nltk, "download", lambda *args, **kwargs: None)

        # Reset state machine
        get_display_stopwords._attempted = False
        get_display_stopwords._cache = None

        stopset = get_display_stopwords()
        assert stopset is None

        # Should not raise, just skip filtering
        result = top_ngrams(
            fixture_df, subset="positive", n=1, k=5, stopwords=None
        )
        assert len(result) > 0

    def test_stopwords_provided_from_get_display_stopwords(self, fixture_df, monkeypatch):
        """Stopwords explicitly obtained from get_display_stopwords() are passed through."""
        import nltk.corpus
        mock_stopwords = MagicMock()
        mock_stopwords.words.return_value = ["the", "a", "an"]
        monkeypatch.setattr(nltk.corpus, "stopwords", mock_stopwords)

        get_display_stopwords._attempted = False
        get_display_stopwords._cache = None

        stopset = get_display_stopwords()
        assert stopset is not None

        result = top_ngrams(
            fixture_df, subset="positive", n=1, k=5, stopwords=stopset
        )
        assert len(result) > 0
        assert "the" not in set(result["term"])


# ---------------------------------------------------------------------
# Cleaning demonstration tests
# ---------------------------------------------------------------------


class TestCleaningBeforeAfter:
    """Tests for cleaning_before_after()."""

    def test_basic_output_structure(self):
        """Return dict has 'examples' and 'aggregate' keys."""
        df = pd.DataFrame({
            "review": ["Hello <br /> world", "Good movie", "Bad film"],
            "label": ["positive", "positive", "negative"],
        })
        result = cleaning_before_after(df)
        assert "examples" in result
        assert "aggregate" in result

    def test_examples_are_synthetic_not_from_input(self):
        """Examples must never contain actual input review text."""
        input_review = "This is a unique input review never seen before XYZ123"
        df = pd.DataFrame({
            "review": [input_review],
            "label": ["positive"],
        })
        result = cleaning_before_after(df)
        example_texts = " ".join(
            ex["raw"] + " " + ex["cleaned"] for ex in result["examples"]
        )
        assert input_review not in example_texts
        assert input_review not in result["examples"][0]["raw"]
        assert input_review not in result["examples"][0]["cleaned"]

    def test_examples_are_deterministic(self):
        """Repeated calls return identical examples."""
        df = pd.DataFrame({
            "review": ["Hello world"],
            "label": ["positive"],
        })
        r1 = cleaning_before_after(df)
        r2 = cleaning_before_after(df)
        assert r1["examples"] == r2["examples"]

    def test_examples_use_clean_text(self):
        """Examples must reflect clean_text() transformation."""
        df = pd.DataFrame({
            "review": ["Hello world"],
            "label": ["positive"],
        })
        result = cleaning_before_after(df)
        for ex in result["examples"]:
            from src.preprocess import clean_text
            assert ex["cleaned"] == clean_text(ex["raw"])

    def test_aggregate_counts(self):
        """Aggregate statistics must match manual calculation."""
        df = pd.DataFrame({
            "review": ["Hello <br /> world", "Good movie", "Bad"],
            "label": ["positive", "positive", "negative"],
        })
        result = cleaning_before_after(df)
        agg = result["aggregate"]
        assert agg["total_reviews"] == 3
        assert agg["raw_char_count"] > 0
        assert agg["cleaned_char_count"] > 0
        assert agg["chars_removed"] == agg["raw_char_count"] - agg["cleaned_char_count"]
        assert agg["changed_reviews"] >= 0
        assert agg["raw_token_count"] > 0
        assert agg["cleaned_token_count"] > 0
        assert agg["reviews_with_token_count_change"] >= 0

    def test_pct_chars_removed(self):
        """Percentage must be consistent with char counts."""
        df = pd.DataFrame({
            "review": ["Hello <br /> world", "Good movie"],
            "label": ["positive", "positive"],
        })
        result = cleaning_before_after(df)
        agg = result["aggregate"]
        if agg["raw_char_count"] > 0:
            expected_pct = agg["chars_removed"] / agg["raw_char_count"] * 100.0
            assert abs(agg["pct_chars_removed"] - expected_pct) < 0.0001

    def test_empty_dataframe_raises(self):
        df = pd.DataFrame(columns=["review", "label"])
        with pytest.raises(ValueError, match="empty"):
            cleaning_before_after(df)

    def test_missing_review_column_raises(self):
        df = pd.DataFrame({"label": ["positive"]})
        with pytest.raises(ValueError, match="Missing required column: 'review'"):
            cleaning_before_after(df)

    def test_none_review_value(self):
        """Non-string review values (None) are handled via clean_text contract."""
        df = pd.DataFrame({
            "review": ["good movie", None],
            "label": ["positive", "positive"],
        })
        result = cleaning_before_after(df)
        assert result["aggregate"]["total_reviews"] == 2
        assert result["aggregate"]["changed_reviews"] >= 0

    def test_nan_review_value(self):
        """Non-string review values (np.nan) are handled via clean_text contract."""
        df = pd.DataFrame({
            "review": ["good movie", np.nan],
            "label": ["positive", "positive"],
        })
        result = cleaning_before_after(df)
        assert result["aggregate"]["total_reviews"] == 2
        assert result["aggregate"]["changed_reviews"] >= 0

    def test_pandas_na_review_value(self):
        """Non-string review values (pd.NA) are handled via clean_text contract."""
        df = pd.DataFrame({
            "review": ["good movie", pd.NA],
            "label": ["positive", "positive"],
        })
        result = cleaning_before_after(df)
        assert result["aggregate"]["total_reviews"] == 2
        assert result["aggregate"]["changed_reviews"] >= 0

    def test_numeric_review_value(self):
        """Non-string review values (numeric) are handled via clean_text contract."""
        df = pd.DataFrame({
            "review": ["good movie", 42],
            "label": ["positive", "positive"],
        })
        result = cleaning_before_after(df)
        assert result["aggregate"]["total_reviews"] == 2
        assert result["aggregate"]["changed_reviews"] >= 0


# ---------------------------------------------------------------------
# Complete cleaning-effect aggregate statistics (approved plan §5.6)
# ---------------------------------------------------------------------


class TestCleaningAggregatesSection56:
    """The six §5.6 aggregate measurements, hand-computed on fully
    synthetic review text (tags, entities, both, and neither)."""

    def _corpus(self) -> pd.DataFrame:
        """Three synthetic reviews with hand-computable effects:

        r1 "a <br /> b"  (tag only):    raw len 10, cleaned "a b" len 3
        r2 "x &amp; y"   (entity only): raw len 9,  cleaned "x & y" len 5
        r3 "plain text"  (neither):     raw len 10, unchanged
        """
        return pd.DataFrame({
            "review": ["a <br /> b", "x &amp; y", "plain text"],
            "label": ["positive", "negative", "positive"],
        })

    def test_all_six_measurements_present(self):
        agg = cleaning_before_after(self._corpus())["aggregate"]
        for key in (
            "mean_chars_removed_per_review",
            "median_chars_removed_per_review",
            "mean_token_count_delta_per_review",
            "pct_reviews_with_html_tag",
            "pct_reviews_with_html_entity",
            "markup_share_of_raw_chars",
        ):
            assert key in agg, f"missing §5.6 aggregate: {key}"

    def test_mean_and_median_chars_removed_hand_computed(self):
        """Per-review characters removed: [7, 4, 0] -> mean 11/3,
        median 4."""
        agg = cleaning_before_after(self._corpus())["aggregate"]
        assert agg["mean_chars_removed_per_review"] == pytest.approx(
            11.0 / 3.0, abs=1e-4
        )
        assert agg["median_chars_removed_per_review"] == pytest.approx(
            4.0, abs=1e-4
        )

    def test_mean_token_count_delta_hand_computed(self):
        """Per-review token deltas under the approved §5.2 counting
        rules: r1 whitespace 4 - cleaned 2 = 2; r2 whitespace 3 -
        cleaned 2 ([x, y]; '&' excluded by [a-z']+) = 1; r3 2 - 2 = 0.
        Mean = 3/3 = 1."""
        agg = cleaning_before_after(self._corpus())["aggregate"]
        assert agg["mean_token_count_delta_per_review"] == pytest.approx(
            1.0, abs=1e-4
        )

    def test_tag_and_entity_percentages_hand_computed(self):
        agg = cleaning_before_after(self._corpus())["aggregate"]
        assert agg["pct_reviews_with_html_tag"] == pytest.approx(
            100.0 / 3.0, abs=1e-4
        )
        assert agg["pct_reviews_with_html_entity"] == pytest.approx(
            100.0 / 3.0, abs=1e-4
        )

    def test_markup_share_hand_computed(self):
        """Markup characters: "<br />" (6) + "&amp;" (5) = 11 of 29
        total raw characters."""
        agg = cleaning_before_after(self._corpus())["aggregate"]
        assert agg["markup_char_count"] == 11
        assert agg["markup_share_of_raw_chars"] == pytest.approx(
            11.0 / 29.0 * 100.0, abs=1e-4
        )

    def test_markup_share_is_not_total_character_reduction(self):
        """Markup size and total character reduction are distinct
        measures: entity decoding removes fewer characters than the
        markup it replaces ("&amp;" = 5 markup chars, 4 removed)."""
        agg = cleaning_before_after(self._corpus())["aggregate"]
        # Total reduction: 11 characters; markup: 11 characters — equal
        # here only by coincidence of this corpus's whitespace collapse
        # ("a <br /> b" -> "a b" removes 7 = 6 markup + 1 whitespace).
        # On an entity-only corpus the two must differ:
        entity_only = pd.DataFrame({
            "review": ["x &amp; y"],
            "label": ["positive"],
        })
        agg2 = cleaning_before_after(entity_only)["aggregate"]
        assert agg2["markup_char_count"] == 5
        assert agg2["chars_removed"] == 4
        assert agg2["markup_char_count"] != agg2["chars_removed"]

    def test_review_containing_both_tag_and_entity(self):
        df = pd.DataFrame({
            "review": ["tag <i> and &amp; entity together"],
            "label": ["positive"],
        })
        agg = cleaning_before_after(df)["aggregate"]
        assert agg["pct_reviews_with_html_tag"] == 100.0
        assert agg["pct_reviews_with_html_entity"] == 100.0
        # "<i>" (3) + "&amp;" (5) = 8 markup characters.
        assert agg["markup_char_count"] == 8

    def test_review_containing_neither(self):
        df = pd.DataFrame({
            "review": ["completely plain review text"],
            "label": ["negative"],
        })
        agg = cleaning_before_after(df)["aggregate"]
        assert agg["pct_reviews_with_html_tag"] == 0.0
        assert agg["pct_reviews_with_html_entity"] == 0.0
        assert agg["markup_char_count"] == 0
        assert agg["markup_share_of_raw_chars"] == 0.0
        assert agg["mean_chars_removed_per_review"] == 0.0
        assert agg["mean_token_count_delta_per_review"] == 0.0

    def test_all_empty_reviews_zero_denominators_are_safe(self):
        """Documented convention: zero denominators yield 0.0, not an
        error (no fabrication — an empty corpus genuinely removes
        nothing)."""
        df = pd.DataFrame({
            "review": ["", "", ""],
            "label": ["positive", "positive", "negative"],
        })
        agg = cleaning_before_after(df)["aggregate"]
        assert agg["raw_char_count"] == 0
        assert agg["pct_chars_removed"] == 0.0
        assert agg["markup_share_of_raw_chars"] == 0.0
        assert agg["mean_chars_removed_per_review"] == 0.0
        assert agg["pct_reviews_with_html_tag"] == 0.0
        assert agg["pct_reviews_with_html_entity"] == 0.0

    def test_numeric_entity_and_quotations_detected(self):
        """The plan's entity pattern `&[a-z#0-9]+;` also covers numeric
        entities such as &#39;."""
        df = pd.DataFrame({
            "review": ["it&#39;s fine &quot;today&quot;"],
            "label": ["positive"],
        })
        agg = cleaning_before_after(df)["aggregate"]
        assert agg["pct_reviews_with_html_entity"] == 100.0
        # "&#39;" (5) + "&quot;" x2 (6 each) = 17 markup characters.
        assert agg["markup_char_count"] == 17

    def test_aggregates_consistent_with_length_distributions(self):
        """mean_token_count_delta_per_review equals the mean of
        word_count_raw - word_count_clean from length_distributions
        (same approved counting rules in both modules)."""
        df = self._corpus()
        agg = cleaning_before_after(df)["aggregate"]
        per_review = length_distributions(df)
        expected = float(
            (
                per_review["word_count_raw"]
                - per_review["word_count_clean"]
            ).mean()
        )
        assert agg["mean_token_count_delta_per_review"] == (
            pytest.approx(expected, abs=1e-4)
        )


# ---------------------------------------------------------------------
# Markup span-union tests (T5 final defect correction 1)
# ---------------------------------------------------------------------


class TestMarkupSpanUnion:
    """_markup_char_count() counts the UNION of tag and entity match
    spans (overlapping and adjacent intervals merged), so an entity
    nested inside an HTML tag is counted exactly once — never twice.

    Detection definitions (unchanged, plan §5.6, on ORIGINAL raw text):
    tag `<[^>]+>`, entity `&[a-z#0-9]+;`.
    """

    def test_regression_entity_inside_tag_expected_21(self):
        """The audit's regression case: "<a title='&amp;'>x</a>".

        Tag spans: [0, 17) ("<a title='&amp;'>") and [18, 22) ("</a>");
        the entity span [10, 15) ("&amp;") lies INSIDE the first tag
        span, so the merged union length is 17 + 4 = 21 — NOT the
        independent sum 21 + 5 = 26 that double-counts the entity.
        """
        assert _markup_char_count("<a title='&amp;'>x</a>") == 21

    def test_tags_only(self):
        # "<br />" (6) + "<i>" (3) + "</i>" (4), no overlap.
        assert _markup_char_count("a <br /> <i>ok</i> b") == 13

    def test_entities_only(self):
        # "&amp;" (5) + "&#39;" x2 (5 each) = 15, no overlap.
        assert _markup_char_count("x &amp; y &#39;z&#39;") == 15

    def test_tags_and_entities_in_separate_locations(self):
        # "<i>" (3) + "</i>" (4) + "&amp;" (5) = 12, disjoint spans.
        assert _markup_char_count("w <i>q</i> &amp; r") == 12

    def test_entity_inside_tag_not_double_counted(self):
        # Whole string is one tag span; the nested entity adds nothing.
        assert _markup_char_count("<a title=&amp;>") == len("<a title=&amp;>")

    def test_neither_tags_nor_entities(self):
        assert _markup_char_count("completely plain text") == 0

    def test_adjacent_tag_spans_merge(self):
        # "<b>" [0,3) and "</b>" [3,7) are adjacent: merged union is
        # the whole 7-character string.
        assert _markup_char_count("<b></b>") == 7
        assert _merge_intervals([(0, 3), (3, 7)]) == [(0, 7)]

    def test_merge_intervals_nested(self):
        assert _merge_intervals([(0, 17), (10, 15)]) == [(0, 17)]

    def test_merge_intervals_disjoint_and_empty(self):
        assert _merge_intervals([(0, 3), (5, 9), (2, 4)]) == [(0, 4), (5, 9)]
        assert _merge_intervals([]) == []

    def test_markup_never_exceeds_text_length(self):
        """Overlapping matches cannot inflate the count beyond the
        mathematically valid range: markup_char_count <= len(text)
        (hence the markup share can never exceed 100%)."""
        cases = [
            "<a title='&amp;'>x</a>",
            "<a title=&amp;>",           # old impl: 17+5=22 > len 17
            "<&amp;&amp;>",              # old impl: 12+10=22 > len 12
            "<x &quot='&#39;&#39;'>y",   # nested numeric entities
        ]
        for text in cases:
            assert _markup_char_count(text) <= len(text), (
                f"markup exceeds text length for {text!r}"
            )

    def test_markup_share_never_exceeds_100_percent(self):
        """End-to-end through cleaning_before_after: a corpus made of
        tag-nested entities must report a share within [0, 100]."""
        df = pd.DataFrame({
            "review": [
                "<a title='&amp;'>x</a>",
                "<link rel='&gt;&lt;'/> text &amp; more",
            ],
            "label": ["positive", "negative"],
        })
        agg = cleaning_before_after(df)["aggregate"]
        assert 0.0 <= agg["markup_share_of_raw_chars"] <= 100.0
        assert agg["markup_char_count"] <= agg["raw_char_count"]

    def test_aggregate_markup_union_hand_computed(self):
        """The regression case through the full aggregate: one review
        "<a title='&amp;'>x</a>" has 21 union markup characters of 22
        raw characters (share = 21/22)."""
        df = pd.DataFrame({
            "review": ["<a title='&amp;'>x</a>"],
            "label": ["positive"],
        })
        agg = cleaning_before_after(df)["aggregate"]
        assert agg["markup_char_count"] == 21
        assert agg["markup_share_of_raw_chars"] == pytest.approx(
            21.0 / 22.0 * 100.0, abs=1e-4
        )

    def test_detection_definitions_unchanged(self):
        """Spans come from the two plan §5.6 patterns applied to the
        original raw text (kept documented and unchanged)."""
        text = "a <br /> b &amp; c"
        spans = _markup_spans(text)
        assert (2, 8) in spans          # "<br />"
        assert (11, 16) in spans        # "&amp;"
        assert len(spans) == 2


# ---------------------------------------------------------------------
# Rating distribution tests
# ---------------------------------------------------------------------


class TestRatingDistribution:
    """Tests for rating_distribution()."""

    def _make_rating_df(self):
        """Create a synthetic rating DataFrame."""
        return pd.DataFrame({
            "review": [
                "great film", "okay movie", "terrible", "bad",
                "awesome", "not bad", "excellent", "poor",
            ],
            "label": [
                "positive", "negative", "negative", "negative",
                "positive", "negative", "positive", "negative",
            ],
            "rating": [9, 4, 2, 1, 10, 3, 8, 2],
        })

    def test_basic_output_structure(self):
        df = self._make_rating_df()
        result = rating_distribution(df)
        assert list(result.columns) == ["rating", "label", "count"]
        assert len(result) == 20  # 10 ratings × 2 labels

    def test_all_ratings_present(self):
        df = self._make_rating_df()
        result = rating_distribution(df)
        assert sorted(result["rating"].unique()) == list(range(1, 11))

    def test_both_labels_present(self):
        df = self._make_rating_df()
        result = rating_distribution(df)
        assert sorted(result["label"].unique()) == ["negative", "positive"]

    def test_ordering(self):
        df = self._make_rating_df()
        result = rating_distribution(df)
        # Ordered by rating ascending, then negative before positive
        ratings = list(result["rating"])
        labels = list(result["label"])
        for i in range(len(ratings) - 1):
            if ratings[i] == ratings[i + 1]:
                assert labels[i] == "negative" and labels[i + 1] == "positive"

    def test_zero_count_combinations(self):
        """Ratings with no data must still appear with count 0."""
        df = pd.DataFrame({
            "review": ["great movie"],
            "label": ["positive"],
            "rating": [10],
        })
        result = rating_distribution(df)
        # Rating 10, negative should have count 0
        row = result[(result["rating"] == 10) & (result["label"] == "negative")]
        assert len(row) == 1
        assert row.iloc[0]["count"] == 0
        # Rating 10, positive should have count 1
        row = result[(result["rating"] == 10) & (result["label"] == "positive")]
        assert len(row) == 1
        assert row.iloc[0]["count"] == 1

    def test_valid_negative_ratings_1_to_4(self):
        df = pd.DataFrame({
            "review": ["bad", "worse", "terrible", "awful"],
            "label": ["negative", "negative", "negative", "negative"],
            "rating": [1, 2, 3, 4],
        })
        result = rating_distribution(df)
        assert len(result) > 0

    def test_valid_positive_ratings_7_to_10(self):
        df = pd.DataFrame({
            "review": ["good", "great", "excellent", "amazing"],
            "label": ["positive", "positive", "positive", "positive"],
            "rating": [7, 8, 9, 10],
        })
        result = rating_distribution(df)
        assert len(result) > 0

    def test_missing_rating_column_raises(self):
        df = pd.DataFrame({
            "review": ["good movie"],
            "label": ["positive"],
        })
        with pytest.raises(ValueError, match="Missing required column: 'rating'"):
            rating_distribution(df)

    def test_missing_label_column_raises(self):
        df = pd.DataFrame({
            "review": ["good movie"],
            "rating": [8],
        })
        with pytest.raises(ValueError, match="Missing required column: 'label'"):
            rating_distribution(df)

    def test_empty_dataframe_raises(self):
        df = pd.DataFrame(columns=["rating", "label", "review"])
        with pytest.raises(ValueError, match="empty"):
            rating_distribution(df)

    def test_null_rating_raises(self):
        df = pd.DataFrame({
            "review": ["good movie"],
            "label": ["positive"],
            "rating": [pd.NA],
        })
        with pytest.raises(ValueError, match="Invalid rating"):
            rating_distribution(df)

    def test_non_integer_rating_raises(self):
        df = pd.DataFrame({
            "review": ["good movie"],
            "label": ["positive"],
            "rating": [3.5],
        })
        with pytest.raises(ValueError, match="Invalid rating"):
            rating_distribution(df)

    def test_rating_out_of_range_raises(self):
        df = pd.DataFrame({
            "review": ["good movie"],
            "label": ["positive"],
            "rating": [11],
        })
        with pytest.raises(ValueError, match="Invalid rating"):
            rating_distribution(df)

    def test_rating_zero_raises(self):
        df = pd.DataFrame({
            "review": ["good movie"],
            "label": ["positive"],
            "rating": [0],
        })
        with pytest.raises(ValueError, match="Invalid rating"):
            rating_distribution(df)

    def test_bool_rating_raises(self):
        df = pd.DataFrame({
            "review": ["good movie"],
            "label": ["positive"],
            "rating": [True],
        })
        with pytest.raises(ValueError, match="Invalid rating"):
            rating_distribution(df)

    def test_positive_rating_1_to_6_raises(self):
        """Positive label with rating 1-6 is a violation."""
        for rating in range(1, 7):
            df = pd.DataFrame({
                "review": ["good movie"],
                "label": ["positive"],
                "rating": [rating],
            })
            with pytest.raises(ValueError, match="Rating/label violations"):
                rating_distribution(df)

    def test_negative_rating_5_to_10_raises(self):
        """Negative label with rating 5-10 is a violation."""
        for rating in range(5, 11):
            df = pd.DataFrame({
                "review": ["bad movie"],
                "label": ["negative"],
                "rating": [rating],
            })
            with pytest.raises(ValueError, match="Rating/label violations"):
                rating_distribution(df)

    def test_rating_5_is_violation(self):
        """Rating 5 is a violation regardless of label."""
        for label in ["positive", "negative"]:
            df = pd.DataFrame({
                "review": ["movie"],
                "label": [label],
                "rating": [5],
            })
            with pytest.raises(ValueError, match="Rating/label violations"):
                rating_distribution(df)

    def test_rating_6_is_violation(self):
        """Rating 6 is a violation regardless of label."""
        for label in ["positive", "negative"]:
            df = pd.DataFrame({
                "review": ["movie"],
                "label": [label],
                "rating": [6],
            })
            with pytest.raises(ValueError, match="Rating/label violations"):
                rating_distribution(df)

    def test_invalid_label_raises(self):
        df = pd.DataFrame({
            "review": ["good movie"],
            "label": ["neutral"],
            "rating": [8],
        })
        with pytest.raises(ValueError, match="Invalid label"):
            rating_distribution(df)

    def test_deterministic_output(self):
        """Repeated calls return identical output."""
        df = self._make_rating_df()
        r1 = rating_distribution(df)
        r2 = rating_distribution(df)
        pd.testing.assert_frame_equal(r1, r2)


# ---------------------------------------------------------------------
# Duplicate audit tests (T4 corrected; review fixes R1-R7)
# ---------------------------------------------------------------------

import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import eda as eda_module
from src.eda import (
    _batch_minhash_signatures,
    _candidate_pairs,
    _clusters_from_pairs,
    _exact_duplicate_groups,
    _jaccard,
    _lsh_band_keys,
    _minhash_signature,
    _mod_add,
    _mod_mul,
    _permutation_parameters,
    _shingle_hashes,
    _tokenize,
    _validate_duplicate_config,
    _vectorized_modmul_add,
    _vectorized_modmul_add_split,
    duplicate_audit_train,
)
from src.config import (
    DUPLICATE_HASH_SEED,
    DUPLICATE_JACCARD_THRESHOLD,
    DUPLICATE_LSH_BANDS,
    DUPLICATE_LSH_ROWS_PER_BAND,
    DUPLICATE_MINHASH_PERMUTATIONS,
    DUPLICATE_SHINGLE_SIZE,
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
)


def _letter_tokens(count, prefix):
    """Generate ``count`` distinct [a-z']+ letter tokens for synthetic docs.

    Distinctness matters: tokens must survive the ``[a-z']+`` tokenizer
    unchanged (no digits, no punctuation), so index i is encoded in
    base-26 letters.
    """
    def encode(i):
        chars = []
        while True:
            chars.append(chr(ord("a") + i % 26))
            i //= 26
            if i == 0:
                return "".join(reversed(chars))
    return [prefix + encode(i) for i in range(count)]


def _independent_shingle_set(text):
    """Test-side 5-gram shingle set, re-implemented from the approved
    plan §6.2 spec (clean text, [a-z']+ tokens, single-space join) —
    deliberately NOT imported from src.eda so expectations are
    independent of the implementation under test."""
    tokens = re.findall(r"[a-z']+", text.lower())
    if len(tokens) < DUPLICATE_SHINGLE_SIZE:
        return set()
    return {
        " ".join(tokens[i : i + DUPLICATE_SHINGLE_SIZE])
        for i in range(len(tokens) - DUPLICATE_SHINGLE_SIZE + 1)
    }


def _independent_jaccard(text_a, text_b):
    set_a = _independent_shingle_set(text_a)
    set_b = _independent_shingle_set(text_b)
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def _transitive_docs():
    """A-B-C chain with independently computed Jaccard values.

    A and B share a 188-token prefix (J >= 0.8), B and C share the B
    head and tail (J >= 0.8), while A and C differ in both regions
    (J < 0.8): A-C is a below-threshold transitive pair.
    """
    doc_a = " ".join(_letter_tokens(200, "a"))
    doc_b = " ".join(_letter_tokens(188, "a") + _letter_tokens(12, "b"))
    doc_c = " ".join(
        _letter_tokens(12, "c")
        + _letter_tokens(188, "a")[12:]
        + _letter_tokens(12, "b")
    )
    return doc_a, doc_b, doc_c


def _high_similarity_pair():
    """Two 200-token documents differing in the last 5 tokens:
    independently computed Jaccard = 191/201 >= 0.95."""
    base = _letter_tokens(200, "d")
    doc_p = " ".join(base)
    doc_q = " ".join(base[:195] + _letter_tokens(5, "e"))
    return doc_p, doc_q


def _candidate_only_pair():
    """Two documents whose true Jaccard is below 0.8 (~0.792) but which
    still collide in at least one LSH band with the fixed project seed
    (verified deterministically): a candidate pair that must NOT be
    verified and must NOT appear as a duplicate finding."""
    doc_b = " ".join(_letter_tokens(188, "a") + _letter_tokens(12, "b"))
    doc_cw = " ".join(
        _letter_tokens(12, "c")
        + _letter_tokens(176, "a")[12:]
        + _letter_tokens(12, "b")
    )
    return doc_b, doc_cw


def _same_shingle_set_pair():
    """Two DIFFERENT strings whose 5-gram shingle sets are identical
    (cyclic 5-token block repeated): Jaccard 1.0, byte-different text.
    These must be near duplicates and NOT exact duplicates (R1)."""
    block = ["aa", "bb", "cc", "dd", "ee"]
    text_1 = " ".join(block * 5)
    text_2 = " ".join((block[1:] + block[:1]) * 5)
    assert text_1 != text_2
    return text_1, text_2


class TestExactDuplicates:
    """R1: independent exact-duplicate detection over cleaned text."""

    def test_html_case_whitespace_variants_single_group(self):
        reviews = [
            "Great  MOVIE<br />",        # entity/tag/case/spacing variants
            "great movie",
            "GREAT\n\nmovie  ",
            "&lt;br /&gt;great movie",   # entity-encoded tag, decoded then stripped
            "a totally different long enough review with plenty of tokens here",
        ]
        df = pd.DataFrame({
            "review": reviews,
            "label": [POSITIVE_LABEL, NEGATIVE_LABEL, POSITIVE_LABEL, NEGATIVE_LABEL, POSITIVE_LABEL],
        })
        result = duplicate_audit_train(df)
        exact = result["exact"]
        assert len(exact) == 1
        assert exact.loc[0, "size"] == 4
        assert exact.loc[0, "row_indices"] == [0, 1, 2, 3]
        assert exact.loc[0, "labels"] == [POSITIVE_LABEL, NEGATIVE_LABEL, POSITIVE_LABEL, NEGATIVE_LABEL]
        assert bool(exact.loc[0, "cross_label"]) is True

    def test_three_identical_reviews_one_group_of_size_three(self):
        text = "this movie was a wonderful surprise from start to finish"
        df = pd.DataFrame({
            "review": [text, text, text, "unrelated filler review with other content entirely"],
            "label": [POSITIVE_LABEL] * 4,
        })
        result = duplicate_audit_train(df)
        assert len(result["exact"]) == 1
        assert result["exact"].loc[0, "size"] == 3
        assert result["exact"].loc[0, "row_indices"] == [0, 1, 2]

    def test_duplicated_row_count_is_size_minus_one(self):
        text_x = "one exact duplicate line for the audit to find right here"
        text_y = "another exact duplicate line for the audit right here now"
        df = pd.DataFrame({
            "review": [text_x, text_x, text_x, text_y, text_y, "a unique long review with many tokens in it indeed"],
            "label": [POSITIVE_LABEL] * 6,
        })
        result = duplicate_audit_train(df)
        assert result["exact"]["size"].tolist() == [3, 2]
        assert result["summary"]["exact_duplicated_row_count"] == (3 - 1) + (2 - 1)

    def test_cross_label_exact_group_detected(self):
        text = "an exact duplicate that carries both approved labels now"
        df = pd.DataFrame({
            "review": [text, text],
            "label": [POSITIVE_LABEL, NEGATIVE_LABEL],
        })
        result = duplicate_audit_train(df)
        assert len(result["exact"]) == 1
        assert bool(result["exact"].loc[0, "cross_label"]) is True
        assert result["summary"]["cross_label_exact_group_count"] == 1

    def test_same_label_group_not_cross_label(self):
        text = "an exact duplicate that carries one approved label only"
        df = pd.DataFrame({
            "review": [text, text],
            "label": [POSITIVE_LABEL, POSITIVE_LABEL],
        })
        result = duplicate_audit_train(df)
        assert bool(result["exact"].loc[0, "cross_label"]) is False
        assert result["summary"]["cross_label_exact_group_count"] == 0

    def test_different_text_same_shingle_set_not_exact_duplicates(self):
        text_1, text_2 = _same_shingle_set_pair()
        assert _independent_shingle_set(text_1) == _independent_shingle_set(text_2)
        assert _independent_jaccard(text_1, text_2) == 1.0
        df = pd.DataFrame({"review": [text_1, text_2], "label": [POSITIVE_LABEL, POSITIVE_LABEL]})
        result = duplicate_audit_train(df)
        # Not exact duplicates (different bytes), despite J = 1.0 ...
        assert len(result["exact"]) == 0
        # ... but certainly near duplicates.
        assert result["summary"]["near_cluster_count"] == 1
        assert result["near"].loc[0, "row_indices"] == [0, 1]
        assert result["near"].loc[0, "min_jaccard"] == pytest.approx(1.0)

    def test_identical_reviews_shorter_than_five_tokens_detected_exactly(self):
        df = pd.DataFrame({
            "review": ["hi there", "hi there", "a long enough review with plenty of words for shingles here"],
            "label": [POSITIVE_LABEL, NEGATIVE_LABEL, POSITIVE_LABEL],
        })
        result = duplicate_audit_train(df)
        assert len(result["exact"]) == 1
        assert result["exact"].loc[0, "row_indices"] == [0, 1]
        assert bool(result["exact"].loc[0, "cross_label"]) is True

    def test_empty_cleaned_strings_detected_by_exact_pass(self):
        df = pd.DataFrame({
            "review": ["", "<br/>", "a real review with enough tokens for shingling yes"],
            "label": [POSITIVE_LABEL, NEGATIVE_LABEL, POSITIVE_LABEL],
        })
        result = duplicate_audit_train(df)
        assert len(result["exact"]) == 1
        assert result["exact"].loc[0, "row_indices"] == [0, 1]

    def test_exact_stage_has_no_minimum_length(self):
        df = pd.DataFrame({
            "review": ["tiny text"] * 5,
            "label": [POSITIVE_LABEL] * 5,
        })
        result = duplicate_audit_train(df)
        assert len(result["exact"]) == 1
        assert result["exact"].loc[0, "size"] == 5
        # Everything is an exact-group member: near stage sees nothing.
        assert result["summary"]["near_cluster_count"] == 0
        assert result["summary"]["near_analysis_document_count"] == 0

    def test_exact_group_ordering_labels_and_ids(self):
        text_a = "first distinct exact duplicate text with enough words now"
        text_b = "second distinct exact duplicate text with other words"
        df = pd.DataFrame({
            "review": [
                "unique opener review with a good number of tokens inside",
                text_b,
                "unique middle review with a good number of tokens inside",
                text_b,
                text_a,
                text_a,
            ],
            "label": [POSITIVE_LABEL, NEGATIVE_LABEL, POSITIVE_LABEL, NEGATIVE_LABEL, POSITIVE_LABEL, NEGATIVE_LABEL],
        })
        result = duplicate_audit_train(df)
        exact = result["exact"]
        assert exact["group_id"].tolist() == [0, 1]
        # Groups ordered by first member occurrence; members ascending.
        assert exact.loc[0, "row_indices"] == [1, 3]
        assert exact.loc[1, "row_indices"] == [4, 5]
        for _, row in exact.iterrows():
            for row_index, label in zip(row["row_indices"], row["labels"]):
                assert df["label"].iloc[row_index] == label

    def test_all_identical_reviews_one_group(self):
        text = " ".join(_letter_tokens(40, "g"))
        df = pd.DataFrame({"review": [text] * 6, "label": [POSITIVE_LABEL] * 6})
        result = duplicate_audit_train(df)
        assert len(result["exact"]) == 1
        assert result["exact"].loc[0, "size"] == 6
        assert result["summary"]["exact_duplicated_row_count"] == 5

    def test_exact_pass_is_independent_of_near_stage(self):
        # Every review is short: the near stage has no input at all, yet
        # the exact pass still produces its full result (R1
        # independence, exercised at the extreme).
        df = pd.DataFrame({
            "review": ["aa bb", "aa bb", "cc dd ee", "cc dd ee"],
            "label": [POSITIVE_LABEL, POSITIVE_LABEL, NEGATIVE_LABEL, NEGATIVE_LABEL],
        })
        result = duplicate_audit_train(df)
        assert result["summary"]["exact_duplicate_group_count"] == 2
        assert result["summary"]["near_analysis_document_count"] == 0
        assert result["summary"]["lsh_candidate_pair_count"] == 0

    def test_exact_duplicate_groups_unit_function(self):
        groups = _exact_duplicate_groups(["x", "x", "y", "", ""])
        assert groups == [[0, 1], [3, 4]]
        assert _exact_duplicate_groups(["a", "b", "c"]) == []
        assert _exact_duplicate_groups([]) == []

    def test_non_string_reviews_follow_existing_cleaner_contract(self):
        # clean_text coerces non-strings with str(): None -> "None" ->
        # "none"; 123 -> "123"; nan -> "nan". Two None reviews therefore
        # clean to the same string and are exact duplicates.
        df = pd.DataFrame({
            "review": [None, None, 123, float("nan"), "a normal review with plenty of words to shingle"],
            "label": [POSITIVE_LABEL] * 5,
        })
        result = duplicate_audit_train(df)
        assert len(result["exact"]) == 1
        assert result["exact"].loc[0, "row_indices"] == [0, 1]


class TestNearDuplicates:
    """R3/R6/R7: near-duplicate detection, verification and exclusion."""

    def test_high_similarity_pair_detected_end_to_end(self):
        doc_p, doc_q = _high_similarity_pair()
        # Independently computed Jaccard >= 0.95 (R7 requirement).
        assert _independent_jaccard(doc_p, doc_q) >= 0.95
        df = pd.DataFrame({"review": [doc_p, doc_q], "label": [POSITIVE_LABEL, POSITIVE_LABEL]})
        result = duplicate_audit_train(df)
        assert result["summary"]["near_cluster_count"] == 1
        near = result["near"]
        assert near.loc[0, "row_indices"] == [0, 1]
        assert near.loc[0, "min_jaccard"] == pytest.approx(_independent_jaccard(doc_p, doc_q))
        assert near.loc[0, "mean_jaccard"] == pytest.approx(_independent_jaccard(doc_p, doc_q))

    def test_clearly_dissimilar_pair_not_accepted(self):
        doc_1 = " ".join(_letter_tokens(120, "h"))
        doc_2 = " ".join(_letter_tokens(120, "i"))
        assert _independent_jaccard(doc_1, doc_2) <= 0.3
        df = pd.DataFrame({"review": [doc_1, doc_2], "label": [POSITIVE_LABEL, NEGATIVE_LABEL]})
        result = duplicate_audit_train(df)
        assert result["summary"]["near_cluster_count"] == 0
        assert result["summary"]["jaccard_verified_pair_count"] == 0

    def test_jaccard_boundary_below_threshold_0_79(self):
        # |A n B| = 79, |A u B| = 100  ->  J = 0.79 exactly.
        shared = set(range(79))
        set_a = shared | set(range(79, 89))     # 10 unique
        set_b = shared | set(range(89, 100))    # 11 unique
        value = _jaccard(set_a, set_b)
        assert value == pytest.approx(0.79)
        assert value < DUPLICATE_JACCARD_THRESHOLD

    def test_jaccard_boundary_at_threshold_0_80(self):
        # |A n B| = 4, |A u B| = 5  ->  J = 0.8 exactly; acceptance is
        # inclusive, so 0.80 is accepted (verified at the accept rule).
        set_a = {1, 2, 3, 4}
        set_b = {1, 2, 3, 4, 5}
        value = _jaccard(set_a, set_b)
        assert value == pytest.approx(DUPLICATE_JACCARD_THRESHOLD)
        assert value >= DUPLICATE_JACCARD_THRESHOLD

    def test_candidate_pairs_and_verified_pairs_tested_separately(self):
        # A below-threshold pair that still collides in an LSH band with
        # the fixed seed: exactly one candidate, zero verified pairs,
        # zero reported duplicates. Candidate counts must never be
        # presented as detected duplicates (R4/R7).
        doc_b, doc_cw = _candidate_only_pair()
        assert 0.5 < _independent_jaccard(doc_b, doc_cw) < DUPLICATE_JACCARD_THRESHOLD
        df = pd.DataFrame({"review": [doc_b, doc_cw], "label": [POSITIVE_LABEL, POSITIVE_LABEL]})
        result = duplicate_audit_train(df)
        summary = result["summary"]
        assert summary["lsh_candidate_pair_count"] >= 1
        assert summary["jaccard_verified_pair_count"] == 0
        assert summary["near_cluster_count"] == 0
        assert len(result["near"]) == 0

    def test_verified_pairs_accepted_only_above_threshold(self):
        doc_p, doc_q = _high_similarity_pair()
        doc_1 = " ".join(_letter_tokens(120, "h"))
        doc_2 = " ".join(_letter_tokens(120, "i"))
        df = pd.DataFrame({
            "review": [doc_p, doc_q, doc_1, doc_2],
            "label": [POSITIVE_LABEL] * 4,
        })
        result = duplicate_audit_train(df)
        summary = result["summary"]
        assert summary["lsh_candidate_pair_count"] >= 1
        assert summary["jaccard_verified_pair_count"] == 1
        assert summary["near_cluster_count"] == 1
        assert result["near"].loc[0, "row_indices"] == [0, 1]

    def test_short_document_exclusion_count_correct(self):
        long_a = " ".join(_letter_tokens(200, "j"))
        long_b = " ".join(_letter_tokens(188, "j") + _letter_tokens(12, "k"))
        df = pd.DataFrame({
            "review": ["so tiny"] * 20 + [long_a, long_b],
            "label": [POSITIVE_LABEL] * 22,
        })
        result = duplicate_audit_train(df)
        summary = result["summary"]
        assert summary["short_document_exclusion_count"] == 20
        assert summary["near_analysis_document_count"] == 2
        # Short documents must not pollute candidate generation (R6):
        # the only candidate pair is the two long documents.
        assert summary["lsh_candidate_pair_count"] == 1
        assert result["near"].loc[0, "row_indices"] == [20, 21]

    def test_short_docs_still_eligible_for_exact_pass(self):
        df = pd.DataFrame({
            "review": ["one two", "one two", "aa bb cc dd ee ff"],
            "label": [POSITIVE_LABEL, NEGATIVE_LABEL, POSITIVE_LABEL],
        })
        result = duplicate_audit_train(df)
        assert result["summary"]["short_document_exclusion_count"] == 2
        assert len(result["exact"]) == 1
        assert result["exact"].loc[0, "row_indices"] == [0, 1]
        assert result["summary"]["near_analysis_document_count"] == 1

    def test_cross_label_near_cluster_detected(self):
        doc_p, doc_q = _high_similarity_pair()
        df = pd.DataFrame({"review": [doc_p, doc_q], "label": [POSITIVE_LABEL, NEGATIVE_LABEL]})
        result = duplicate_audit_train(df)
        assert len(result["near"]) == 1
        assert bool(result["near"].loc[0, "cross_label"]) is True
        assert result["summary"]["cross_label_near_cluster_count"] == 1

    def test_exact_and_near_membership_disjoint(self):
        # R3: strict exclusion. Rows 0/1 are an exact group; row 2 is
        # near-identical to them; row 3 is near-identical to row 2.
        doc_a, doc_b, doc_c = _transitive_docs()
        df = pd.DataFrame({
            "review": [doc_a, doc_a, doc_c, doc_b],
            "label": [POSITIVE_LABEL, NEGATIVE_LABEL, POSITIVE_LABEL, POSITIVE_LABEL],
        })
        result = duplicate_audit_train(df)
        assert len(result["exact"]) == 1
        assert result["exact"].loc[0, "row_indices"] == [0, 1]
        exact_members = set(result["exact"]["row_indices"].sum())
        for _, row in result["near"].iterrows():
            assert set(row["row_indices"]).isdisjoint(exact_members)
        union_all = set()
        for _, row in result["near"].iterrows():
            union_all.update(row["row_indices"])
        assert exact_members.isdisjoint(union_all)

    def test_exact_member_cannot_reenter_near_via_another_member(self):
        # The R3 hazard: merely removing exact edges would let the
        # exact pair reappear in a near cluster through a third similar
        # document. Strict exclusion prevents that.
        doc_a, doc_b, doc_c = _transitive_docs()
        df = pd.DataFrame({
            "review": [doc_a, doc_a, doc_c, doc_b],
            "label": [POSITIVE_LABEL] * 4,
        })
        result = duplicate_audit_train(df)
        near_indices = [i for _, row in result["near"].iterrows() for i in row["row_indices"]]
        assert 0 not in near_indices
        assert 1 not in near_indices


class TestMinHashInternals:
    """R5/R7: MinHash parameter and signature invariants."""

    def test_signature_length_is_128(self):
        hashes = _shingle_hashes(_letter_tokens(30, "m"), DUPLICATE_SHINGLE_SIZE)
        a, b = _permutation_parameters(DUPLICATE_MINHASH_PERMUTATIONS, DUPLICATE_HASH_SEED)
        signature = _minhash_signature(hashes, a, b)
        assert len(signature) == 128
        assert signature.shape == (128,)

    def test_identical_shingle_sets_identical_signatures(self):
        tokens = _letter_tokens(50, "n")
        a, b = _permutation_parameters(DUPLICATE_MINHASH_PERMUTATIONS, DUPLICATE_HASH_SEED)
        sig_1 = _minhash_signature(_shingle_hashes(tokens, 5), a, b)
        sig_2 = _minhash_signature(_shingle_hashes(list(tokens), 5), a, b)
        np.testing.assert_array_equal(sig_1, sig_2)

    def test_same_seed_identical_permutation_parameters(self):
        a_1, b_1 = _permutation_parameters(128, DUPLICATE_HASH_SEED)
        a_2, b_2 = _permutation_parameters(128, DUPLICATE_HASH_SEED)
        np.testing.assert_array_equal(a_1, a_2)
        np.testing.assert_array_equal(b_1, b_2)

    def test_different_seed_different_permutation_parameters(self):
        a_1, _ = _permutation_parameters(128, 42)
        a_2, _ = _permutation_parameters(128, 43)
        assert not np.array_equal(a_1, a_2)

    def test_permutation_parameter_ranges(self):
        prime = 2**61 - 1
        a, b = _permutation_parameters(128, DUPLICATE_HASH_SEED)
        assert np.all(a >= 1) and np.all(a < prime)
        assert np.all(a % 2 == 1)         # a_i odd (plan §6.2)
        assert np.all(b >= 0) and np.all(b < prime)

    def test_config_consistency_bands_times_rows_equals_permutations(self):
        assert DUPLICATE_LSH_BANDS * DUPLICATE_LSH_ROWS_PER_BAND == DUPLICATE_MINHASH_PERMUTATIONS
        assert DUPLICATE_MINHASH_PERMUTATIONS == 128

    def test_permutation_parameters_drawn_once_per_audit_and_reused(self):
        # R5.1: one default_rng draw per audit, not one per document.
        real_default_rng = np.random.default_rng
        calls = []

        def spy(seed):
            calls.append(seed)
            return real_default_rng(seed)

        doc_a, doc_b, doc_c = _transitive_docs()
        df = pd.DataFrame({"review": [doc_a, doc_b, doc_c], "label": [POSITIVE_LABEL] * 3})
        eda_module.np.random.default_rng = spy
        try:
            duplicate_audit_train(df)
        finally:
            eda_module.np.random.default_rng = real_default_rng
        assert calls == [DUPLICATE_HASH_SEED]

    def test_vectorized_modmul_matches_bigint_reference_randomized(self):
        # R5.7/R7: >= 10,000 randomized cases against the Python
        # big-integer reference, using the real parameter shapes.
        prime = 2**61 - 1
        a, b = _permutation_parameters(DUPLICATE_MINHASH_PERMUTATIONS, DUPLICATE_HASH_SEED)
        rng = np.random.default_rng(2026)
        xs = rng.integers(0, prime, size=10_000, dtype=np.int64)
        idx = rng.integers(0, DUPLICATE_MINHASH_PERMUTATIONS, size=10_000)
        got = _vectorized_modmul_add(a[idx], b[idx], xs)
        expected = np.array(
            [(int(a[i]) * int(x) + int(b[i])) % prime for i, x in zip(idx, xs)]
        )
        np.testing.assert_array_equal(got, expected)

    def test_vectorized_modmul_adversarial_boundary_values(self):
        prime = 2**61 - 1
        extrema_a = [1, 3, prime - 4, prime - 2, (prime - 3) // 2 * 2 + 1]
        extrema_x = [0, 1, prime - 2, prime - 1, (1 << 30) - 1, 1 << 30, (1 << 31) - 1, 1 << 31]
        extrema_b = [0, 1, prime - 2, prime - 1]
        for a_val in extrema_a:
            for x_val in extrema_x:
                for b_val in extrema_b:
                    got = int(_vectorized_modmul_add(
                        np.int64(a_val), np.int64(b_val), np.int64(x_val)
                    ))
                    expected = (a_val * x_val + b_val) % prime
                    assert got == expected, (a_val, x_val, b_val, got, expected)

    def test_split_core_matches_wrapper_and_reference(self):
        prime = 2**61 - 1
        mask_31 = (1 << 31) - 1
        a, b = _permutation_parameters(128, DUPLICATE_HASH_SEED)
        rng = np.random.default_rng(99)
        xs = rng.integers(0, prime, size=2_000, dtype=np.int64)
        idx = rng.integers(0, 128, size=2_000)
        for i, x in list(zip(idx, xs))[:200]:
            via_wrapper = int(_vectorized_modmul_add(a[i], b[i], x))
            via_split = int(_vectorized_modmul_add_split(
                a[i] >> 31, a[i] & mask_31, b[i], x >> 31, x & mask_31
            ))
            reference = (int(a[i]) * int(x) + int(b[i])) % prime
            assert via_wrapper == via_split == reference

    def test_batch_signatures_equal_per_document_signatures(self):
        rng = np.random.default_rng(11)
        doc_arrays = [
            rng.integers(0, 2**63, size=int(rng.integers(3, 40)), dtype=np.int64)
            for _ in range(25)
        ]
        a, b = _permutation_parameters(128, DUPLICATE_HASH_SEED)
        prime = 2**61 - 1
        flat = np.concatenate(doc_arrays) % prime
        starts = np.zeros(len(doc_arrays), dtype=np.int64)
        starts[1:] = np.cumsum([arr.size for arr in doc_arrays])[:-1]
        batch = _batch_minhash_signatures(flat, starts, a, b)
        for i, arr in enumerate(doc_arrays):
            single = _minhash_signature(arr.astype(np.uint64), a, b)
            np.testing.assert_array_equal(single, batch[i])

    def test_minhash_signature_rejects_empty_shingle_array(self):
        a, b = _permutation_parameters(128, DUPLICATE_HASH_SEED)
        with pytest.raises(ValueError, match="at least one shingle"):
            _minhash_signature(np.empty(0, dtype=np.uint64), a, b)

    def test_shingle_hashes_shape_and_values(self):
        tokens = _letter_tokens(12, "p")
        hashes = _shingle_hashes(tokens, DUPLICATE_SHINGLE_SIZE)
        assert isinstance(hashes, np.ndarray)
        assert hashes.dtype == np.uint64
        assert hashes.size == len(tokens) - DUPLICATE_SHINGLE_SIZE + 1
        assert _shingle_hashes(["a", "b"], DUPLICATE_SHINGLE_SIZE).size == 0
        # Identical windows hash identically; different windows differ.
        assert _shingle_hashes(tokens[:5], 5)[0] == _shingle_hashes(tokens, 5)[0]
        assert len(set(_shingle_hashes(tokens, 5).tolist())) == hashes.size


class TestClustering:
    """R3/R7: transitive clustering and component statistics."""

    def test_transitive_abc_one_connected_component(self):
        doc_a, doc_b, doc_c = _transitive_docs()
        # Independent precondition checks (R7): A-B >= 0.8, B-C >= 0.8,
        # A-C < 0.8. These are exact set-arithmetic computations, not
        # LSH probabilities.
        j_ab = _independent_jaccard(doc_a, doc_b)
        j_bc = _independent_jaccard(doc_b, doc_c)
        j_ac = _independent_jaccard(doc_a, doc_c)
        assert j_ab >= DUPLICATE_JACCARD_THRESHOLD
        assert j_bc >= DUPLICATE_JACCARD_THRESHOLD
        assert j_ac < DUPLICATE_JACCARD_THRESHOLD
        df = pd.DataFrame({"review": [doc_a, doc_b, doc_c], "label": [POSITIVE_LABEL] * 3})
        result = duplicate_audit_train(df)
        near = result["near"]
        assert len(near) == 1
        assert near.loc[0, "row_indices"] == [0, 1, 2]

    def test_cluster_statistics_reveal_below_threshold_transitive_pair(self):
        doc_a, doc_b, doc_c = _transitive_docs()
        j_ab = _independent_jaccard(doc_a, doc_b)
        j_bc = _independent_jaccard(doc_b, doc_c)
        j_ac = _independent_jaccard(doc_a, doc_c)
        df = pd.DataFrame({"review": [doc_a, doc_b, doc_c], "label": [POSITIVE_LABEL] * 3})
        result = duplicate_audit_train(df)
        row = result["near"].loc[0]
        # Statistics include the transitive non-edge pair A-C (R3): the
        # minimum is below the acceptance threshold and equals J(A, C).
        assert row["min_jaccard"] == pytest.approx(j_ac)
        assert row["min_jaccard"] < DUPLICATE_JACCARD_THRESHOLD
        expected_mean = (j_ab + j_bc + j_ac) / 3
        assert row["mean_jaccard"] == pytest.approx(expected_mean)

    def test_clusters_from_pairs_unit(self):
        assert _clusters_from_pairs([(0, 1), (1, 2)], 4) == [[0, 1, 2]]
        assert _clusters_from_pairs([(2, 0)], 5) == [[0, 2]]
        assert _clusters_from_pairs([], 3) == []
        assert _clusters_from_pairs([(0, 1), (0, 1)], 3) == [[0, 1]]

    def test_clusters_ordered_by_smallest_member(self):
        clusters = _clusters_from_pairs([(7, 2), (0, 5)], 8)
        assert clusters == [[0, 5], [2, 7]]

    def test_cluster_ids_sequential_by_smallest_member(self):
        base = _letter_tokens(200, "q")
        doc_1 = " ".join(base)
        doc_2 = " ".join(base[:195] + _letter_tokens(5, "z"))  # J >= 0.95
        doc_p, doc_q = _high_similarity_pair()
        df = pd.DataFrame({
            "review": [doc_1, doc_2, doc_p, doc_q],
            "label": [POSITIVE_LABEL] * 4,
        })
        result = duplicate_audit_train(df)
        assert result["near"]["cluster_id"].tolist() == [0, 1]
        assert result["near"].loc[0, "row_indices"] == [0, 1]
        assert result["near"].loc[1, "row_indices"] == [2, 3]


class TestDuplicateAuditContract:
    """R2/R4 + safety: output contract, validation, immutability."""

    LONG_DOC = " ".join(_letter_tokens(60, "s"))
    PAIR_TEXTS = (" ".join(_letter_tokens(60, "t")), None)  # filled below

    def _mixed_df(self):
        text_1 = "an exact duplicate pair of reviews with enough words in them"
        doc_p, doc_q = _high_similarity_pair()
        return pd.DataFrame({
            "review": [
                text_1,
                text_1,
                doc_p,
                doc_q,
                " ".join(_letter_tokens(80, "u")),
                "so tiny",
            ],
            "label": [
                POSITIVE_LABEL,
                NEGATIVE_LABEL,
                POSITIVE_LABEL,
                POSITIVE_LABEL,
                NEGATIVE_LABEL,
                POSITIVE_LABEL,
            ],
        })

    def test_return_contract_top_level_keys(self):
        result = duplicate_audit_train(self._mixed_df())
        assert set(result.keys()) == {"exact", "near", "summary"}

    def test_exact_dataframe_approved_columns(self):
        result = duplicate_audit_train(self._mixed_df())
        assert list(result["exact"].columns) == [
            "group_id", "size", "row_indices", "labels", "cross_label"
        ]

    def test_near_dataframe_approved_columns(self):
        result = duplicate_audit_train(self._mixed_df())
        assert list(result["near"].columns) == [
            "cluster_id", "size", "row_indices", "labels", "cross_label",
            "min_jaccard", "mean_jaccard",
        ]

    def test_summary_contains_required_fields_and_timings(self):
        result = duplicate_audit_train(self._mixed_df())
        summary = result["summary"]
        required = {
            "total_reviews",
            "exact_duplicate_group_count",
            "exact_duplicated_row_count",
            "cross_label_exact_group_count",
            "near_cluster_count",
            "near_cluster_member_row_count",
            "cross_label_near_cluster_count",
            "short_document_exclusion_count",
            "near_analysis_document_count",
            "lsh_candidate_pair_count",
            "jaccard_verified_pair_count",
            "configuration",
            "timings",
            "row_index_semantics",
        }
        assert required.issubset(summary.keys())
        configuration = summary["configuration"]
        assert configuration["minhash_permutations"] == 128
        assert configuration["lsh_bands"] * configuration["lsh_rows_per_band"] == 128
        assert configuration["jaccard_threshold"] == DUPLICATE_JACCARD_THRESHOLD
        assert configuration["hash_seed"] == DUPLICATE_HASH_SEED
        assert configuration["prime_modulus"] == 2**61 - 1
        for key in [
            "cleaning", "exact_pass", "shingling", "shingle_hashing",
            "minhash_signatures", "lsh_banding", "jaccard_verification",
            "clustering_statistics", "total",
        ]:
            assert key in summary["timings"]
            assert summary["timings"][key] >= 0.0
        assert summary["timings"]["total"] > 0.0

    def test_row_indices_are_positional_not_index_labels(self):
        text = "an exact duplicate pair of reviews with enough words in them"
        df = pd.DataFrame(
            {"review": [text, text, " ".join(_letter_tokens(50, "v"))],
             "label": [POSITIVE_LABEL] * 3},
            index=["zebra", "yak", "xylophone"],
        )
        result = duplicate_audit_train(df)
        assert result["exact"].loc[0, "row_indices"] == [0, 1]

    def test_deterministic_results_across_repeated_calls(self):
        df = self._mixed_df()
        first = duplicate_audit_train(df)
        second = duplicate_audit_train(df)
        pd.testing.assert_frame_equal(first["exact"], second["exact"])
        pd.testing.assert_frame_equal(first["near"], second["near"])
        for key in first["summary"]:
            if key == "timings":
                continue
            assert first["summary"][key] == second["summary"][key]

    def test_original_dataframe_unchanged(self):
        df = self._mixed_df()
        original = df.copy()
        duplicate_audit_train(df)
        pd.testing.assert_frame_equal(df, original)
        assert list(df.columns) == list(original.columns)

    def test_missing_review_column_raises(self):
        df = pd.DataFrame({"label": [POSITIVE_LABEL]})
        with pytest.raises(ValueError, match="review"):
            duplicate_audit_train(df)

    def test_missing_label_column_raises(self):
        # R2: label information is required, never silently omitted.
        df = pd.DataFrame({"review": ["a review with several words in it here"]})
        with pytest.raises(ValueError, match="label"):
            duplicate_audit_train(df)

    def test_invalid_label_value_raises(self):
        df = pd.DataFrame({
            "review": ["a review with several words in it here"],
            "label": ["weird"],
        })
        with pytest.raises(ValueError, match="approved"):
            duplicate_audit_train(df)

    # -------- R8: null-safe invalid-label validation ----------------
    #
    # Regression: the pre-R8 validation compared raw label values
    # against CLASS_LABELS and crashed with
    # ``TypeError: boolean value of NA is ambiguous`` for ``pd.NA``
    # labels. Every non-approved value - including null sentinels and
    # non-string types - must instead raise a descriptive ValueError.

    def _assert_invalid_labels_raise(self, df):
        """Assert duplicate_audit_train raises exactly ValueError (not
        TypeError, not something else) for a DataFrame with invalid
        labels, with a message identifying the approved label set."""
        with pytest.raises(ValueError, match="approved CLASS_LABELS") as excinfo:
            duplicate_audit_train(df)
        # Assert the exception type explicitly: subclasses or unrelated
        # types escaping as "some exception" must fail here.
        assert type(excinfo.value) is ValueError

    def test_pd_na_label_raises_value_error(self):
        df = pd.DataFrame({
            "review": ["a review with several words in it here"],
            "label": [pd.NA],
        })
        self._assert_invalid_labels_raise(df)

    def test_pandas_string_dtype_na_label_raises_value_error(self):
        # Realistic pandas null path: nullable ``string`` dtype column.
        df = pd.DataFrame({
            "review": [
                "a review with several words in it here",
                "another review with plenty of words here too",
            ],
            "label": pd.array([POSITIVE_LABEL, pd.NA], dtype="string"),
        })
        self._assert_invalid_labels_raise(df)

    def test_none_label_raises_value_error(self):
        df = pd.DataFrame({
            "review": ["a review with several words in it here"],
            "label": [None],
        })
        self._assert_invalid_labels_raise(df)

    def test_np_nan_label_raises_value_error(self):
        # A float NaN reaching the label column (e.g. after a bad join)
        # is an invalid label, not a silent pass-through.
        df = pd.DataFrame({
            "review": ["a review with several words in it here"],
            "label": [np.nan],
        })
        self._assert_invalid_labels_raise(df)

    def test_integer_label_raises_value_error(self):
        df = pd.DataFrame({
            "review": ["a review with several words in it here"],
            "label": [1],
        })
        self._assert_invalid_labels_raise(df)

    def test_boolean_label_raises_value_error(self):
        df = pd.DataFrame({
            "review": ["a review with several words in it here"],
            "label": [True],
        })
        self._assert_invalid_labels_raise(df)

    def test_mixed_valid_and_invalid_labels_raise_value_error(self):
        # One bad value among valid approved labels must still fail
        # fast; valid labels must not mask the invalid ones.
        df = pd.DataFrame({
            "review": ["a review with several words in it here"] * 4,
            "label": [POSITIVE_LABEL, pd.NA, 7, "neutral"],
        })
        self._assert_invalid_labels_raise(df)

    def test_unhashable_label_value_raises_value_error(self):
        # set(label_list) would raise TypeError for unhashable values;
        # validation must not depend on the hashability of the
        # offending values.
        df = pd.DataFrame({
            "review": ["a review with several words in it here"],
            "label": [["positive"]],
        })
        self._assert_invalid_labels_raise(df)

    def test_valid_positive_and_negative_labels_still_work(self):
        # R8 regression guard: the tightened validation must accept the
        # two approved labels, including the cross-label exact case.
        text = "an exact duplicate pair of reviews with enough words in them"
        df = pd.DataFrame({
            "review": [text, text, " ".join(_letter_tokens(60, "s"))],
            "label": [POSITIVE_LABEL, NEGATIVE_LABEL, NEGATIVE_LABEL],
        })
        result = duplicate_audit_train(df)
        assert result["summary"]["total_reviews"] == 3
        assert len(result["exact"]) == 1
        assert result["exact"].loc[0, "row_indices"] == [0, 1]
        assert result["exact"].loc[0, "labels"] == [POSITIVE_LABEL, NEGATIVE_LABEL]
        assert bool(result["exact"].loc[0, "cross_label"]) is True
        assert result["summary"]["cross_label_exact_group_count"] == 1

    def test_empty_label_column_still_returns_empty_audit(self):
        # An empty (length-0) object-dtype label column contains no
        # invalid values; the empty audit contract is unchanged (R6).
        df = pd.DataFrame({
            "review": pd.Series([], dtype=object),
            "label": pd.Series([], dtype=object),
        })
        result = duplicate_audit_train(df)
        assert result["summary"]["total_reviews"] == 0
        assert len(result["exact"]) == 0
        assert len(result["near"]) == 0

    def test_non_dataframe_input_raises(self):
        with pytest.raises(TypeError):
            duplicate_audit_train(["not", "a", "DataFrame"])

    def test_empty_dataframe_returns_empty_audit(self):
        df = pd.DataFrame({
            "review": pd.Series([], dtype=object),
            "label": pd.Series([], dtype=object),
        })
        result = duplicate_audit_train(df)
        assert list(result["exact"].columns) == [
            "group_id", "size", "row_indices", "labels", "cross_label"
        ]
        assert list(result["near"].columns) == [
            "cluster_id", "size", "row_indices", "labels", "cross_label",
            "min_jaccard", "mean_jaccard",
        ]
        assert len(result["exact"]) == 0
        assert len(result["near"]) == 0
        summary = result["summary"]
        assert summary["total_reviews"] == 0
        assert summary["exact_duplicate_group_count"] == 0
        assert summary["near_cluster_count"] == 0
        assert summary["lsh_candidate_pair_count"] == 0
        assert summary["jaccard_verified_pair_count"] == 0
        assert summary["short_document_exclusion_count"] == 0

    def test_extra_columns_ignored(self):
        text = "an exact duplicate pair of reviews with enough words in them"
        df = pd.DataFrame({
            "review": [text, text],
            "label": [POSITIVE_LABEL, POSITIVE_LABEL],
            "rating": [9, 8],
            "file": ["train/pos/1_9.txt", "train/pos/2_8.txt"],
        })
        result = duplicate_audit_train(df)
        assert result["summary"]["total_reviews"] == 2
        assert len(result["exact"]) == 1
        assert list(df.columns) == ["review", "label", "rating", "file"]

    def test_single_review_no_duplicates(self):
        df = pd.DataFrame({
            "review": [" ".join(_letter_tokens(30, "w"))],
            "label": [POSITIVE_LABEL],
        })
        result = duplicate_audit_train(df)
        assert result["summary"]["total_reviews"] == 1
        assert len(result["exact"]) == 0
        assert len(result["near"]) == 0
        assert result["summary"]["near_analysis_document_count"] == 1

    def test_input_never_filtered_or_modified(self):
        # RSK-06: the audit reports findings; it never acts on them.
        df = self._mixed_df()
        snapshot = df.copy()
        result = duplicate_audit_train(df)
        assert len(df) == len(snapshot)
        pd.testing.assert_frame_equal(df, snapshot)
        assert result["summary"]["total_reviews"] == len(df)


class TestConfigValidation:
    """R6: runtime validation of audit dimensions."""

    def test_validate_config_passes_with_approved_constants(self):
        _validate_duplicate_config()  # must not raise

    def test_inconsistent_bands_rows_permutations_raise(self):
        monkey_target = eda_module
        original = monkey_target.DUPLICATE_LSH_BANDS
        monkey_target.DUPLICATE_LSH_BANDS = 15
        try:
            with pytest.raises(ValueError, match="DUPLICATE_LSH_BANDS"):
                duplicate_audit_train(self._audit_df())
        finally:
            monkey_target.DUPLICATE_LSH_BANDS = original

    def test_permutation_mismatch_raises_before_processing(self):
        monkey_target = eda_module
        original = monkey_target.DUPLICATE_MINHASH_PERMUTATIONS
        monkey_target.DUPLICATE_MINHASH_PERMUTATIONS = 127
        try:
            with pytest.raises(ValueError, match="DUPLICATE_MINHASH_PERMUTATIONS"):
                duplicate_audit_train(self._audit_df())
        finally:
            monkey_target.DUPLICATE_MINHASH_PERMUTATIONS = original

    def test_lsh_band_keys_reject_inconsistent_signature_length(self):
        a, b = _permutation_parameters(128, DUPLICATE_HASH_SEED)
        signature = _minhash_signature(
            _shingle_hashes(_letter_tokens(30, "x"), 5), a, b
        )
        with pytest.raises(ValueError, match="banding"):
            _lsh_band_keys(signature, 16, 8)[: 0] or _lsh_band_keys(
                list(signature) + [0], 16, 8
            )

    def test_candidate_pairs_rejects_wrong_signature_width(self):
        with pytest.raises(ValueError, match="width"):
            _candidate_pairs(np.zeros((3, 100), dtype=np.int64), 16, 8)

    def test_band_index_included_in_bucket_key_hash(self):
        # R6: identical slice values in different bands must yield
        # different keys — the band index participates in the hash.
        a, b = _permutation_parameters(128, DUPLICATE_HASH_SEED)
        flat_signature = np.full(128, 12345, dtype=np.int64)
        keys = _lsh_band_keys(flat_signature, 16, 8)
        assert len(keys) == 16
        assert len(set(keys)) == 16

    @staticmethod
    def _audit_df():
        return pd.DataFrame({
            "review": ["one two three four five six", "another fine review with several words here"],
            "label": [POSITIVE_LABEL, NEGATIVE_LABEL],
        })


class TestCrossProcessDeterminism:
    """R7: identical results under different PYTHONHASHSEED values."""

    def test_audit_identical_across_pythonhashseed_values(self):
        project_root = Path(__file__).resolve().parents[1]
        doc_a, doc_b, doc_c = _transitive_docs()
        child_script = textwrap.dedent(
            """
            import hashlib
            import json
            import sys

            import pandas as pd

            sys.path.insert(0, {root!r})
            from src.eda import duplicate_audit_train

            docs = {docs!r}
            df = pd.DataFrame({{
                "review": docs,
                "label": ["positive", "negative", "positive"],
            }})
            result = duplicate_audit_train(df)
            summary = {{k: v for k, v in result["summary"].items() if k != "timings"}}
            payload = (
                result["exact"].to_json() + "|"
                + result["near"].to_json() + "|"
                + json.dumps(summary, sort_keys=True, default=str)
            )
            print(hashlib.sha256(payload.encode()).hexdigest())
            """
        ).format(root=str(project_root), docs=[doc_a, doc_b, doc_c])

        digests = []
        for hash_seed in ("0", "1", "42"):
            env = os.environ.copy()
            env["PYTHONHASHSEED"] = hash_seed
            env["PYTHONPATH"] = str(project_root)
            completed = subprocess.run(
                [sys.executable, "-c", child_script],
                capture_output=True,
                text=True,
                env=env,
                cwd=str(project_root),
                timeout=300,
            )
            assert completed.returncode == 0, completed.stderr
            digests.append(completed.stdout.strip())
        assert len(set(digests)) == 1, f"outputs diverged across seeds: {digests}"


class TestOverflowSafeModularArithmetic:
    """R5.6: the Python big-integer reference and its tests."""

    PRIME = 2**61 - 1

    def test_mod_mul_matches_reference(self):
        import random

        rng = random.Random(12345)
        for _ in range(10_000):
            a = rng.randrange(1, self.PRIME, 2)
            b = rng.randrange(0, self.PRIME)
            expected = (a * b) % self.PRIME
            assert _mod_mul(a, b, self.PRIME) == expected

    def test_mod_add_matches_reference(self):
        import random

        rng = random.Random(12345)
        for _ in range(10_000):
            a = rng.randrange(0, self.PRIME)
            b = rng.randrange(0, self.PRIME)
            expected = (a + b) % self.PRIME
            assert _mod_add(a, b, self.PRIME) == expected

    def test_mod_mul_extreme_values(self):
        prime = self.PRIME
        assert _mod_mul(prime - 1, prime - 1, prime) == (prime - 1) ** 2 % prime
        assert _mod_mul(0, prime - 1, prime) == 0
        assert _mod_mul(1, prime - 1, prime) == prime - 1

    def test_signature_matches_python_reference_path(self):
        # Full end-to-end oracle: the vectorised signature equals one
        # computed with the pure-Python big-integer reference.
        tokens = _letter_tokens(40, "y")
        hashes = _shingle_hashes(tokens, DUPLICATE_SHINGLE_SIZE)
        a, b = _permutation_parameters(DUPLICATE_MINHASH_PERMUTATIONS, DUPLICATE_HASH_SEED)
        vectorized = _minhash_signature(hashes, a, b)
        prime = self.PRIME
        reference = [prime] * len(a)
        for h in hashes.tolist():
            h_reduced = h % prime
            for i in range(len(a)):
                value = _mod_add(_mod_mul(int(a[i]), h_reduced, prime), int(b[i]), prime)
                if value < reference[i]:
                    reference[i] = value
        np.testing.assert_array_equal(vectorized, np.array(reference))


class TestNoTestSplitAccess:
    """R7/§8: source scan for official test-split references."""

    def test_eda_source_has_no_test_split_references(self):
        source_path = Path(__file__).resolve().parents[1] / "src" / "eda.py"
        source = source_path.read_text(encoding="utf-8")
        # Sanity: we are reading the real module.
        assert "def duplicate_audit_train" in source
        forbidden_patterns = [
            "TEST_POS_DIR",
            "TEST_NEG_DIR",
            "TEST_DIR",
            "test/pos",
            "test/neg",
            "test\\pos",
            "test\\neg",
            "aclImdb",
            "from_processed_cache",
            "load_training_split",
            "read_csv",
            "read_parquet",
        ]
        for pattern in forbidden_patterns:
            assert pattern not in source, (
                f"src/eda.py must not reference the official test split or "
                f"load data itself; found forbidden pattern: {pattern!r}"
            )


# ---------------------------------------------------------------------
# End of file

# ======================================================================
# T5 — Plotting and orchestration tests
# ======================================================================
# The backend is selected HERE (the entry point) BEFORE importing the
# plotting functionality from src.eda — the module itself must never
# change the global backend (verified by TestBackendNonInterference).

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

import matplotlib.pyplot as plt

from src.eda import (
    plot_class_balance,
    plot_length_hist,
    plot_length_box,
    plot_top_ngrams,
    plot_cleaning_effect,
    plot_duplicate_audit,
    plot_rating_distribution,
    save_fig,
    run_eda_analysis,
    get_display_stopwords,
    _validate_figure_name,
    _json_serializable,
    _class_balance_check,
    _length_stats_by_class,
)
from src.config import (
    CLASS_LABELS,
    POSITIVE_LABEL,
    NEGATIVE_LABEL,
    EXPECTED_FILE_COUNTS,
)


@pytest.fixture(autouse=True)
def _isolated_stopword_cache():
    """Isolate the get_display_stopwords state around EVERY test.

    get_display_stopwords keeps its result in function attributes
    (``_attempted`` / ``_cache``). Tests that mock NLTK must not leak
    a mocked or None result into later tests: the fixture resets the
    state to pristine before each test and restores the pre-test
    value afterwards.
    """
    saved_attempted = getattr(get_display_stopwords, "_attempted", False)
    saved_cache = getattr(get_display_stopwords, "_cache", None)
    get_display_stopwords._attempted = False
    get_display_stopwords._cache = None
    yield
    get_display_stopwords._attempted = saved_attempted
    get_display_stopwords._cache = saved_cache


# ---------------------------------------------------------------------
# Helper fixtures
# ---------------------------------------------------------------------

_PNG_MAGIC = bytes([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A])


def _make_small_df() -> pd.DataFrame:
    """Small synthetic labelled DataFrame for plotting tests.

    Reviews deliberately contain HTML markup and entities so the
    raw-vs-cleaned contrast is non-trivial.
    """
    return pd.DataFrame({
        "review": [
            "great movie with excellent acting &amp; superb pacing",
            "terrible film <br /> waste of time",
            "good story but slow <b>pacing</b> throughout",
            "bad acting and worse script",
            "amazing cinematography and direction",
        ],
        "label": [
            POSITIVE_LABEL, NEGATIVE_LABEL, POSITIVE_LABEL,
            NEGATIVE_LABEL, POSITIVE_LABEL,
        ],
    })


def _make_rating_df() -> pd.DataFrame:
    """Small synthetic rating DataFrame."""
    return pd.DataFrame({
        "review": [
            "great film", "okay movie", "terrible", "bad",
            "awesome", "not bad", "excellent", "poor",
        ],
        "label": [
            POSITIVE_LABEL, NEGATIVE_LABEL, NEGATIVE_LABEL, NEGATIVE_LABEL,
            POSITIVE_LABEL, NEGATIVE_LABEL, POSITIVE_LABEL, NEGATIVE_LABEL,
        ],
        "rating": [9, 4, 2, 1, 10, 3, 8, 2],
    })


def _sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _run_orchestrator(tmp_path, df=None, **kwargs):
    """Run run_eda_analysis with the standard layout, return result."""
    df = df if df is not None else _make_small_df()
    result = run_eda_analysis(
        df,
        figures_dir=tmp_path / "figures",
        report_path=tmp_path / "reports" / "eda_findings.md",
        summary_path=tmp_path / "reports" / "eda_summary.json",
        **kwargs,
    )
    return result


def _mock_stopwords(monkeypatch, words):
    """Force get_display_stopwords to return ``words`` deterministically."""
    import nltk.corpus
    mock_stopwords = MagicMock()
    mock_stopwords.words.return_value = list(words)
    monkeypatch.setattr(nltk.corpus, "stopwords", mock_stopwords)
    get_display_stopwords._attempted = False
    get_display_stopwords._cache = None


# ---------------------------------------------------------------------
# TestSaveFig
# ---------------------------------------------------------------------


class TestSaveFig:
    """Tests for save_fig()."""

    def test_valid_png_signature(self, tmp_path):
        fig, ax = plt.subplots()
        ax.plot([1, 2, 3], [1, 2, 3])
        path = save_fig(fig, "test_plot.png", output_dir=tmp_path)
        assert path.exists()
        with open(path, "rb") as f:
            header = f.read(8)
        assert header == _PNG_MAGIC, f"Bad PNG header: {header!r}"

    def test_non_empty_file(self, tmp_path):
        fig, ax = plt.subplots()
        ax.plot([1, 2], [1, 2])
        path = save_fig(fig, "nonempty.png", output_dir=tmp_path)
        assert path.stat().st_size > 0

    def test_creates_nested_directories(self, tmp_path):
        nested = tmp_path / "a" / "b" / "c"
        fig, ax = plt.subplots()
        ax.plot([1], [1])
        path = save_fig(fig, "nested.png", output_dir=nested)
        assert path.exists()
        assert path.parent == nested

    def test_overwrites_safely(self, tmp_path):
        fig1, ax1 = plt.subplots()
        ax1.plot([1, 2], [1, 2])
        path1 = save_fig(fig1, "overwrite.png", output_dir=tmp_path)

        fig2, ax2 = plt.subplots()
        ax2.plot([3, 4], [3, 4])
        path2 = save_fig(fig2, "overwrite.png", output_dir=tmp_path)

        assert path1 == path2
        assert path2.exists()

    def test_returns_correct_path(self, tmp_path):
        fig, ax = plt.subplots()
        ax.plot([1], [1])
        path = save_fig(fig, "return_path.png", output_dir=tmp_path)
        assert path == tmp_path / "return_path.png"
        assert path.is_absolute()

    def test_closes_figure(self, tmp_path):
        fig, ax = plt.subplots()
        ax.plot([1], [1])
        fig_num = fig.number
        save_fig(fig, "close_test.png", output_dir=tmp_path)
        assert fig_num not in plt.get_fignums()

    def test_closes_figure_when_savefig_raises(self, tmp_path):
        """The figure is closed even when saving raises an error."""
        fig, ax = plt.subplots()
        fig_num = fig.number
        with patch.object(
            fig, "savefig", side_effect=OSError("simulated disk failure")
        ):
            with pytest.raises(OSError):
                save_fig(fig, "error_path.png", output_dir=tmp_path)
        assert fig_num not in plt.get_fignums()
        assert not (tmp_path / "error_path.png").exists()

    def test_rejects_path_traversal(self, tmp_path):
        fig, ax = plt.subplots()
        ax.plot([1], [1])
        with pytest.raises(ValueError, match=r"\.\."):
            save_fig(fig, "../escape.png", output_dir=tmp_path)

    def test_rejects_path_separator(self, tmp_path):
        fig, ax = plt.subplots()
        ax.plot([1], [1])
        with pytest.raises(ValueError, match="path separators"):
            save_fig(fig, "sub/dir/plot.png", output_dir=tmp_path)
        with pytest.raises(ValueError, match="path separators"):
            save_fig(fig, "sub\\dir\\plot.png", output_dir=tmp_path)

    def test_rejects_empty_name(self, tmp_path):
        fig, ax = plt.subplots()
        ax.plot([1], [1])
        with pytest.raises(ValueError, match="empty"):
            save_fig(fig, "", output_dir=tmp_path)

    def test_adds_png_extension(self, tmp_path):
        fig, ax = plt.subplots()
        ax.plot([1], [1])
        path = save_fig(fig, "no_extension", output_dir=tmp_path)
        assert path.suffix == ".png"
        assert path.exists()


# ---------------------------------------------------------------------
# Plotting tests
# ---------------------------------------------------------------------


class TestPlotClassBalance:
    """Tests for plot_class_balance()."""

    def test_creates_figure_with_labels(self):
        df = _make_small_df()
        balance = class_balance(df)
        fig = plot_class_balance(balance)
        ax = fig.axes[0]
        assert ax.get_ylabel() == "Review count"
        assert "Class Balance" in ax.get_title()
        plt.close(fig)

    def test_uses_class_colors(self):
        df = _make_small_df()
        balance = class_balance(df)
        fig = plot_class_balance(balance)
        ax = fig.axes[0]
        bars = ax.patches
        assert len(bars) == 2
        plt.close(fig)

    def test_returns_matplotlib_figure(self):
        df = _make_small_df()
        balance = class_balance(df)
        fig = plot_class_balance(balance)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_empty_balance_shows_zero_state(self):
        empty = pd.DataFrame(columns=["label", "count", "proportion"])
        fig = plot_class_balance(empty)
        assert fig is not None
        assert len(fig.axes[0].texts) >= 1
        plt.close(fig)


class TestPlotLengthHist:
    """Tests for plot_length_hist() — separate word/char figures."""

    def test_words_metric_single_panel(self):
        length_df = length_distributions(_make_small_df())
        fig = plot_length_hist(length_df, metric="words")
        assert len(fig.axes) == 1
        ax = fig.axes[0]
        assert "words" in ax.get_xlabel().lower()
        assert "share of class reviews" in ax.get_ylabel().lower()
        plt.close(fig)

    def test_chars_metric_single_panel(self):
        length_df = length_distributions(_make_small_df())
        fig = plot_length_hist(length_df, metric="chars")
        assert len(fig.axes) == 1
        ax = fig.axes[0]
        assert "character" in ax.get_xlabel().lower()
        assert "share of class reviews" in ax.get_ylabel().lower()
        plt.close(fig)

    def test_words_and_chars_figures_differ(self, tmp_path):
        """fig_02 and fig_03 must be genuinely different figures."""
        length_df = length_distributions(_make_small_df())
        fig_words = plot_length_hist(length_df, metric="words")
        fig_chars = plot_length_hist(length_df, metric="chars")
        p1 = save_fig(fig_words, "words.png", output_dir=tmp_path)
        p2 = save_fig(fig_chars, "chars.png", output_dir=tmp_path)
        assert _sha256(p1) != _sha256(p2), (
            "Word-count and character-count figures are identical"
        )

    def test_both_classes_in_legend(self):
        length_df = length_distributions(_make_small_df())
        fig = plot_length_hist(length_df, metric="words")
        legend = fig.axes[0].get_legend()
        assert legend is not None
        legend_text = " ".join(t.get_text() for t in legend.get_texts())
        assert "Negative" in legend_text
        assert "Positive" in legend_text
        plt.close(fig)

    def test_invalid_metric_raises(self):
        length_df = length_distributions(_make_small_df())
        with pytest.raises(ValueError, match="metric"):
            plot_length_hist(length_df, metric="bogus")

    def test_handles_empty_dataframe(self):
        empty_df = pd.DataFrame(columns=["label", "review"])
        length_df = length_distributions(empty_df)
        fig = plot_length_hist(length_df, metric="words")
        assert fig is not None
        plt.close(fig)
        fig = plot_length_hist(length_df, metric="chars")
        assert fig is not None
        plt.close(fig)


class TestPlotLengthBox:
    """Tests for plot_length_box()."""

    def test_creates_box_plot(self):
        length_df = length_distributions(_make_small_df())
        fig = plot_length_box(length_df)
        ax = fig.axes[0]
        assert "box" in ax.get_title().lower() or "word" in ax.get_ylabel().lower()
        plt.close(fig)

    def test_uses_class_colors(self):
        length_df = length_distributions(_make_small_df())
        fig = plot_length_box(length_df)
        ax = fig.axes[0]
        assert len(ax.patches) >= 2
        plt.close(fig)

    def test_handles_empty_dataframe(self):
        empty_df = pd.DataFrame(columns=["label", "review"])
        length_df = length_distributions(empty_df)
        fig = plot_length_box(length_df)
        assert fig is not None
        plt.close(fig)

    def test_handles_single_class(self):
        df = pd.DataFrame({
            "review": ["one two three four five", "six seven eight nine"],
            "label": [POSITIVE_LABEL, POSITIVE_LABEL],
        })
        length_df = length_distributions(df)
        fig = plot_length_box(length_df)
        assert fig is not None
        plt.close(fig)


class TestPlotTopNgrams:
    """Tests for plot_top_ngrams() — both classes, raw vs filtered."""

    def _frames(self):
        df = _make_small_df()
        return {
            subset: top_ngrams(df, subset=subset, n=1, k=10)
            for subset in CLASS_LABELS
        }

    def test_two_panels_one_per_class(self):
        fig = plot_top_ngrams(self._frames(), ngram_kind="unigram", variant="raw")
        assert len(fig.axes) == 2
        titles = " | ".join(ax.get_title() for ax in fig.axes)
        assert "Negative" in titles
        assert "Positive" in titles
        plt.close(fig)

    def test_both_classes_represented_with_own_data(self):
        """The negative panel shows NEGATIVE results, not positive ones."""
        df = pd.DataFrame({
            "review": [
                "awful awful awful movie",            # negative
                "brilliant brilliant brilliant movie",  # positive
            ],
            "label": [NEGATIVE_LABEL, POSITIVE_LABEL],
        })
        frames = {
            subset: top_ngrams(df, subset=subset, n=1, k=10)
            for subset in CLASS_LABELS
        }
        fig = plot_top_ngrams(frames, ngram_kind="unigram", variant="raw")
        neg_ax, pos_ax = fig.axes
        neg_terms = {t.get_text() for t in neg_ax.get_yticklabels()}
        pos_terms = {t.get_text() for t in pos_ax.get_yticklabels()}
        assert "awful" in neg_terms
        assert "brilliant" in pos_terms
        assert "brilliant" not in neg_terms
        assert "awful" not in pos_terms
        plt.close(fig)

    def test_raw_and_filtered_figures_differ(self, tmp_path):
        """Raw and stopword-filtered figures must be different analyses."""
        df = _make_small_df()
        raw_frames = {
            subset: top_ngrams(df, subset=subset, n=1, k=10)
            for subset in CLASS_LABELS
        }
        filtered_frames = {
            subset: top_ngrams(
                df, subset=subset, n=1, k=10,
                stopwords={"with", "and", "of", "but", "a", "the"},
            )
            for subset in CLASS_LABELS
        }
        fig_raw = plot_top_ngrams(raw_frames, ngram_kind="unigram", variant="raw")
        fig_filtered = plot_top_ngrams(
            filtered_frames, ngram_kind="unigram", variant="filtered"
        )
        p_raw = save_fig(fig_raw, "raw.png", output_dir=tmp_path)
        p_filtered = save_fig(fig_filtered, "filtered.png", output_dir=tmp_path)
        assert _sha256(p_raw) != _sha256(p_filtered), (
            "Raw and filtered n-gram figures are identical"
        )

    def test_unigram_and_bigram_figures_differ(self, tmp_path):
        df = _make_small_df()
        uni = {
            subset: top_ngrams(df, subset=subset, n=1, k=10)
            for subset in CLASS_LABELS
        }
        bi = {
            subset: top_ngrams(df, subset=subset, n=2, k=10)
            for subset in CLASS_LABELS
        }
        fig_uni = plot_top_ngrams(uni, ngram_kind="unigram", variant="raw")
        fig_bi = plot_top_ngrams(bi, ngram_kind="bigram", variant="raw")
        p_uni = save_fig(fig_uni, "uni.png", output_dir=tmp_path)
        p_bi = save_fig(fig_bi, "bi.png", output_dir=tmp_path)
        assert _sha256(p_uni) != _sha256(p_bi)

    def test_empty_frames_zero_state(self):
        empty = pd.DataFrame(columns=["term", "count", "subset", "n"])
        fig = plot_top_ngrams(
            {NEGATIVE_LABEL: empty, POSITIVE_LABEL: empty},
            ngram_kind="unigram",
            variant="raw",
        )
        assert len(fig.axes) == 2
        plt.close(fig)

    def test_missing_frame_zero_state(self):
        fig = plot_top_ngrams(
            {POSITIVE_LABEL: top_ngrams(_make_small_df(), subset=POSITIVE_LABEL, n=1, k=5)},
            ngram_kind="unigram",
            variant="raw",
        )
        assert len(fig.axes) == 2
        plt.close(fig)

    def test_invalid_ngram_kind_raises(self):
        with pytest.raises(ValueError, match="ngram_kind"):
            plot_top_ngrams(self._frames(), ngram_kind="trigram")

    def test_invalid_variant_raises(self):
        with pytest.raises(ValueError, match="variant"):
            plot_top_ngrams(self._frames(), variant="bogus")


class TestPlotCleaningEffect:
    """Tests for plot_cleaning_effect() — per-review distributions."""

    def test_uses_per_review_distributions(self):
        length_df = length_distributions(_make_small_df())
        fig = plot_cleaning_effect(length_df)
        ax = fig.axes[0]
        assert "characters per review" in ax.get_xlabel().lower()
        assert "share of reviews" in ax.get_ylabel().lower()
        legend = ax.get_legend()
        assert legend is not None
        legend_text = " ".join(t.get_text() for t in legend.get_texts())
        assert "Raw" in legend_text
        assert "Cleaned" in legend_text
        # A distribution view renders multiple histogram bins, unlike a
        # two-bar aggregate-totals chart.
        assert len(ax.patches) >= 3
        plt.close(fig)

    def test_mean_reduction_annotated(self):
        length_df = length_distributions(_make_small_df())
        raw_mean = float(length_df["char_count_raw"].mean())
        cleaned_mean = float(length_df["char_count_clean"].mean())
        assert raw_mean > cleaned_mean, "fixture should lose characters on cleaning"
        fig = plot_cleaning_effect(length_df)
        ax = fig.axes[0]
        annotation_text = " ".join(t.get_text() for t in ax.texts)
        assert "Mean reduction" in annotation_text
        plt.close(fig)

    def test_handles_empty_dataframe(self):
        empty_df = pd.DataFrame(columns=["label", "review"])
        length_df = length_distributions(empty_df)
        fig = plot_cleaning_effect(length_df)
        assert fig is not None
        plt.close(fig)


class TestPlotDuplicateAudit:
    """Tests for plot_duplicate_audit() — size distributions."""

    def test_creates_two_panel_figure(self):
        audit = duplicate_audit_train(_make_small_df())
        fig = plot_duplicate_audit(audit)
        assert len(fig.axes) == 2
        plt.close(fig)

    def test_zero_state_when_no_duplicates(self):
        audit = duplicate_audit_train(_make_small_df())
        fig = plot_duplicate_audit(audit)
        titles = [ax.get_title() for ax in fig.axes]
        assert any("Zero State" in t for t in titles)
        plt.close(fig)

    def test_size_distribution_rendered(self):
        """x axis is group/cluster SIZE; y axis is the number of groups."""
        exact = pd.DataFrame({
            "group_id": [0, 1, 2],
            "size": [2, 2, 3],
            "row_indices": [[0, 1], [2, 3], [4, 5, 6]],
            "labels": [["positive", "positive"]] * 3,
            "cross_label": [False, False, False],
        })
        near = pd.DataFrame({
            "cluster_id": [0],
            "size": [2],
            "row_indices": [[7, 8]],
            "labels": [["negative", "negative"]],
            "cross_label": [False],
            "min_jaccard": [0.85],
            "mean_jaccard": [0.9],
        })
        fig = plot_duplicate_audit({
            "exact": exact, "near": near, "summary": {},
        })
        ax0, ax1 = fig.axes
        tick_labels = [t.get_text() for t in ax0.get_xticklabels()]
        assert tick_labels == ["2", "3"]
        heights = [p.get_height() for p in ax0.patches]
        assert heights == [2, 1]  # two groups of size 2, one of size 3
        near_labels = [t.get_text() for t in ax1.get_xticklabels()]
        assert near_labels == ["2"]
        assert "size" in ax0.get_xlabel().lower()
        assert "number of" in ax0.get_ylabel().lower()
        plt.close(fig)


class TestPlotRatingDistribution:
    """Tests for plot_rating_distribution()."""

    def test_creates_rating_histogram(self):
        rating_df = rating_distribution(_make_rating_df())
        fig = plot_rating_distribution(rating_df)
        ax = fig.axes[0]
        assert "Rating" in ax.get_xlabel()
        plt.close(fig)

    def test_shows_both_classes(self):
        rating_df = rating_distribution(_make_rating_df())
        fig = plot_rating_distribution(rating_df)
        ax = fig.axes[0]
        legend = ax.get_legend()
        assert legend is not None
        plt.close(fig)

    def test_handles_empty_dataframe(self):
        empty = pd.DataFrame(columns=["rating", "label", "count"])
        fig = plot_rating_distribution(empty)
        assert fig is not None
        plt.close(fig)


# ---------------------------------------------------------------------
# Backend non-interference
# ---------------------------------------------------------------------


class TestBackendNonInterference:
    """Importing src.eda must not change the Matplotlib backend."""

    def test_source_never_calls_matplotlib_use(self):
        source = Path(__file__).resolve().parents[1] / "src" / "eda.py"
        content = source.read_text(encoding="utf-8")
        assert "matplotlib.use(" not in content, (
            "src/eda.py must not call matplotlib.use() — backend "
            "selection belongs to the entry point"
        )

    def test_import_preserves_selected_backend(self):
        """A non-default backend survives importing src.eda."""
        project_root = Path(__file__).resolve().parents[1]
        code = (
            "import matplotlib\n"
            "matplotlib.use('svg')\n"
            "before = matplotlib.get_backend()\n"
            "import src.eda\n"
            "after = matplotlib.get_backend()\n"
            "assert before == after == 'svg', (before, after)\n"
            "print('OK', before, after)\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=project_root,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, proc.stderr
        assert "OK svg svg" in proc.stdout


# ---------------------------------------------------------------------
# TestRunEdaAnalysis
# ---------------------------------------------------------------------


class TestRunEdaAnalysis:
    """Tests for run_eda_analysis() orchestrator."""

    def test_complete_output_set(self, tmp_path):
        """Base figure set, report and JSON are always produced."""
        result = _run_orchestrator(tmp_path)

        base_names = {
            "fig_01_class_balance",
            "fig_02_length_words_hist",
            "fig_03_length_chars_hist",
            "fig_04_length_box",
            "fig_05_top_unigrams",
            "fig_07_top_bigrams",
            "fig_09_cleaning_effect",
            "fig_10_duplicate_audit",
        }
        generated = {f["name"] for f in result["figures"]}
        assert base_names.issubset(generated)
        # Filtered figures exist exactly when stopwords were available.
        if result["summary"]["stopwords_available"]:
            assert "fig_06_top_unigrams_filtered" in generated
            assert "fig_08_top_bigrams_filtered" in generated
        else:
            assert "fig_06_top_unigrams_filtered" not in generated
            assert "fig_08_top_bigrams_filtered" not in generated

        assert (tmp_path / "reports" / "eda_findings.md").exists()
        assert (tmp_path / "reports" / "eda_summary.json").exists()

        summary = result["summary"]
        assert "dataset_row_count" in summary
        assert "positive_count" in summary
        assert "negative_count" in summary
        assert "timings" in summary
        assert "total_elapsed_seconds" in summary

    def test_every_figure_referenced_in_report(self, tmp_path):
        result = _run_orchestrator(tmp_path)
        report_text = (tmp_path / "reports" / "eda_findings.md").read_text(
            encoding="utf-8"
        )
        for f in result["figures"]:
            assert f["file"] in report_text, (
                f"Figure {f['name']} ({f['file']}) not referenced in report"
            )

    def test_every_figure_reference_resolves_to_real_file(self, tmp_path):
        """Every image link in the report resolves relative to the
        report's own directory to a real PNG file.

        The link is resolved genuinely — no prefix stripping.
        """
        result = _run_orchestrator(tmp_path)
        report_path = tmp_path / "reports" / "eda_findings.md"
        report_text = report_path.read_text(encoding="utf-8")

        import re as _re
        refs = _re.findall(r"!\[.*?\]\(([^)]+\.png)\)", report_text)
        assert refs, "no figure links found in report"
        for ref in refs:
            assert not Path(ref).is_absolute(), f"absolute link: {ref}"
            resolved = (report_path.parent / ref).resolve()
            assert resolved.exists(), (
                f"Link {ref!r} does not resolve from "
                f"{report_path.parent} (looked for {resolved})"
            )
            with open(resolved, "rb") as f:
                assert f.read(8) == _PNG_MAGIC, f"not a PNG: {resolved}"
        # Every generated figure is referenced.
        assert len(refs) == len(result["figures"])

    def test_figure_links_resolve_in_nonstandard_layout(self, tmp_path):
        """Figures elsewhere than <report dir>/figures still resolve."""
        df = _make_small_df()
        result = run_eda_analysis(
            df,
            figures_dir=tmp_path / "figs",
            report_path=tmp_path / "reports" / "eda_findings.md",
            summary_path=tmp_path / "reports" / "eda_summary.json",
        )
        report_path = tmp_path / "reports" / "eda_findings.md"
        report_text = report_path.read_text(encoding="utf-8")

        import re as _re
        refs = _re.findall(r"!\[.*?\]\(([^)]+\.png)\)", report_text)
        assert refs
        for ref in refs:
            resolved = (report_path.parent / ref).resolve()
            assert resolved.exists(), (
                f"Link {ref!r} does not resolve in nonstandard layout"
            )
            assert resolved.parent == (tmp_path / "figs").resolve()

    def test_fig_02_and_fig_03_bytes_differ(self, tmp_path):
        """Word-count and character-count figures are distinct files."""
        _run_orchestrator(tmp_path)
        figures = tmp_path / "figures"
        assert _sha256(figures / "fig_02_length_words_hist.png") != _sha256(
            figures / "fig_03_length_chars_hist.png"
        )

    def test_raw_and_filtered_ngrams_computed_separately(
        self, tmp_path, monkeypatch
    ):
        """The JSON carries BOTH raw and filtered results, and they
        differ (raw includes stopword terms, filtered does not)."""
        _mock_stopwords(
            monkeypatch, ["with", "and", "of", "but", "a", "the"]
        )
        result = _run_orchestrator(tmp_path)
        summary = result["summary"]
        assert summary["stopwords_available"] is True

        terms = summary["ngram_top_terms"]
        assert "negative_n1_raw" in terms
        assert "negative_n1_filtered" in terms
        assert "positive_n1_raw" in terms
        assert "positive_n1_filtered" in terms
        raw_neg = {rec["term"] for rec in terms["negative_n1_raw"]}
        filtered_neg = {rec["term"] for rec in terms["negative_n1_filtered"]}
        assert "of" in raw_neg or "and" in raw_neg
        assert "of" not in filtered_neg
        assert "and" not in filtered_neg
        assert raw_neg != filtered_neg

    def test_raw_and_filtered_figures_differ(self, tmp_path, monkeypatch):
        _mock_stopwords(
            monkeypatch, ["with", "and", "of", "but", "a", "the"]
        )
        _run_orchestrator(tmp_path)
        figures = tmp_path / "figures"
        assert _sha256(figures / "fig_05_top_unigrams.png") != _sha256(
            figures / "fig_06_top_unigrams_filtered.png"
        )
        assert _sha256(figures / "fig_07_top_bigrams.png") != _sha256(
            figures / "fig_08_top_bigrams_filtered.png"
        )

    def test_raw_figures_present_when_stopwords_unavailable(
        self, tmp_path, monkeypatch
    ):
        """No NLTK: raw analyses still complete; no phantom figures."""
        import nltk.corpus
        mock_stopwords = MagicMock()
        mock_stopwords.words.side_effect = LookupError("not found")
        monkeypatch.setattr(nltk.corpus, "stopwords", mock_stopwords)
        monkeypatch.setattr(nltk, "download", lambda *a, **k: None)
        get_display_stopwords._attempted = False
        get_display_stopwords._cache = None

        result = _run_orchestrator(tmp_path)
        report_text = (tmp_path / "reports" / "eda_findings.md").read_text(
            encoding="utf-8"
        )
        assert "fig_06_top_unigrams_filtered" not in report_text
        assert "fig_08_top_bigrams_filtered" not in report_text
        generated = {f["name"] for f in result["figures"]}
        assert "fig_06_top_unigrams_filtered" not in generated
        assert "fig_08_top_bigrams_filtered" not in generated
        assert "fig_05_top_unigrams" in generated
        assert result["summary"]["stopwords_available"] is False

    def test_class_balance_checked_against_expected_counts(self, tmp_path):
        """The check compares with the approved expected counts, not a
        broad tolerance: synthetic data must be flagged as a mismatch."""
        result = _run_orchestrator(tmp_path)
        check = result["summary"]["class_balance_check"]
        assert check["expected_positive_count"] == (
            EXPECTED_FILE_COUNTS["train/pos"]
        )
        assert check["expected_negative_count"] == (
            EXPECTED_FILE_COUNTS["train/neg"]
        )
        assert check["matches_expected_counts"] is False
        assert check["positive_matches_expected"] is False
        # Explicit mismatch wording in the report.
        report_text = (tmp_path / "reports" / "eda_findings.md").read_text(
            encoding="utf-8"
        )
        assert "do NOT match the approved expected counts" in report_text

    def test_class_balance_check_unit_semantics(self):
        ok = _class_balance_check(12500, 12500)
        assert ok["matches_expected_counts"] is True
        assert ok["pairwise_balanced"] is True
        off_by_one = _class_balance_check(12500, 12499)
        assert off_by_one["matches_expected_counts"] is False
        assert off_by_one["negative_matches_expected"] is False
        broad = _class_balance_check(11800, 13200)  # within 5%, still wrong
        assert broad["matches_expected_counts"] is False

    def test_json_and_returned_summary_agree(self, tmp_path):
        """The summary on disk equals the returned summary — including
        all stage timings (report_writing must be in BOTH)."""
        result = _run_orchestrator(tmp_path)
        loaded = json.loads(
            (tmp_path / "reports" / "eda_summary.json").read_text(
                encoding="utf-8"
            )
        )
        assert loaded == _json_serializable(result["summary"])
        assert "report_writing" in loaded["timings"]
        assert "report_writing" in result["summary"]["timings"]

    def test_json_is_strictly_valid(self, tmp_path):
        """No NaN/Infinity constants in the JSON output."""
        _run_orchestrator(tmp_path)
        text = (tmp_path / "reports" / "eda_summary.json").read_text(
            encoding="utf-8"
        )

        def _reject(constant):
            raise ValueError(f"non-standard JSON constant: {constant}")

        json.loads(text, parse_constant=_reject)

    def test_stage_timings_present_and_non_negative(self, tmp_path):
        result = _run_orchestrator(tmp_path)
        timings = result["summary"]["timings"]
        expected_stages = {
            "class_balance", "length_distributions", "ngrams",
            "cleaning_effect", "duplicate_audit", "plot_generation",
            "report_writing",
        }
        assert expected_stages.issubset(timings.keys())
        for stage, elapsed in timings.items():
            assert elapsed >= 0.0, f"Negative timing for {stage}: {elapsed}"
        assert result["summary"]["total_elapsed_seconds"] >= 0.0
        assert "timing_semantics" in result["summary"]

    def test_environment_recorded(self, tmp_path):
        env = _run_orchestrator(tmp_path)["summary"]["environment"]
        for key in ("python", "platform", "pandas", "numpy",
                    "scikit_learn", "matplotlib", "matplotlib_backend"):
            assert key in env
            assert env[key]
        assert env["python"].startswith("3.")

    def test_length_statistics_by_class(self, tmp_path):
        summary = _run_orchestrator(tmp_path)["summary"]
        by_class = summary["length_summary"]["by_class"]
        assert set(by_class.keys()) == set(CLASS_LABELS)
        for label in CLASS_LABELS:
            stats = by_class[label]
            assert stats is not None
            for column in ("word_count_raw", "word_count_clean",
                           "char_count_raw", "char_count_clean"):
                assert column in stats
                assert stats[column]["mean"] > 0

    def test_length_statistics_all_nine_in_json(self, tmp_path):
        """The JSON summary carries ALL NINE §5.2 statistics for every
        metric and every class (not only mean/median/p5/p95)."""
        summary = _run_orchestrator(tmp_path)["summary"]
        by_class = summary["length_summary"]["by_class"]
        nine = {
            "mean", "median", "std", "min",
            "p5", "p25", "p75", "p95", "max",
        }
        for label in CLASS_LABELS:
            for metric in ("word_count_raw", "word_count_clean",
                           "char_count_raw", "char_count_clean"):
                assert set(by_class[label][metric].keys()) == nine
                # Actual per-review values: max >= mean >= min, and
                # the p5..p95 ordering holds for real distributions.
                s = by_class[label][metric]
                assert s["max"] >= s["mean"] >= s["min"]
                assert s["p5"] <= s["p25"] <= s["median"]
                assert s["median"] <= s["p75"] <= s["p95"]

    def test_length_summary_documents_methodology_and_conventions(
        self, tmp_path
    ):
        summary = _run_orchestrator(tmp_path)["summary"]
        length_summary = summary["length_summary"]
        assert "whitespace" in length_summary["methodology"]
        assert "[a-z']+" in length_summary["methodology"]
        assert "ddof=1" in length_summary["statistic_conventions"]

    def test_report_contains_full_length_statistics_tables(self, tmp_path):
        """The findings report renders the nine-statistic table per
        class with all four metric rows and the std convention note."""
        _run_orchestrator(tmp_path)
        report_text = (tmp_path / "reports" / "eda_findings.md").read_text(
            encoding="utf-8"
        )
        # Table header with the nine statistic columns.
        assert "| Metric | mean | median | std | min | p5 | p25 | p75 | p95 | max |" in report_text
        # All four metric rows for each class section.
        for label in CLASS_LABELS:
            section = report_text.split(f"### {label.title()} (n=", 1)
            assert len(section) > 1, f"missing {label} length section"
            rows = section[1].split("###", 1)[0]
            for metric in ("word_count_raw", "word_count_clean",
                           "char_count_raw", "char_count_clean"):
                assert f"| {metric} |" in rows
        # The documented conventions note.
        assert "sample standard deviation (ddof=1)" in report_text

    def test_report_documents_word_count_methodology(
        self, tmp_path, monkeypatch
    ):
        """The report states the approved §5.2 counting rules for both
        the raw and the cleaned word-count views, and the stopword
        note states the SAVED RUN's observed membership (corrected
        wording: no claim that the filter removes exactly the
        negation signal)."""
        _mock_stopwords(monkeypatch, ["the", "a", "of", "and", "is"])
        _run_orchestrator(tmp_path)
        report_text = (tmp_path / "reports" / "eda_findings.md").read_text(
            encoding="utf-8"
        )
        assert "whitespace split of the original review" in report_text
        assert "[a-z']+` token count of the production-cleaned text" in (
            report_text
        )
        # Corrected stopword note (audit correction A1): display-only
        # filter, saved-run membership observation, no "removes
        # exactly the negation signal" claim, production preprocessing
        # preserves negation, membership is environment-specific.
        assert "NLTK stopword filtering is display-only" in report_text
        assert "In the saved run" in report_text
        assert "removes exactly the negation signal" not in report_text
        assert "preserves negation" in report_text
        assert "environment-specific" in report_text

    def test_cleaning_aggregates_in_json(self, tmp_path):
        """All six §5.6 cleaning-effect measurements appear in the JSON
        summary with real (non-fabricated) values."""
        summary = _run_orchestrator(tmp_path)["summary"]
        agg = summary["cleaning_aggregate"]
        for key in (
            "mean_chars_removed_per_review",
            "median_chars_removed_per_review",
            "mean_token_count_delta_per_review",
            "pct_reviews_with_html_tag",
            "pct_reviews_with_html_entity",
            "markup_share_of_raw_chars",
        ):
            assert key in agg, f"missing §5.6 aggregate in JSON: {key}"
            assert agg[key] >= 0.0
        # The synthetic demo corpus contains tags and entities.
        assert agg["pct_reviews_with_html_tag"] > 0.0
        assert agg["pct_reviews_with_html_entity"] > 0.0
        assert agg["markup_char_count"] > 0

    def test_cleaning_aggregates_in_report(self, tmp_path):
        """The findings report quotes the six §5.6 measurements and
        their documented definitions."""
        _run_orchestrator(tmp_path)
        report_text = (tmp_path / "reports" / "eda_findings.md").read_text(
            encoding="utf-8"
        )
        for phrase in (
            "Mean characters removed per review",
            "Median characters removed per review",
            "Mean token-count delta per review",
            "Reviews containing at least one HTML tag",
            "Reviews containing at least one HTML entity",
            "Markup share of total raw characters",
            "Aggregate measurements (approved plan §5.6)",
        ):
            assert phrase in report_text, f"missing report line: {phrase}"
        # The definitions block explicitly separates markup size from
        # total character reduction.
        assert "deliberately NOT the total character reduction" in (
            report_text
        )

    def test_generated_text_files_use_unix_newlines(self, tmp_path):
        """Byte-stable output convention: the report and JSON are
        written with LF line endings only (no CR bytes)."""
        _run_orchestrator(tmp_path)
        for name in ("eda_findings.md", "eda_summary.json"):
            raw = (tmp_path / "reports" / name).read_bytes()
            assert b"\r" not in raw, f"CR bytes found in {name}"

    def test_cross_label_duplicate_counts_in_json(self, tmp_path):
        """Cross-label duplicate counts are reported in the JSON."""
        text = "an exact duplicate pair with enough words to matter here"
        df = pd.DataFrame({
            "review": [text, text, "a completely different review, truly"],
            "label": [POSITIVE_LABEL, NEGATIVE_LABEL, NEGATIVE_LABEL],
        })
        result = _run_orchestrator(tmp_path, df=df)
        audit = result["summary"]["duplicate_audit"]
        assert audit["cross_label_exact_group_count"] == 1
        assert audit["exact_duplicate_group_count"] == 1
        assert audit["total_reviews"] == 3

    def test_duplicate_audit_thresholds_in_json(self, tmp_path):
        audit = _run_orchestrator(tmp_path)["summary"]["duplicate_audit"]
        config = audit["configuration"]
        assert config["shingle_size"] == 5
        assert config["minhash_permutations"] == 128
        assert config["lsh_bands"] == 16
        assert config["lsh_rows_per_band"] == 8
        assert config["jaccard_threshold"] == 0.8
        assert "row_index_semantics" in audit

    def test_report_duplicate_wording_is_descriptive_only(self, tmp_path):
        """The report must not suggest the audit triggers data removal
        or modelling decisions (RSK-06)."""
        _run_orchestrator(tmp_path)
        report_text = (tmp_path / "reports" / "eda_findings.md").read_text(
            encoding="utf-8"
        )
        assert "inform data-dedup decisions" not in report_text
        assert "descriptive diagnostic" in report_text
        assert "RSK-06" in report_text
        assert "Limitations" in report_text
        assert "Thresholds" in report_text

    def test_report_distinguishes_observations_from_conclusions(
        self, tmp_path
    ):
        _run_orchestrator(tmp_path)
        report_text = (tmp_path / "reports" / "eda_findings.md").read_text(
            encoding="utf-8"
        )
        assert "*Observations (training split only):*" in report_text
        assert "*Informative-only notes" in report_text
        # Corrected negation wording (audit correction A2): the note
        # states the saved run's actual top-20 visibility facts and
        # does not claim that negation-bearing bigrams are visible in
        # the raw frequency tables.
        assert "Negation-bearing bigrams are visible" not in report_text
        assert (
            "`not` is visible in the negative raw unigram top-20"
            in report_text
        )
        assert "no negation-bearing bigram appears" in report_text
        assert "top-20 visibility observation" in report_text

    def test_rating_figure_exists_when_rating_supplied(self, tmp_path):
        result = _run_orchestrator(tmp_path, rating_df=_make_rating_df())
        names = {f["name"] for f in result["figures"]}
        assert "fig_11_rating_distribution" in names
        assert result["summary"]["rating"]["available"] is True
        assert result["summary"]["rating"]["status"] == "computed"

    def test_rating_absent_when_metadata_not_supplied(self, tmp_path):
        result = _run_orchestrator(tmp_path)
        names = {f["name"] for f in result["figures"]}
        assert "fig_11_rating_distribution" not in names
        assert result["summary"]["rating"]["available"] is False
        assert result["summary"]["rating"]["distribution"] is None
        report_text = (tmp_path / "reports" / "eda_findings.md").read_text(
            encoding="utf-8"
        )
        assert "Rating metadata not supplied" in report_text
        # No rating figure fabricated on disk.
        assert not (tmp_path / "figures" / "fig_11_rating_distribution.png").exists()

    def test_summary_keys_stable(self, tmp_path):
        summary = _run_orchestrator(tmp_path)["summary"]
        required_keys = {
            "dataset_row_count", "positive_count", "negative_count",
            "class_balance_check", "length_summary", "cleaning_aggregate",
            "duplicate_audit", "ngram_top_terms", "figures", "rating",
            "training_cache_sha256", "stopwords_available", "environment",
            "timings", "total_elapsed_seconds", "timing_semantics",
            "configuration",
        }
        assert required_keys.issubset(summary.keys())

    def test_return_value_structure(self, tmp_path):
        result = _run_orchestrator(tmp_path)
        for key in ("balance", "length", "ngrams", "cleaning", "audit",
                    "rating", "figures", "summary", "timings",
                    "report_path", "summary_path"):
            assert key in result
        assert "raw" in result["ngrams"]
        assert "filtered" in result["ngrams"]
        assert result["timings"] is result["summary"]["timings"]
        assert result["report_path"] == str(
            tmp_path / "reports" / "eda_findings.md"
        )
        assert result["summary_path"] == str(
            tmp_path / "reports" / "eda_summary.json"
        )

    def test_deterministic_full_figure_set_comparison(
        self, tmp_path, monkeypatch
    ):
        """Full synthetic orchestrator determinism: run the ENTIRE
        pipeline twice in separate temporary output directories —
        same synthetic DataFrame, deterministic stopword data (mocked
        NLTK corpus), synthetic rating metadata — and compare the
        complete filename -> SHA-256 mapping of every generated PNG.

        With stopwords mocked available and rating metadata supplied,
        ALL ELEVEN figures (fig_01 .. fig_11, including
        fig_11_rating_distribution.png) are produced, so the
        comparison covers the complete 11-figure set and legitimately
        asserts byte-identical PNGs across the two runs.

        This test compares two fresh runs in THIS process — it makes
        no claim of byte-identity against any previously generated
        baseline artifact.
        """
        _mock_stopwords(monkeypatch, ["the", "a", "and", "of", "to", "is"])
        df = _make_small_df()
        rating_df = _make_rating_df()

        all_figures = {
            "fig_01_class_balance.png",
            "fig_02_length_words_hist.png",
            "fig_03_length_chars_hist.png",
            "fig_04_length_box.png",
            "fig_05_top_unigrams.png",
            "fig_06_top_unigrams_filtered.png",
            "fig_07_top_bigrams.png",
            "fig_08_top_bigrams_filtered.png",
            "fig_09_cleaning_effect.png",
            "fig_10_duplicate_audit.png",
            "fig_11_rating_distribution.png",
        }

        def run_and_hash(fig_dir: Path):
            run_eda_analysis(
                df,
                figures_dir=fig_dir,
                report_path=fig_dir.parent / "eda_findings.md",
                summary_path=fig_dir.parent / "eda_summary.json",
                rating_df=rating_df,
            )
            produced = {p.name for p in fig_dir.glob("*.png")}
            # All 11 expected figures are produced in BOTH runs
            # (missing ones would silently shrink the comparison).
            assert produced == all_figures, (
                f"unexpected figure set: {produced ^ all_figures}"
            )
            return {
                name: _sha256(fig_dir / name)
                for name in sorted(produced)
            }

        hashes_1 = run_and_hash(tmp_path / "run1" / "figures")
        hashes_2 = run_and_hash(tmp_path / "run2" / "figures")

        assert len(hashes_1) == 11
        assert len(hashes_2) == 11
        assert hashes_1 == hashes_2, (
            "PNG hashes differ between runs: "
            + "; ".join(
                f"{name}: {hashes_1[name]} vs {hashes_2[name]}"
                for name in hashes_1
                if hashes_1[name] != hashes_2[name]
            )
        )

    def test_exact_and_near_duplicate_results_disjoint(self, tmp_path):
        """Exact group members cannot appear in near clusters (R3)."""
        text = "an exact duplicate pair of reviews with enough words in them"
        doc_a = " ".join(["w" + str(j % 26) for j in range(200)])
        doc_b = " ".join(["w" + str(j % 26) for j in range(188)] + ["x"] * 12)
        doc_c = " ".join(["x"] * 12 + ["w" + str(j % 26) for j in range(188)])
        df = pd.DataFrame({
            "review": [text, text, doc_a, doc_b, doc_c],
            "label": [
                POSITIVE_LABEL, NEGATIVE_LABEL, POSITIVE_LABEL,
                POSITIVE_LABEL, POSITIVE_LABEL,
            ],
        })
        result = _run_orchestrator(tmp_path, df=df)

        audit = result["audit"]
        exact_members = set()
        for _, row in audit["exact"].iterrows():
            exact_members.update(row["row_indices"])
        near_members = set()
        for _, row in audit["near"].iterrows():
            near_members.update(row["row_indices"])
        assert exact_members.isdisjoint(near_members)

    def test_t4_duplicate_audit_preserved_in_orchestrator(self, tmp_path):
        """The orchestrator uses the accepted T4 audit verbatim: the
        returned audit carries the full T4 contract."""
        result = _run_orchestrator(tmp_path)
        audit = result["audit"]
        assert set(audit.keys()) == {"exact", "near", "summary"}
        summary = audit["summary"]
        for key in (
            "total_reviews", "exact_duplicate_group_count",
            "exact_duplicated_row_count", "cross_label_exact_group_count",
            "near_cluster_count", "near_cluster_member_row_count",
            "cross_label_near_cluster_count",
            "short_document_exclusion_count", "near_analysis_document_count",
            "lsh_candidate_pair_count", "jaccard_verified_pair_count",
            "configuration", "timings", "row_index_semantics",
        ):
            assert key in summary, f"missing T4 summary key: {key}"

    def test_t3_cleaning_examples_preserved(self, tmp_path):
        """T3 synthetic examples appear in report, no real review text."""
        _run_orchestrator(tmp_path)
        report_text = (tmp_path / "reports" / "eda_findings.md").read_text(
            encoding="utf-8"
        )
        assert "This <br /> is a <b>great</b> movie!" in report_text
        assert "I did not like it at all." in report_text

    def test_no_review_excerpts_in_json(self, tmp_path):
        df = _make_small_df()
        _run_orchestrator(tmp_path, df=df)
        json_text = (tmp_path / "reports" / "eda_summary.json").read_text(
            encoding="utf-8"
        )
        for review in df["review"]:
            assert review not in json_text

    def test_uses_temporary_directories(self, tmp_path):
        df = _make_small_df()
        figures_dir = tmp_path / "custom_figs"
        report_path = tmp_path / "custom_reports" / "findings.md"
        summary_path = tmp_path / "custom_reports" / "summary.json"

        result = run_eda_analysis(
            df, figures_dir=figures_dir,
            report_path=report_path, summary_path=summary_path,
        )

        assert figures_dir.exists()
        assert report_path.exists()
        assert summary_path.exists()
        assert result["report_path"] == str(report_path)
        assert result["summary_path"] == str(summary_path)

    def test_cache_sha256_recorded_when_supplied(self, tmp_path):
        fake_hash = "a1b2c3d4e5f6" * 8
        result = _run_orchestrator(tmp_path, cache_sha256=fake_hash)
        assert result["summary"]["training_cache_sha256"] == fake_hash

    def test_df_not_modified(self, tmp_path):
        df = _make_small_df()
        original = df.copy()
        _run_orchestrator(tmp_path, df=df)
        pd.testing.assert_frame_equal(df, original)


# ---------------------------------------------------------------------
# Single-class report generation (T5 final defect correction 3)
# ---------------------------------------------------------------------


class TestSingleClassReportGeneration:
    """The orchestrator must complete on a training DataFrame that
    contains only ONE sentiment class — no crash, honest
    representation of the missing class (null in JSON, explicit
    wording in the report), and no fabricated zero-valued
    distributions."""

    def _pos_only_df(self) -> pd.DataFrame:
        return pd.DataFrame({
            "review": [
                "great movie with excellent acting throughout",
                "wonderful storytelling and beautiful scenery",
                "a <b>brilliant</b> film &amp; a joy to watch",
            ],
            "label": [POSITIVE_LABEL] * 3,
        })

    def _neg_only_df(self) -> pd.DataFrame:
        return pd.DataFrame({
            "review": [
                "terrible film <br /> a complete waste of time",
                "awful acting and a boring, predictable plot",
            ],
            "label": [NEGATIVE_LABEL] * 2,
        })

    def _assert_run_completed(self, result, tmp_path, present, missing):
        # All three output artifact groups exist.
        assert (tmp_path / "figures").exists()
        report_path = tmp_path / "reports" / "eda_findings.md"
        assert report_path.exists()
        assert (tmp_path / "reports" / "eda_summary.json").exists()
        report_text = report_path.read_text(encoding="utf-8")

        # Base figure set always produced (rating not supplied, so
        # fig_11 is legitimately absent).
        names = {f["name"] for f in result["figures"]}
        base = {
            "fig_01_class_balance", "fig_02_length_words_hist",
            "fig_03_length_chars_hist", "fig_04_length_box",
            "fig_05_top_unigrams", "fig_07_top_bigrams",
            "fig_09_cleaning_effect", "fig_10_duplicate_audit",
        }
        assert base.issubset(names), f"missing figures: {base - names}"
        assert "fig_11_rating_distribution" not in names

        # Honest missing-class statistics: null in JSON, explicit
        # wording in the report — never fabricated zeros.
        by_class = result["summary"]["length_summary"]["by_class"]
        assert set(by_class.keys()) == set(CLASS_LABELS)
        assert by_class[present] is not None
        assert by_class[missing] is None
        assert f"no {missing} reviews" in report_text
        assert f"Mean cleaned review length ({missing}): not available" in (
            report_text
        )
        # The present class keeps its full statistics.
        stats = by_class[present]
        assert stats["n"] >= 1
        assert set(stats.keys()) == {"n"} | {
            "word_count_raw", "word_count_clean",
            "char_count_raw", "char_count_clean",
        }
        for metric in (
            "word_count_raw", "word_count_clean",
            "char_count_raw", "char_count_clean",
        ):
            assert set(stats[metric].keys()) == {
                "mean", "median", "std", "min", "p5", "p25", "p75",
                "p95", "max",
            }

    def test_positive_only_dataframe(self, tmp_path):
        result = _run_orchestrator(tmp_path, df=self._pos_only_df())
        self._assert_run_completed(
            result, tmp_path, present=POSITIVE_LABEL, missing=NEGATIVE_LABEL
        )

    def test_negative_only_dataframe(self, tmp_path):
        result = _run_orchestrator(tmp_path, df=self._neg_only_df())
        self._assert_run_completed(
            result, tmp_path, present=NEGATIVE_LABEL, missing=POSITIVE_LABEL
        )

    def test_both_classes(self, tmp_path):
        """Contrast case: both classes present — normal statistics,
        no missing-class wording."""
        result = _run_orchestrator(tmp_path, df=_make_small_df())
        report_text = (tmp_path / "reports" / "eda_findings.md").read_text(
            encoding="utf-8"
        )
        by_class = result["summary"]["length_summary"]["by_class"]
        assert all(by_class[label] is not None for label in CLASS_LABELS)
        assert "not available — the training DataFrame contains" not in (
            report_text
        )
        assert "Mean cleaned review length: " in report_text

    def test_missing_class_expected_count_mismatch(self, tmp_path):
        """A single-class corpus necessarily fails the approved
        expected-count class-balance check — the report must say so
        (mismatch wording present, matches_expected_counts False)."""
        result = _run_orchestrator(tmp_path, df=self._pos_only_df())
        summary = result["summary"]
        check = summary["class_balance_check"]
        assert check["matches_expected_counts"] is False
        # The single present class cannot match 12,500; the missing
        # class (count 0) cannot either.
        assert check["positive_matches_expected"] is False
        assert check["negative_matches_expected"] is False
        report_text = (tmp_path / "reports" / "eda_findings.md").read_text(
            encoding="utf-8"
        )
        assert "do NOT match the approved expected counts" in report_text
        assert "synthetic or partial demo corpus" in report_text


# ---------------------------------------------------------------------
# Performance measurements section (T5 final defect correction 2)
# ---------------------------------------------------------------------


class TestPerformanceSection:
    """The Markdown findings report must contain the duplicate-audit
    cost measurements and the overall EDA execution time as ACTUAL
    measurements, with clearly defined timing boundaries, consistent
    in meaning with the JSON summary."""

    def _report_and_summary(self, tmp_path):
        result = _run_orchestrator(tmp_path)
        report_text = (
            tmp_path / "reports" / "eda_findings.md"
        ).read_text(encoding="utf-8")
        summary = json.loads(
            (tmp_path / "reports" / "eda_summary.json").read_text(
                encoding="utf-8"
            )
        )
        return result, report_text, summary

    def test_section_present_with_required_content(self, tmp_path):
        _, report_text, summary = self._report_and_summary(tmp_path)
        assert "## 8. Performance Measurements" in report_text
        assert "Duplicate-audit runtime:" in report_text
        assert "candidate pairs" in report_text
        assert "verified pairs" in report_text
        assert "EDA orchestrator elapsed time" in report_text
        assert "Timing boundaries" in report_text
        # Not a hard-coded estimate: the section states actual
        # measurements and the numbers match the JSON (below).

    def test_report_values_equal_json_measurements(self, tmp_path):
        """The Markdown numbers are the same measurements as the JSON:
        duplicate-audit runtime == timings['duplicate_audit'] and
        overall time == total_elapsed_seconds, at the report's
        four-decimal formatting precision."""
        _, report_text, summary = self._report_and_summary(tmp_path)

        runtime = float(
            __import__("re").search(
                r"Duplicate-audit runtime: ([0-9.]+) s", report_text
            ).group(1)
        )
        overall = float(
            __import__("re").search(
                r"EDA orchestrator elapsed time \(inside "
                r"`run_eda_analysis`\): ([0-9.]+) s",
                report_text,
            ).group(1)
        )
        assert runtime == round(
            summary["timings"]["duplicate_audit"], 4
        )
        assert overall == round(summary["total_elapsed_seconds"], 4)

    def test_candidate_and_verified_pairs_match_json(self, tmp_path):
        _, report_text, summary = self._report_and_summary(tmp_path)
        audit = summary["duplicate_audit"]
        assert (
            f"{audit['lsh_candidate_pair_count']:,}" in report_text
        )
        assert (
            f"{audit['jaccard_verified_pair_count']:,}" in report_text
        )

    def test_timing_boundaries_stated_and_honest(self, tmp_path):
        """The report must define its timing boundaries explicitly and
        honestly: the report_writing timer window OVERLAPS the total
        (it is not an independent sequential stage), and the total is
        the EDA orchestrator elapsed time, not the full CLI
        wall-clock time."""
        _, report_text, summary = self._report_and_summary(tmp_path)
        # The total excludes the performance-section formatting, the
        # report file write and the JSON serialization...
        assert "EXCLUDED from the total" in report_text
        # ...and the report-writing timer window overlaps the total
        # (corrected timing semantics: the earlier text wrongly
        # claimed it was NOT included in the total).
        assert "OVERLAPS the total" in report_text
        assert "is NOT included in the total" not in report_text
        assert "must not be added together" in report_text
        # The total is the orchestrator elapsed time; the CLI's
        # cache/data and rating-metadata loading happen before it.
        assert "EDA orchestrator elapsed time" in report_text
        assert "begins inside `run_eda_analysis`" in report_text
        semantics = summary["timing_semantics"]
        assert "excluded" in semantics
        assert "OVERLAPS the total" in semantics
        assert "NOT claimed to be part of the total" not in semantics
        assert "must not be added together" in semantics
        # The boundary description in the report and in the JSON
        # describe the same measurement point.
        assert "immediately before" in report_text
        assert "immediately before" in semantics

    def test_timings_are_actual_positive_measurements(self, tmp_path):
        result, _, summary = self._report_and_summary(tmp_path)
        assert summary["total_elapsed_seconds"] > 0.0
        assert summary["timings"]["duplicate_audit"] > 0.0
        # The audit stage is part of the measured pipeline.
        assert summary["total_elapsed_seconds"] >= (
            summary["timings"]["duplicate_audit"]
        )
        # Returned summary and on-disk JSON are the same object
        # (timing consistency, preserved from prior rounds).
        assert result["summary"]["total_elapsed_seconds"] == (
            summary["total_elapsed_seconds"]
        )


# ---------------------------------------------------------------------
# NLTK graceful degradation
# ---------------------------------------------------------------------


class TestNLTKGracefulDegradation:
    """Stopword lookup failure handling (state isolated by the
    autouse fixture — tests must not leak mocked state)."""

    def test_stopwords_none_skips_filtered_charts(self, monkeypatch):
        import nltk.corpus
        mock_stopwords = MagicMock()
        mock_stopwords.words.side_effect = LookupError("not found")
        monkeypatch.setattr(nltk.corpus, "stopwords", mock_stopwords)
        monkeypatch.setattr(nltk, "download", lambda *a, **k: None)

        stopset = get_display_stopwords()
        assert stopset is None

        # Raw charts still work
        df = _make_small_df()
        ngram_df = top_ngrams(df, subset=POSITIVE_LABEL, n=1, k=5, stopwords=None)
        assert len(ngram_df) > 0

    def test_stopwords_available_creates_filtered_charts(self, monkeypatch):
        _mock_stopwords(monkeypatch, ["the", "a", "an", "and", "or", "but"])
        stopset = get_display_stopwords()
        assert stopset is not None

        df = _make_small_df()
        ngram_df = top_ngrams(
            df, subset=POSITIVE_LABEL, n=1, k=5, stopwords=stopset
        )
        assert len(ngram_df) > 0

    def test_mocked_state_not_leaked_to_next_call(self, monkeypatch):
        """After a mocked-unavailable lookup, a later call re-attempts."""
        import nltk.corpus
        mock_missing = MagicMock()
        mock_missing.words.side_effect = LookupError("not found")
        monkeypatch.setattr(nltk.corpus, "stopwords", mock_missing)
        monkeypatch.setattr(nltk, "download", lambda *a, **k: None)

        assert get_display_stopwords() is None

        # A fresh process-like state: the cache is reset by the autouse
        # fixture for the NEXT test, so a successful lookup in a later
        # test is not blocked by this None.
        get_display_stopwords._attempted = False
        get_display_stopwords._cache = None
        mock_ok = MagicMock()
        mock_ok.words.return_value = ["the", "a"]
        monkeypatch.setattr(nltk.corpus, "stopwords", mock_ok)
        stopset = get_display_stopwords()
        assert stopset == {"the", "a"}


# ---------------------------------------------------------------------
# JSON serialization helper tests
# ---------------------------------------------------------------------


class TestJsonSerializable:
    """Tests for _json_serializable()."""

    def test_numpy_int_converted(self):
        assert _json_serializable(np.int64(42)) == 42

    def test_numpy_float_converted(self):
        assert _json_serializable(np.float64(3.14)) == 3.14

    def test_numpy_nan_becomes_none(self):
        assert _json_serializable(np.float64("nan")) is None

    def test_plain_float_nan_becomes_none(self):
        assert _json_serializable(float("nan")) is None

    def test_plain_float_inf_becomes_none(self):
        assert _json_serializable(float("inf")) is None
        assert _json_serializable(float("-inf")) is None

    def test_numpy_array_converted(self):
        assert _json_serializable(np.array([1, 2, 3])) == [1, 2, 3]

    def test_dict_converted(self):
        result = _json_serializable({"a": np.int64(1), "b": "hello"})
        assert result == {"a": 1, "b": "hello"}

    def test_native_types_unchanged(self):
        assert _json_serializable("hello") == "hello"
        assert _json_serializable(42) == 42
        assert _json_serializable(None) is None
        assert _json_serializable(True) is True

    def test_nan_inside_nested_structure(self):
        result = _json_serializable({"x": [1.0, float("nan")], "y": {"z": float("inf")}})
        assert result == {"x": [1.0, None], "y": {"z": None}}


# ---------------------------------------------------------------------
# Figure name validation tests
# ---------------------------------------------------------------------


class TestFigureNameValidation:
    """Tests for _validate_figure_name()."""

    def test_valid_name_passes(self):
        _validate_figure_name("plot.png")  # should not raise

    def test_empty_name_raises(self):
        with pytest.raises(ValueError, match="empty"):
            _validate_figure_name("")

    def test_path_separator_raises(self):
        with pytest.raises(ValueError, match="path separators"):
            _validate_figure_name("a/b.png")
        with pytest.raises(ValueError, match="path separators"):
            _validate_figure_name("a\\b.png")

    def test_parent_traversal_raises(self):
        with pytest.raises(ValueError, match=r"\.\."):
            _validate_figure_name("..\\x.png")

    def test_whitespace_name_raises(self):
        with pytest.raises(ValueError, match="whitespace"):
            _validate_figure_name(" plot.png")


# ---------------------------------------------------------------------
# T6 — Headless EDA CLI tests
# ---------------------------------------------------------------------

def _t6_make_small_df() -> pd.DataFrame:
    """Small synthetic labelled DataFrame for CLI tests."""
    return pd.DataFrame({
        "review": [
            "great movie with excellent acting",
            "terrible film waste of time",
            "good story but slow pacing",
            "bad acting and worse script",
        ],
        "label": [
            "positive", "negative", "positive", "negative",
        ],
    })


def _t6_make_rating_df() -> pd.DataFrame:
    """Small synthetic rating DataFrame with rating column."""
    return pd.DataFrame({
        "review": [
            "great movie with excellent acting",
            "terrible film waste of time",
            "good story but slow pacing",
            "bad acting and worse script",
        ],
        "label": [
            "positive", "negative", "positive", "negative",
        ],
        "rating": [9, 2, 7, 1],
    })


def _make_orchestrator_result(tmp_path: Path) -> dict:
    """Build a realistic run_eda_analysis return dict for summary tests."""
    figures_dir = tmp_path / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    return {
        "balance": pd.DataFrame({
            "label": ["negative", "positive"],
            "count": [2, 2],
            "proportion": [0.5, 0.5],
        }),
        "length": pd.DataFrame({
            "label": ["negative", "negative", "positive", "positive"],
            "word_count_raw": [4, 5, 5, 4],
            "word_count_clean": [4, 5, 5, 4],
            "char_count_raw": [20, 25, 25, 20],
            "char_count_clean": [20, 25, 25, 20],
        }),
        "ngrams": {"raw": {}, "filtered": {}},
        "cleaning": {
            "aggregate": {
                "total_reviews": 4,
                "changed_reviews": 0,
                "raw_char_count": 90,
                "cleaned_char_count": 90,
                "chars_removed": 0,
                "pct_chars_removed": 0.0,
                "raw_token_count": 18,
                "cleaned_token_count": 18,
                "reviews_with_token_count_change": 0,
                "mean_chars_removed_per_review": 0.0,
                "median_chars_removed_per_review": 0.0,
                "mean_token_count_delta_per_review": 0.0,
                "pct_reviews_with_html_tag": 0.0,
                "pct_reviews_with_html_entity": 0.0,
                "markup_share_of_raw_chars": 0.0,
                "markup_char_count": 0,
            },
            "examples": [
                {"raw": "This <br /> is a <b>great</b> movie!",
                 "cleaned": "this is a great movie!"},
            ],
        },
        "audit": {
            "exact": pd.DataFrame({
                "group_id": pd.Series([], dtype="int64"),
                "size": pd.Series([], dtype="int64"),
                "row_indices": pd.Series([], dtype=object),
                "labels": pd.Series([], dtype=object),
                "cross_label": pd.Series([], dtype=bool),
            }),
            "near": pd.DataFrame({
                "cluster_id": pd.Series([], dtype="int64"),
                "size": pd.Series([], dtype="int64"),
                "row_indices": pd.Series([], dtype=object),
                "labels": pd.Series([], dtype=object),
                "cross_label": pd.Series([], dtype=bool),
                "min_jaccard": pd.Series([], dtype="float64"),
                "mean_jaccard": pd.Series([], dtype="float64"),
            }),
            "summary": {
                "total_reviews": 4,
                "exact_duplicate_group_count": 0,
                "exact_duplicated_row_count": 0,
                "cross_label_exact_group_count": 0,
                "near_cluster_count": 0,
                "near_cluster_member_row_count": 0,
                "cross_label_near_cluster_count": 0,
                "near_analysis_document_count": 4,
                "lsh_candidate_pair_count": 0,
                "jaccard_verified_pair_count": 0,
                "short_document_exclusion_count": 0,
                "configuration": {
                    "shingle_size": 5,
                    "minhash_permutations": 128,
                    "lsh_bands": 16,
                    "lsh_rows_per_band": 8,
                    "jaccard_threshold": 0.8,
                    "hash_seed": 42,
                    "prime_modulus": 2**61 - 1,
                },
                "row_index_semantics": "zero-based positional",
            },
        },
        "rating": None,
        "figures": [
            {"name": "fig_01_class_balance",
             "file": "fig_01_class_balance.png",
             "path": str(figures_dir / "fig_01_class_balance.png"),
             "link": "figures/fig_01_class_balance.png"},
        ],
        "summary": {
            "dataset_row_count": 4,
            "positive_count": 2,
            "negative_count": 2,
            "class_balance_check": {
                "positive_count": 2,
                "negative_count": 2,
                "expected_positive_count": 12500,
                "expected_negative_count": 12500,
                "positive_matches_expected": False,
                "negative_matches_expected": False,
                "matches_expected_counts": False,
                "pairwise_balanced": True,
            },
            "length_summary": {
                "mean_word_count_raw": 4.5,
                "mean_word_count_clean": 4.5,
                "mean_char_count_raw": 22.5,
                "mean_char_count_clean": 22.5,
            },
            "cleaning_aggregate": {
                "total_reviews": 4,
                "changed_reviews": 0,
                "raw_char_count": 90,
                "cleaned_char_count": 90,
                "chars_removed": 0,
                "pct_chars_removed": 0.0,
                "raw_token_count": 18,
                "cleaned_token_count": 18,
                "reviews_with_token_count_change": 0,
            },
            "duplicate_audit": {
                "total_reviews": 4,
                "exact_duplicate_group_count": 0,
                "exact_duplicated_row_count": 0,
                "cross_label_exact_group_count": 0,
                "near_cluster_count": 0,
                "near_cluster_member_row_count": 0,
                "cross_label_near_cluster_count": 0,
                "near_analysis_document_count": 4,
                "lsh_candidate_pair_count": 0,
                "jaccard_verified_pair_count": 0,
                "short_document_exclusion_count": 0,
                "configuration": {
                    "shingle_size": 5,
                    "minhash_permutations": 128,
                    "lsh_bands": 16,
                    "lsh_rows_per_band": 8,
                    "jaccard_threshold": 0.8,
                    "hash_seed": 42,
                },
                "row_index_semantics": "zero-based positional",
            },
            "ngram_top_terms": {},
            "figures": [
                {"name": "fig_01_class_balance",
                 "file": "fig_01_class_balance.png",
                 "path": str(figures_dir / "fig_01_class_balance.png"),
                 "link": "figures/fig_01_class_balance.png"},
            ],
            "rating": {
                "available": False,
                "status": "not_supplied",
                "distribution": None,
            },
            "training_cache_sha256": "a1b2c3d4e5f6" * 8,
            "stopwords_available": True,
            "environment": {
                "python": "3.11.9",
                "platform": "Windows-10",
                "pandas": "2.2.3",
                "numpy": "1.26.4",
                "scikit_learn": "1.5.2",
                "matplotlib": "3.9.2",
                "matplotlib_backend": "Agg",
                "nltk": "3.9.1",
            },
            "timings": {
                "class_balance": 0.001,
                "length_distributions": 0.002,
                "ngrams": 0.003,
                "cleaning_effect": 0.001,
                "duplicate_audit": 0.050,
                "plot_generation": 0.100,
                "report_writing": 0.010,
            },
            "total_elapsed_seconds": 0.167,
            "timing_semantics": "wall-clock seconds",
            "configuration": {
                "eda_figure_dpi": 150,
                "eda_top_k_terms": 20,
                "class_colors": {"negative": "#4C72B0", "positive": "#DD8452"},
                "duplicate_shingle_size": 5,
                "duplicate_minhash_permutations": 128,
                "duplicate_lsh_bands": 16,
                "duplicate_lsh_rows_per_band": 8,
                "duplicate_jaccard_threshold": 0.8,
                "duplicate_hash_seed": 42,
            },
        },
        "timings": {
            "class_balance": 0.001,
            "length_distributions": 0.002,
            "ngrams": 0.003,
            "cleaning_effect": 0.001,
            "duplicate_audit": 0.050,
            "plot_generation": 0.100,
            "report_writing": 0.010,
        },
        "report_path": str(tmp_path / "reports" / "eda_findings.md"),
        "summary_path": str(tmp_path / "reports" / "eda_summary.json"),
    }


# ---------------------------------------------------------------------
# A. CLI interface
# ---------------------------------------------------------------------


class TestCLIInterface:
    """Tests for the CLI interface (requirement A)."""

    def test_help_displays_usage(self):
        """--help displays useful usage and exits 0."""
        parser = build_parser()
        with pytest.raises(SystemExit) as excinfo:
            parser.parse_args(["--help"])
        assert excinfo.value.code == 0

    def test_no_mandatory_arguments(self):
        """Normal execution requires no mandatory command-line argument."""
        parser = build_parser()
        args = parser.parse_args([])
        assert args.figures_dir is None
        assert args.report_path is None
        assert args.summary_path is None

    def test_no_skip_near_duplicates_option(self):
        """No --skip-near-duplicates option exists (strict exclusion)."""
        parser = build_parser()
        dests = [a.dest for a in parser._actions]
        assert "skip_near_duplicates" not in dests

    def test_importing_cli_module_does_not_run_eda(self, monkeypatch):
        """Importing the CLI module does not load data or execute EDA."""
        called = {"loaded": False}

        def fake_from_processed_cache(*args, **kwargs):
            called["loaded"] = True
            raise AssertionError("from_processed_cache should not be called on import")

        monkeypatch.setattr("scripts.run_eda.from_processed_cache", fake_from_processed_cache)
        importlib.reload(__import__("scripts.run_eda", fromlist=["main"]))
        assert not called["loaded"]


# ---------------------------------------------------------------------
# B. Headless behaviour
# ---------------------------------------------------------------------


class TestHeadlessBehaviour:
    """Tests for headless Matplotlib configuration (requirement B)."""

    def test_agg_backend_configured_before_eda_import(self):
        """Matplotlib Agg backend is set before src.eda is imported.

        Inspects the actual source of ``_init_runtime()`` (not the whole
        module, whose comments also mention the call) so the ordering
        check reflects executable code.
        """
        import scripts.run_eda as run_eda_module
        function_source = inspect.getsource(run_eda_module._init_runtime)
        # matplotlib.use("Agg") must appear before "from src.eda import"
        agg_index = function_source.find('matplotlib.use("Agg")')
        eda_import_index = function_source.find("from src.eda import")
        assert agg_index != -1, "matplotlib.use('Agg') not found in _init_runtime()"
        assert eda_import_index != -1, "from src.eda import not found in _init_runtime()"
        assert agg_index < eda_import_index, (
            "matplotlib.use('Agg') must be configured before importing src.eda"
        )

    def test_module_source_compiles_without_syntax_warning(self):
        """The CLI module compiles without SyntaxWarning (escape sequences).

        Regression test: the module docstring contains Windows backslash
        paths; a non-raw docstring emits SyntaxWarning on Python 3.12+.
        """
        import warnings
        import scripts.run_eda as run_eda_module
        source = Path(run_eda_module.__file__).read_text(encoding="utf-8")
        with warnings.catch_warnings():
            warnings.simplefilter("error", SyntaxWarning)
            compile(source, str(run_eda_module.__file__), "exec")

    def test_help_exits_without_importing_eda_stack(self, monkeypatch):
        """--help exits 0 without importing src.eda (parse before init)."""
        import scripts.run_eda as run_eda_module
        monkeypatch.setattr(run_eda_module, "run_eda_analysis", None)
        with pytest.raises(SystemExit) as excinfo:
            run_eda_module.main(["--help"])
        assert excinfo.value.code == 0
        # _init_runtime() must NOT have run for --help: the lazy
        # orchestrator reference is still the unset placeholder.
        assert run_eda_module.run_eda_analysis is None

    def test_cli_does_not_require_graphical_display(self, monkeypatch):
        """The CLI configures Agg at runtime (no display required).

        The backend is configured inside _init_runtime(), called by main(),
        not at module import time. Calling _init_runtime() simulates the
        runtime initialization that main() performs.
        """
        import scripts.run_eda as run_eda_module
        run_eda_module._init_runtime()
        assert matplotlib.get_backend() == "Agg"

    def test_cli_subprocess_configures_agg_before_plotting_import(self):
        """Subprocess test: running the CLI configures Agg before
        importing the plotting module, without changing the parent's backend."""
        import subprocess
        import sys

        child_script = (
            "import matplotlib\n"
            "backend_before = matplotlib.get_backend()\n"
            "import scripts.run_eda as m\n"
            "backend_after_import = matplotlib.get_backend()\n"
            "m._init_runtime()\n"
            "backend_after_init = matplotlib.get_backend()\n"
            "print(f\"{backend_before}|{backend_after_import}|{backend_after_init}\")\n"
        )

        completed = subprocess.run(
            [sys.executable, "-c", child_script],
            capture_output=True,
            text=True,
            cwd=str(Path(__file__).resolve().parents[1]),
            timeout=60,
        )
        assert completed.returncode == 0, completed.stderr
        before, after_import, after_init = completed.stdout.strip().split("|")
        # Importing scripts.run_eda must NOT change the backend
        assert after_import == before, (
            f"Importing run_eda changed backend: {before} -> {after_import}"
        )
        # _init_runtime() must switch to Agg
        assert after_init == "Agg", (
            f"_init_runtime() did not set Agg backend: {after_init}"
        )


# ---------------------------------------------------------------------
# C. Existing-cache path
# ---------------------------------------------------------------------


class TestExistingCachePath:
    """Tests for the existing-cache code path (requirement C)."""

    def test_from_processed_cache_called_when_cache_exists(self, tmp_path, monkeypatch):
        """from_processed_cache() is called when the cache exists."""
        df = _t6_make_small_df()
        cache_called = {"called": False}

        def fake_from_processed_cache(cache_path=None):
            cache_called["called"] = True
            return df

        def fake_calculate_sha256(filepath, chunk_size=65536):
            return "fakehash" * 8

        mock_result = _make_orchestrator_result(tmp_path)
        orchestrator_called = {"called": False}

        def fake_run_eda_analysis(df_arg, *, figures_dir, report_path=None,
                                  summary_path=None, rating_df=None,
                                  cache_sha256=None):
            orchestrator_called["called"] = True
            assert cache_sha256 == "fakehash" * 8
            return mock_result

        monkeypatch.setattr("scripts.run_eda.from_processed_cache", fake_from_processed_cache)
        monkeypatch.setattr("scripts.run_eda.calculate_sha256", fake_calculate_sha256)
        monkeypatch.setattr("scripts.run_eda.run_eda_analysis", fake_run_eda_analysis)
        monkeypatch.setattr("scripts.run_eda.load_rating_metadata", lambda: None)
        monkeypatch.setattr("scripts.run_eda.FIGURES_DIR", tmp_path / "figures")
        monkeypatch.setattr("scripts.run_eda.DEFAULT_REPORT_PATH",
                            tmp_path / "reports" / "eda_findings.md")
        monkeypatch.setattr("scripts.run_eda.DEFAULT_SUMMARY_PATH",
                            tmp_path / "reports" / "eda_summary.json")

        exit_code = main([])
        assert exit_code == 0
        assert cache_called["called"]
        assert orchestrator_called["called"]

    def test_cache_rebuilding_not_performed_when_cache_exists(self, tmp_path, monkeypatch):
        """Cache rebuilding is not performed when the cache exists."""
        df = _t6_make_small_df()
        load_called = {"called": False}
        to_cache_called = {"called": False}

        def fake_from_processed_cache(cache_path=None):
            return df

        def fake_load_training_split(dataset_dir):
            load_called["called"] = True
            raise AssertionError("load_training_split should not be called when cache exists")

        def fake_to_processed_cache(train_df, cache_path=None):
            to_cache_called["called"] = True
            raise AssertionError("to_processed_cache should not be called when cache exists")

        mock_result = _make_orchestrator_result(tmp_path)
        monkeypatch.setattr("scripts.run_eda.from_processed_cache", fake_from_processed_cache)
        monkeypatch.setattr("scripts.run_eda.load_training_split", fake_load_training_split)
        monkeypatch.setattr("scripts.run_eda.to_processed_cache", fake_to_processed_cache)
        monkeypatch.setattr("scripts.run_eda.calculate_sha256",
                            lambda filepath, chunk_size=65536: "hash" * 8)
        monkeypatch.setattr("scripts.run_eda.run_eda_analysis",
                            lambda df_arg, **kwargs: mock_result)
        monkeypatch.setattr("scripts.run_eda.load_rating_metadata", lambda: None)
        monkeypatch.setattr("scripts.run_eda.FIGURES_DIR", tmp_path / "figures")
        monkeypatch.setattr("scripts.run_eda.DEFAULT_REPORT_PATH",
                            tmp_path / "reports" / "eda_findings.md")
        monkeypatch.setattr("scripts.run_eda.DEFAULT_SUMMARY_PATH",
                            tmp_path / "reports" / "eda_summary.json")

        exit_code = main([])
        assert exit_code == 0
        assert not load_called["called"]
        assert not to_cache_called["called"]

    def test_correct_output_paths_passed_to_orchestrator(self, tmp_path, monkeypatch):
        """The correct configured output paths are passed to run_eda_analysis."""
        df = _t6_make_small_df()
        captured = {}

        def fake_from_processed_cache(cache_path=None):
            return df

        def fake_run_eda_analysis(df_arg, *, figures_dir, report_path=None,
                                  summary_path=None, rating_df=None,
                                  cache_sha256=None):
            captured["figures_dir"] = figures_dir
            captured["report_path"] = report_path
            captured["summary_path"] = summary_path
            return _make_orchestrator_result(tmp_path)

        figures_dir = tmp_path / "my_figures"
        report_path = tmp_path / "my_reports" / "findings.md"
        summary_path = tmp_path / "my_reports" / "summary.json"

        monkeypatch.setattr("scripts.run_eda.from_processed_cache", fake_from_processed_cache)
        monkeypatch.setattr("scripts.run_eda.calculate_sha256",
                            lambda filepath, chunk_size=65536: "hash" * 8)
        monkeypatch.setattr("scripts.run_eda.run_eda_analysis", fake_run_eda_analysis)
        monkeypatch.setattr("scripts.run_eda.load_rating_metadata", lambda: None)
        monkeypatch.setattr("scripts.run_eda.FIGURES_DIR", figures_dir)
        monkeypatch.setattr("scripts.run_eda.DEFAULT_REPORT_PATH", report_path)
        monkeypatch.setattr("scripts.run_eda.DEFAULT_SUMMARY_PATH", summary_path)

        exit_code = main([])
        assert exit_code == 0
        assert captured["figures_dir"] == figures_dir
        assert captured["report_path"] == report_path
        assert captured["summary_path"] == summary_path

    def test_cache_sha256_passed_to_orchestrator(self, tmp_path, monkeypatch):
        """Cache SHA-256 is passed to run_eda_analysis."""
        df = _t6_make_small_df()
        captured = {}

        def fake_from_processed_cache(cache_path=None):
            return df

        def fake_calculate_sha256(filepath, chunk_size=65536):
            return "abcdef1234567890" * 8

        def fake_run_eda_analysis(df_arg, *, figures_dir, report_path=None,
                                  summary_path=None, rating_df=None,
                                  cache_sha256=None):
            captured["cache_sha256"] = cache_sha256
            return _make_orchestrator_result(tmp_path)

        monkeypatch.setattr("scripts.run_eda.from_processed_cache", fake_from_processed_cache)
        monkeypatch.setattr("scripts.run_eda.calculate_sha256", fake_calculate_sha256)
        monkeypatch.setattr("scripts.run_eda.run_eda_analysis", fake_run_eda_analysis)
        monkeypatch.setattr("scripts.run_eda.load_rating_metadata", lambda: None)
        monkeypatch.setattr("scripts.run_eda.FIGURES_DIR", tmp_path / "figures")
        monkeypatch.setattr("scripts.run_eda.DEFAULT_REPORT_PATH",
                            tmp_path / "reports" / "eda_findings.md")
        monkeypatch.setattr("scripts.run_eda.DEFAULT_SUMMARY_PATH",
                            tmp_path / "reports" / "eda_summary.json")

        exit_code = main([])
        assert exit_code == 0
        assert captured["cache_sha256"] == "abcdef1234567890" * 8

    def test_rating_metadata_from_training_loader_when_available(self, tmp_path, monkeypatch):
        """Rating metadata is obtained from the training-only loader when available."""
        df = _t6_make_small_df()
        rating_df = _t6_make_rating_df()
        load_called = {"called": False}

        def fake_from_processed_cache(cache_path=None):
            return df

        def fake_load_training_split(dataset_dir):
            load_called["called"] = True
            return rating_df

        def fake_run_eda_analysis(df_arg, *, figures_dir, report_path=None,
                                  summary_path=None, rating_df=None,
                                  cache_sha256=None):
            assert rating_df is not None
            assert "rating" in rating_df.columns
            return _make_orchestrator_result(tmp_path)

        monkeypatch.setattr("scripts.run_eda.from_processed_cache", fake_from_processed_cache)
        monkeypatch.setattr("scripts.run_eda.load_training_split", fake_load_training_split)
        monkeypatch.setattr("scripts.run_eda.calculate_sha256",
                            lambda filepath, chunk_size=65536: "hash" * 8)
        monkeypatch.setattr("scripts.run_eda.run_eda_analysis", fake_run_eda_analysis)
        monkeypatch.setattr("scripts.run_eda.FIGURES_DIR", tmp_path / "figures")
        monkeypatch.setattr("scripts.run_eda.DEFAULT_REPORT_PATH",
                            tmp_path / "reports" / "eda_findings.md")
        monkeypatch.setattr("scripts.run_eda.DEFAULT_SUMMARY_PATH",
                            tmp_path / "reports" / "eda_summary.json")

        exit_code = main([])
        assert exit_code == 0
        assert load_called["called"]

    def test_orchestrator_called_exactly_once(self, tmp_path, monkeypatch):
        """The orchestrator is called exactly once."""
        df = _t6_make_small_df()
        call_count = {"count": 0}

        def fake_from_processed_cache(cache_path=None):
            return df

        def fake_run_eda_analysis(df_arg, *, figures_dir, report_path=None,
                                  summary_path=None, rating_df=None,
                                  cache_sha256=None):
            call_count["count"] += 1
            return _make_orchestrator_result(tmp_path)

        monkeypatch.setattr("scripts.run_eda.from_processed_cache", fake_from_processed_cache)
        monkeypatch.setattr("scripts.run_eda.calculate_sha256",
                            lambda filepath, chunk_size=65536: "hash" * 8)
        monkeypatch.setattr("scripts.run_eda.run_eda_analysis", fake_run_eda_analysis)
        monkeypatch.setattr("scripts.run_eda.load_rating_metadata", lambda: None)
        monkeypatch.setattr("scripts.run_eda.FIGURES_DIR", tmp_path / "figures")
        monkeypatch.setattr("scripts.run_eda.DEFAULT_REPORT_PATH",
                            tmp_path / "reports" / "eda_findings.md")
        monkeypatch.setattr("scripts.run_eda.DEFAULT_SUMMARY_PATH",
                            tmp_path / "reports" / "eda_summary.json")

        exit_code = main([])
        assert exit_code == 0
        assert call_count["count"] == 1


# ---------------------------------------------------------------------
# D. Missing-cache path
# ---------------------------------------------------------------------


class TestMissingCachePath:
    """Tests for the missing-cache code path (requirement D)."""

    def test_missing_cache_triggers_rebuilding(self, tmp_path, monkeypatch):
        """A genuine FileNotFoundError for the cache triggers rebuilding."""
        df = _t6_make_small_df()
        rating_df = _t6_make_rating_df()
        from_cache_calls = {"count": 0}
        load_calls = {"count": 0}
        to_cache_calls = {"count": 0}

        def fake_from_processed_cache(cache_path=None):
            from_cache_calls["count"] += 1
            if from_cache_calls["count"] == 1:
                raise FileNotFoundError("cache not found")
            return df

        def fake_load_training_split(dataset_dir):
            load_calls["count"] += 1
            return rating_df

        def fake_to_processed_cache(train_df, cache_path=None):
            to_cache_calls["count"] += 1
            return cache_path or DEFAULT_CACHE_PATH

        mock_result = _make_orchestrator_result(tmp_path)
        monkeypatch.setattr("scripts.run_eda.from_processed_cache", fake_from_processed_cache)
        monkeypatch.setattr("scripts.run_eda.load_training_split", fake_load_training_split)
        monkeypatch.setattr("scripts.run_eda.to_processed_cache", fake_to_processed_cache)
        monkeypatch.setattr("scripts.run_eda.calculate_sha256",
                            lambda filepath, chunk_size=65536: "rebuilt_hash" * 8)
        monkeypatch.setattr("scripts.run_eda.run_eda_analysis",
                            lambda df_arg, **kwargs: mock_result)
        # load_rating_metadata is NOT mocked separately — it will call the
        # mocked load_training_split and return rating_df naturally.
        monkeypatch.setattr("scripts.run_eda.FIGURES_DIR", tmp_path / "figures")
        monkeypatch.setattr("scripts.run_eda.DEFAULT_REPORT_PATH",
                            tmp_path / "reports" / "eda_findings.md")
        monkeypatch.setattr("scripts.run_eda.DEFAULT_SUMMARY_PATH",
                            tmp_path / "reports" / "eda_summary.json")

        exit_code = main([])
        assert exit_code == 0
        assert from_cache_calls["count"] == 2  # first fails, second succeeds after rebuild
        assert load_calls["count"] >= 1  # load_training_split was called
        assert to_cache_calls["count"] == 1

    def test_load_training_split_called_with_data_dir(self, tmp_path, monkeypatch):
        """load_training_split(DATASET_DIR) is called during cache rebuild."""
        df = _t6_make_small_df()
        rating_df = _t6_make_rating_df()
        captured_dir = {}
        from_cache_calls = {"count": 0}

        def fake_from_processed_cache(cache_path=None):
            from_cache_calls["count"] += 1
            if from_cache_calls["count"] == 1:
                raise FileNotFoundError("cache not found")
            return df

        def fake_load_training_split(dataset_dir):
            captured_dir["dir"] = dataset_dir
            return rating_df

        def fake_to_processed_cache(train_df, cache_path=None):
            return cache_path or DEFAULT_CACHE_PATH

        mock_result = _make_orchestrator_result(tmp_path)
        monkeypatch.setattr("scripts.run_eda.from_processed_cache", fake_from_processed_cache)
        monkeypatch.setattr("scripts.run_eda.load_training_split", fake_load_training_split)
        monkeypatch.setattr("scripts.run_eda.to_processed_cache", fake_to_processed_cache)
        monkeypatch.setattr("scripts.run_eda.calculate_sha256",
                            lambda filepath, chunk_size=65536: "hash" * 8)
        monkeypatch.setattr("scripts.run_eda.run_eda_analysis",
                            lambda df_arg, **kwargs: mock_result)
        # load_rating_metadata not mocked — calls the mocked load_training_split
        monkeypatch.setattr("scripts.run_eda.FIGURES_DIR", tmp_path / "figures")
        monkeypatch.setattr("scripts.run_eda.DEFAULT_REPORT_PATH",
                            tmp_path / "reports" / "eda_findings.md")
        monkeypatch.setattr("scripts.run_eda.DEFAULT_SUMMARY_PATH",
                            tmp_path / "reports" / "eda_summary.json")

        exit_code = main([])
        assert exit_code == 0
        assert captured_dir["dir"] == DATASET_DIR

    def test_rebuilt_cache_hash_passed_to_orchestrator(self, tmp_path, monkeypatch):
        """The correct cache hash is calculated after rebuilding."""
        df = _t6_make_small_df()
        rating_df = _t6_make_rating_df()
        captured_hash = {}
        from_cache_calls = {"count": 0}

        def fake_from_processed_cache(cache_path=None):
            from_cache_calls["count"] += 1
            if from_cache_calls["count"] == 1:
                raise FileNotFoundError("cache not found")
            return df

        def fake_load_training_split(dataset_dir):
            return rating_df

        def fake_to_processed_cache(train_df, cache_path=None):
            return cache_path or DEFAULT_CACHE_PATH

        def fake_calculate_sha256(filepath, chunk_size=65536):
            captured_hash["hash"] = "post_rebuild_hash" * 8
            return captured_hash["hash"]

        mock_result = _make_orchestrator_result(tmp_path)
        monkeypatch.setattr("scripts.run_eda.from_processed_cache", fake_from_processed_cache)
        monkeypatch.setattr("scripts.run_eda.load_training_split", fake_load_training_split)
        monkeypatch.setattr("scripts.run_eda.to_processed_cache", fake_to_processed_cache)
        monkeypatch.setattr("scripts.run_eda.calculate_sha256", fake_calculate_sha256)
        monkeypatch.setattr("scripts.run_eda.run_eda_analysis",
                            lambda df_arg, **kwargs: mock_result)
        # load_rating_metadata not mocked — calls the mocked load_training_split
        monkeypatch.setattr("scripts.run_eda.FIGURES_DIR", tmp_path / "figures")
        monkeypatch.setattr("scripts.run_eda.DEFAULT_REPORT_PATH",
                            tmp_path / "reports" / "eda_findings.md")
        monkeypatch.setattr("scripts.run_eda.DEFAULT_SUMMARY_PATH",
                            tmp_path / "reports" / "eda_summary.json")

        exit_code = main([])
        assert exit_code == 0
        assert captured_hash["hash"] == "post_rebuild_hash" * 8


# ---------------------------------------------------------------------
# E. Error cases
# ---------------------------------------------------------------------


class TestErrorCases:
    """Tests for error handling and exit codes (requirement E)."""

    def test_missing_cache_and_missing_raw_data(self, tmp_path, monkeypatch):
        """Missing cache and missing raw training data → non-zero exit."""
        def fake_from_processed_cache(cache_path=None):
            raise FileNotFoundError("cache not found")

        def fake_load_training_split(dataset_dir):
            raise FileNotFoundError("raw data not found")

        monkeypatch.setattr("scripts.run_eda.from_processed_cache", fake_from_processed_cache)
        monkeypatch.setattr("scripts.run_eda.load_training_split", fake_load_training_split)

        exit_code = main([])
        assert exit_code != 0

    def test_corrupt_cache_not_rebuilt(self, tmp_path, monkeypatch):
        """A corrupt cache must not silently trigger rebuilding."""
        rebuild_called = {"called": False}

        def fake_from_processed_cache(cache_path=None):
            # File exists but corrupt — pd.read_csv would raise, not FileNotFoundError
            raise ValueError("corrupt cache: bad gzip file")

        def fake_load_training_split(dataset_dir):
            rebuild_called["called"] = True
            raise AssertionError("load_training_split should not be called for corrupt cache")

        monkeypatch.setattr("scripts.run_eda.from_processed_cache", fake_from_processed_cache)
        monkeypatch.setattr("scripts.run_eda.load_training_split", fake_load_training_split)

        exit_code = main([])
        assert exit_code != 0
        assert not rebuild_called["called"]

    def test_permission_error_returns_nonzero(self, tmp_path, monkeypatch):
        """Permission/read error → non-zero exit."""
        def fake_from_processed_cache(cache_path=None):
            raise PermissionError("access denied")

        monkeypatch.setattr("scripts.run_eda.from_processed_cache", fake_from_processed_cache)

        exit_code = main([])
        assert exit_code != 0

    def test_unexpected_loader_error_returns_nonzero(self, tmp_path, monkeypatch):
        """Unexpected loader error → non-zero exit."""
        def fake_from_processed_cache(cache_path=None):
            raise RuntimeError("unexpected failure")

        monkeypatch.setattr("scripts.run_eda.from_processed_cache", fake_from_processed_cache)

        exit_code = main([])
        assert exit_code != 0

    def test_rating_loader_error_returns_nonzero(self, tmp_path, monkeypatch, capsys):
        """Non-FileNotFoundError from the rating loader -> exit 1, not None.

        A ValueError is exactly what load_training_split() raises for an
        empty training directory. It must not silently become
        "rating unavailable" and must not escape main() unhandled.
        """
        df = _t6_make_small_df()
        orchestrator_called = {"called": False}

        def fake_from_processed_cache(cache_path=None):
            return df

        def fake_load_training_split(dataset_dir):
            raise ValueError(
                "No .txt training reviews found in: X/train/pos"
            )

        def fake_run_eda_analysis(df_arg, **kwargs):
            orchestrator_called["called"] = True
            return _make_orchestrator_result(tmp_path)

        monkeypatch.setattr("scripts.run_eda.from_processed_cache", fake_from_processed_cache)
        monkeypatch.setattr("scripts.run_eda.load_training_split", fake_load_training_split)
        monkeypatch.setattr("scripts.run_eda.calculate_sha256",
                            lambda filepath, chunk_size=65536: "hash" * 8)
        monkeypatch.setattr("scripts.run_eda.run_eda_analysis", fake_run_eda_analysis)

        exit_code = main([])
        assert exit_code != 0
        assert not orchestrator_called["called"]
        assert "rating metadata" in capsys.readouterr().err

    def test_rating_loader_permission_error_returns_nonzero(self, tmp_path, monkeypatch, capsys):
        """PermissionError from the rating loader -> exit 1 with message."""
        df = _t6_make_small_df()
        orchestrator_called = {"called": False}

        def fake_from_processed_cache(cache_path=None):
            return df

        def fake_load_training_split(dataset_dir):
            raise PermissionError("access denied while reading review file")

        def fake_run_eda_analysis(df_arg, **kwargs):
            orchestrator_called["called"] = True
            return _make_orchestrator_result(tmp_path)

        monkeypatch.setattr("scripts.run_eda.from_processed_cache", fake_from_processed_cache)
        monkeypatch.setattr("scripts.run_eda.load_training_split", fake_load_training_split)
        monkeypatch.setattr("scripts.run_eda.calculate_sha256",
                            lambda filepath, chunk_size=65536: "hash" * 8)
        monkeypatch.setattr("scripts.run_eda.run_eda_analysis", fake_run_eda_analysis)

        exit_code = main([])
        assert exit_code != 0
        assert not orchestrator_called["called"]
        assert "rating metadata" in capsys.readouterr().err

    def test_orchestrator_failure_returns_nonzero(self, tmp_path, monkeypatch):
        """Failure in run_eda_analysis() → non-zero exit."""
        df = _t6_make_small_df()

        def fake_from_processed_cache(cache_path=None):
            return df

        def fake_run_eda_analysis(df_arg, **kwargs):
            raise RuntimeError("orchestrator crashed")

        monkeypatch.setattr("scripts.run_eda.from_processed_cache", fake_from_processed_cache)
        monkeypatch.setattr("scripts.run_eda.calculate_sha256",
                            lambda filepath, chunk_size=65536: "hash" * 8)
        monkeypatch.setattr("scripts.run_eda.run_eda_analysis", fake_run_eda_analysis)
        monkeypatch.setattr("scripts.run_eda.load_rating_metadata", lambda: None)
        monkeypatch.setattr("scripts.run_eda.FIGURES_DIR", tmp_path / "figures")
        monkeypatch.setattr("scripts.run_eda.DEFAULT_REPORT_PATH",
                            tmp_path / "reports" / "eda_findings.md")
        monkeypatch.setattr("scripts.run_eda.DEFAULT_SUMMARY_PATH",
                            tmp_path / "reports" / "eda_summary.json")

        exit_code = main([])
        assert exit_code != 0

    def test_invalid_arguments(self):
        """Invalid arguments → argparse exits non-zero."""
        parser = build_parser()
        with pytest.raises(SystemExit) as excinfo:
            parser.parse_args(["--nonexistent-flag"])
        assert excinfo.value.code != 0


# ---------------------------------------------------------------------
# F. Rating handling
# ---------------------------------------------------------------------


class TestRatingHandling:
    """Tests for rating metadata handling (requirement F)."""

    def test_rating_metadata_available(self, tmp_path, monkeypatch):
        """Rating metadata available → passed to orchestrator."""
        df = _t6_make_small_df()
        rating_df = _t6_make_rating_df()

        def fake_from_processed_cache(cache_path=None):
            return df

        def fake_load_training_split(dataset_dir):
            return rating_df

        captured = {}

        def fake_run_eda_analysis(df_arg, *, figures_dir, report_path=None,
                                  summary_path=None, rating_df=None,
                                  cache_sha256=None):
            captured["rating_df"] = rating_df
            return _make_orchestrator_result(tmp_path)

        monkeypatch.setattr("scripts.run_eda.from_processed_cache", fake_from_processed_cache)
        monkeypatch.setattr("scripts.run_eda.load_training_split", fake_load_training_split)
        monkeypatch.setattr("scripts.run_eda.calculate_sha256",
                            lambda filepath, chunk_size=65536: "hash" * 8)
        monkeypatch.setattr("scripts.run_eda.run_eda_analysis", fake_run_eda_analysis)
        monkeypatch.setattr("scripts.run_eda.FIGURES_DIR", tmp_path / "figures")
        monkeypatch.setattr("scripts.run_eda.DEFAULT_REPORT_PATH",
                            tmp_path / "reports" / "eda_findings.md")
        monkeypatch.setattr("scripts.run_eda.DEFAULT_SUMMARY_PATH",
                            tmp_path / "reports" / "eda_summary.json")

        exit_code = main([])
        assert exit_code == 0
        assert captured["rating_df"] is not None
        assert "rating" in captured["rating_df"].columns

    def test_rating_unavailable_while_cache_available(self, tmp_path, monkeypatch):
        """Rating unavailable while cache available → rating_df=None."""
        df = _t6_make_small_df()

        def fake_from_processed_cache(cache_path=None):
            return df

        def fake_load_training_split(dataset_dir):
            raise FileNotFoundError("raw data not found")

        captured = {}

        def fake_run_eda_analysis(df_arg, *, figures_dir, report_path=None,
                                  summary_path=None, rating_df=None,
                                  cache_sha256=None):
            captured["rating_df"] = rating_df
            return _make_orchestrator_result(tmp_path)

        monkeypatch.setattr("scripts.run_eda.from_processed_cache", fake_from_processed_cache)
        monkeypatch.setattr("scripts.run_eda.load_training_split", fake_load_training_split)
        monkeypatch.setattr("scripts.run_eda.calculate_sha256",
                            lambda filepath, chunk_size=65536: "hash" * 8)
        monkeypatch.setattr("scripts.run_eda.run_eda_analysis", fake_run_eda_analysis)
        monkeypatch.setattr("scripts.run_eda.FIGURES_DIR", tmp_path / "figures")
        monkeypatch.setattr("scripts.run_eda.DEFAULT_REPORT_PATH",
                            tmp_path / "reports" / "eda_findings.md")
        monkeypatch.setattr("scripts.run_eda.DEFAULT_SUMMARY_PATH",
                            tmp_path / "reports" / "eda_summary.json")

        exit_code = main([])
        assert exit_code == 0
        assert captured["rating_df"] is None

    def test_no_fake_rating_data_or_fig_11(self, tmp_path, monkeypatch):
        """No fake rating data or fig_11 is generated when rating unavailable."""
        df = _t6_make_small_df()

        def fake_from_processed_cache(cache_path=None):
            return df

        def fake_load_training_split(dataset_dir):
            raise FileNotFoundError("raw data not found")

        captured = {}

        def fake_run_eda_analysis(df_arg, *, figures_dir, report_path=None,
                                  summary_path=None, rating_df=None,
                                  cache_sha256=None):
            captured["rating_df"] = rating_df
            result = _make_orchestrator_result(tmp_path)
            result["summary"]["rating"] = {
                "available": False,
                "status": "not_supplied",
                "distribution": None,
            }
            return result

        monkeypatch.setattr("scripts.run_eda.from_processed_cache", fake_from_processed_cache)
        monkeypatch.setattr("scripts.run_eda.load_training_split", fake_load_training_split)
        monkeypatch.setattr("scripts.run_eda.calculate_sha256",
                            lambda filepath, chunk_size=65536: "hash" * 8)
        monkeypatch.setattr("scripts.run_eda.run_eda_analysis", fake_run_eda_analysis)
        monkeypatch.setattr("scripts.run_eda.FIGURES_DIR", tmp_path / "figures")
        monkeypatch.setattr("scripts.run_eda.DEFAULT_REPORT_PATH",
                            tmp_path / "reports" / "eda_findings.md")
        monkeypatch.setattr("scripts.run_eda.DEFAULT_SUMMARY_PATH",
                            tmp_path / "reports" / "eda_summary.json")

        exit_code = main([])
        assert exit_code == 0
        assert captured["rating_df"] is None

    def test_rating_never_loaded_from_test_split(self, tmp_path, monkeypatch):
        """Rating metadata is never loaded from any test split."""
        df = _t6_make_small_df()
        rating_df = _make_rating_df()

        def fake_from_processed_cache(cache_path=None):
            return df

        load_calls = {"args": []}

        def fake_load_training_split(dataset_dir):
            load_calls["args"].append(str(dataset_dir))
            return rating_df

        monkeypatch.setattr("scripts.run_eda.from_processed_cache", fake_from_processed_cache)
        monkeypatch.setattr("scripts.run_eda.load_training_split", fake_load_training_split)
        monkeypatch.setattr("scripts.run_eda.calculate_sha256",
                            lambda filepath, chunk_size=65536: "hash" * 8)
        monkeypatch.setattr("scripts.run_eda.run_eda_analysis",
                            lambda df_arg, **kwargs: _make_orchestrator_result(tmp_path))
        monkeypatch.setattr("scripts.run_eda.FIGURES_DIR", tmp_path / "figures")
        monkeypatch.setattr("scripts.run_eda.DEFAULT_REPORT_PATH",
                            tmp_path / "reports" / "eda_findings.md")
        monkeypatch.setattr("scripts.run_eda.DEFAULT_SUMMARY_PATH",
                            tmp_path / "reports" / "eda_summary.json")

        exit_code = main([])
        assert exit_code == 0
        assert load_calls["args"] == [str(DATASET_DIR)]


# ---------------------------------------------------------------------
# G. Output summary
# ---------------------------------------------------------------------


class TestOutputSummary:
    """Tests for the console summary (requirement G)."""

    def test_summary_displays_actual_values(self, tmp_path, monkeypatch, capsys):
        """Console summary displays actual values from the orchestrator result."""
        df = _t6_make_small_df()
        result = _make_orchestrator_result(tmp_path)

        def fake_from_processed_cache(cache_path=None):
            return df

        monkeypatch.setattr("scripts.run_eda.from_processed_cache", fake_from_processed_cache)
        monkeypatch.setattr("scripts.run_eda.calculate_sha256",
                            lambda filepath, chunk_size=65536: "a1b2c3d4" * 8)
        monkeypatch.setattr("scripts.run_eda.run_eda_analysis",
                            lambda df_arg, **kwargs: result)
        monkeypatch.setattr("scripts.run_eda.load_rating_metadata", lambda: None)
        monkeypatch.setattr("scripts.run_eda.FIGURES_DIR", tmp_path / "figures")
        monkeypatch.setattr("scripts.run_eda.DEFAULT_REPORT_PATH",
                            tmp_path / "reports" / "eda_findings.md")
        monkeypatch.setattr("scripts.run_eda.DEFAULT_SUMMARY_PATH",
                            tmp_path / "reports" / "eda_summary.json")

        exit_code = main([])
        assert exit_code == 0
        captured = capsys.readouterr()
        output = captured.out

        # Check key values appear in output
        assert "4" in output  # total reviews
        assert "2" in output  # positive/negative counts
        assert "a1b2c3d4" in output  # cache SHA-256
        assert "EDA complete." in output
        assert "fig_01_class_balance" in output or "figures" in output.lower()

    def test_summary_displays_duplicate_and_timing_values(self, tmp_path, monkeypatch, capsys):
        """Duplicate and timing summaries appear in console output."""
        df = _t6_make_small_df()
        result = _make_orchestrator_result(tmp_path)

        def fake_from_processed_cache(cache_path=None):
            return df

        monkeypatch.setattr("scripts.run_eda.from_processed_cache", fake_from_processed_cache)
        monkeypatch.setattr("scripts.run_eda.calculate_sha256",
                            lambda filepath, chunk_size=65536: "hash" * 8)
        monkeypatch.setattr("scripts.run_eda.run_eda_analysis",
                            lambda df_arg, **kwargs: result)
        monkeypatch.setattr("scripts.run_eda.load_rating_metadata", lambda: None)
        monkeypatch.setattr("scripts.run_eda.FIGURES_DIR", tmp_path / "figures")
        monkeypatch.setattr("scripts.run_eda.DEFAULT_REPORT_PATH",
                            tmp_path / "reports" / "eda_findings.md")
        monkeypatch.setattr("scripts.run_eda.DEFAULT_SUMMARY_PATH",
                            tmp_path / "reports" / "eda_summary.json")

        exit_code = main([])
        assert exit_code == 0
        captured = capsys.readouterr()
        output = captured.out

        assert "Duplicate Audit" in output
        assert "Performance" in output
        assert "0.050" in output  # duplicate-audit runtime
        assert "0.167" in output  # overall EDA time

    def test_summary_displays_output_paths(self, tmp_path, monkeypatch, capsys):
        """All documented output paths appear in console output."""
        df = _t6_make_small_df()
        result = _make_orchestrator_result(tmp_path)

        def fake_from_processed_cache(cache_path=None):
            return df

        monkeypatch.setattr("scripts.run_eda.from_processed_cache", fake_from_processed_cache)
        monkeypatch.setattr("scripts.run_eda.calculate_sha256",
                            lambda filepath, chunk_size=65536: "hash" * 8)
        monkeypatch.setattr("scripts.run_eda.run_eda_analysis",
                            lambda df_arg, **kwargs: result)
        monkeypatch.setattr("scripts.run_eda.load_rating_metadata", lambda: None)
        monkeypatch.setattr("scripts.run_eda.FIGURES_DIR", tmp_path / "figures")
        monkeypatch.setattr("scripts.run_eda.DEFAULT_REPORT_PATH",
                            tmp_path / "reports" / "eda_findings.md")
        monkeypatch.setattr("scripts.run_eda.DEFAULT_SUMMARY_PATH",
                            tmp_path / "reports" / "eda_summary.json")

        exit_code = main([])
        assert exit_code == 0
        captured = capsys.readouterr()
        output = captured.out

        assert "Generated Outputs" in output
        assert "figures" in output.lower()
        assert "findings" in output.lower() or "report" in output.lower()
        assert "summary" in output.lower() or "json" in output.lower()

    def test_summary_reports_requested_figures_dir(self, tmp_path, monkeypatch, capsys):
        """The summary reports the --figures-dir actually used, not the config default."""
        df = _t6_make_small_df()
        result = _make_orchestrator_result(tmp_path)

        def fake_from_processed_cache(cache_path=None):
            return df

        custom_dir = tmp_path / "custom_figure_output"
        monkeypatch.setattr("scripts.run_eda.from_processed_cache", fake_from_processed_cache)
        monkeypatch.setattr("scripts.run_eda.calculate_sha256",
                            lambda filepath, chunk_size=65536: "hash" * 8)
        monkeypatch.setattr("scripts.run_eda.run_eda_analysis",
                            lambda df_arg, **kwargs: result)
        monkeypatch.setattr("scripts.run_eda.load_rating_metadata", lambda: None)
        # The config default points somewhere DIFFERENT from the override.
        monkeypatch.setattr("scripts.run_eda.FIGURES_DIR", tmp_path / "default_figures")
        monkeypatch.setattr("scripts.run_eda.DEFAULT_REPORT_PATH",
                            tmp_path / "reports" / "eda_findings.md")
        monkeypatch.setattr("scripts.run_eda.DEFAULT_SUMMARY_PATH",
                            tmp_path / "reports" / "eda_summary.json")

        exit_code = main(["--figures-dir", str(custom_dir)])
        assert exit_code == 0
        output = capsys.readouterr().out
        assert str(custom_dir) in output
        assert str(tmp_path / "default_figures") not in output

    def test_summary_reports_expected_count_validation(self, tmp_path, monkeypatch, capsys):
        """The dataset section reports the expected-count validation status."""
        df = _t6_make_small_df()
        result = _make_orchestrator_result(tmp_path)

        def fake_from_processed_cache(cache_path=None):
            return df

        monkeypatch.setattr("scripts.run_eda.from_processed_cache", fake_from_processed_cache)
        monkeypatch.setattr("scripts.run_eda.calculate_sha256",
                            lambda filepath, chunk_size=65536: "hash" * 8)
        monkeypatch.setattr("scripts.run_eda.run_eda_analysis",
                            lambda df_arg, **kwargs: result)
        monkeypatch.setattr("scripts.run_eda.load_rating_metadata", lambda: None)
        monkeypatch.setattr("scripts.run_eda.FIGURES_DIR", tmp_path / "figures")
        monkeypatch.setattr("scripts.run_eda.DEFAULT_REPORT_PATH",
                            tmp_path / "reports" / "eda_findings.md")
        monkeypatch.setattr("scripts.run_eda.DEFAULT_SUMMARY_PATH",
                            tmp_path / "reports" / "eda_summary.json")

        exit_code = main([])
        assert exit_code == 0
        output = capsys.readouterr().out
        # The mock result has matches_expected_counts=False with the
        # project's expected counts — the summary must surface both.
        assert "Expected-count validation: FAILED" in output
        assert "12,500" in output

        # A matching result must be reported as PASSED.
        matching = _make_orchestrator_result(tmp_path)
        matching["summary"]["class_balance_check"] = {
            "positive_count": 12500,
            "negative_count": 12500,
            "expected_positive_count": 12500,
            "expected_negative_count": 12500,
            "positive_matches_expected": True,
            "negative_matches_expected": True,
            "matches_expected_counts": True,
            "pairwise_balanced": True,
        }
        monkeypatch.setattr("scripts.run_eda.run_eda_analysis",
                            lambda df_arg, **kwargs: matching)
        exit_code = main([])
        assert exit_code == 0
        output = capsys.readouterr().out
        assert "Expected-count validation: PASSED" in output

    def test_summary_reports_stage_timings(self, tmp_path, monkeypatch, capsys):
        """Stage timings beyond the duplicate audit appear in the summary."""
        df = _t6_make_small_df()
        result = _make_orchestrator_result(tmp_path)

        def fake_from_processed_cache(cache_path=None):
            return df

        monkeypatch.setattr("scripts.run_eda.from_processed_cache", fake_from_processed_cache)
        monkeypatch.setattr("scripts.run_eda.calculate_sha256",
                            lambda filepath, chunk_size=65536: "hash" * 8)
        monkeypatch.setattr("scripts.run_eda.run_eda_analysis",
                            lambda df_arg, **kwargs: result)
        monkeypatch.setattr("scripts.run_eda.load_rating_metadata", lambda: None)
        monkeypatch.setattr("scripts.run_eda.FIGURES_DIR", tmp_path / "figures")
        monkeypatch.setattr("scripts.run_eda.DEFAULT_REPORT_PATH",
                            tmp_path / "reports" / "eda_findings.md")
        monkeypatch.setattr("scripts.run_eda.DEFAULT_SUMMARY_PATH",
                            tmp_path / "reports" / "eda_summary.json")

        exit_code = main([])
        assert exit_code == 0
        output = capsys.readouterr().out
        assert "Duplicate-audit runtime:" in output
        # Additional stage timings from the returned summary dict.
        assert "class_balance:" in output
        assert "ngrams:" in output
        assert "plot_generation:" in output
        assert "report_writing:" in output
        assert "Overall EDA time:" in output


# ---------------------------------------------------------------------
# H. Leakage protection
# ---------------------------------------------------------------------


class TestLeakageProtection:
    """Tests for official test-split leakage protection (requirement H)."""

    def test_run_eda_py_has_no_test_split_references(self):
        """Source scan: scripts/run_eda.py must not reference test split paths."""
        run_eda_path = Path(__file__).resolve().parents[1] / "scripts" / "run_eda.py"
        source = run_eda_path.read_text(encoding="utf-8")
        # Check specifically for test-split patterns (not from_processed_cache)
        test_patterns = [
            "TEST_POS_DIR",
            "TEST_NEG_DIR",
            "TEST_DIR",
            "test/pos",
            "test/neg",
            "test\\pos",
            "test\\neg",
            "inspect_test_split_structure",
        ]
        for pattern in test_patterns:
            assert pattern not in source, (
                f"scripts/run_eda.py must not reference test split; "
                f"found forbidden pattern: {pattern!r}"
            )

    def test_no_test_split_loading_code(self):
        """The CLI must not invoke test-split loading code."""
        import scripts.run_eda as run_eda_module
        source = inspect.getsource(run_eda_module)
        forbidden = [
            "inspect_test_split_structure",
            "TEST_POS_DIR",
            "TEST_NEG_DIR",
            "TEST_DIR",
        ]
        for pattern in forbidden:
            assert pattern not in source, (
                f"scripts/run_eda.py must not invoke test-split loading; "
                f"found: {pattern!r}"
            )

    def test_cli_uses_only_training_data_functions(self):
        """The CLI uses only approved training data functions."""
        import scripts.run_eda as run_eda_module
        source = inspect.getsource(run_eda_module)
        # Must reference from_processed_cache (training cache)
        assert "from_processed_cache" in source
        # Must reference load_training_split (training only)
        assert "load_training_split" in source
        # Must NOT reference test split functions
        assert "inspect_test_split_structure" not in source
