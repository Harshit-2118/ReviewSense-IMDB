"""
Stage 2 tests — stateless text preprocessing.

Covers clean_text() rules (HTML entity decoding, HTML tag removal incl.
<br />, encoded <br />, operation order, lowercasing, whitespace
normalisation, negation-word preservation, empty input, Unicode) and
TextCleaner transformer behaviour (fit/transform, repeatability,
statelessness across batches, scikit-learn Pipeline compatibility,
synthetic pipeline integration).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

from src.preprocess import clean_text, TextCleaner


# ----------------------------------------------------------------------
# clean_text unit tests
# ----------------------------------------------------------------------


class TestCleanTextHtmlEntityDecoding:
    def test_html_entity_decoding(self):
        assert clean_text("&amp;") == "&"
        assert clean_text("&lt;") == "<"
        assert clean_text("&gt;") == ">"
        assert clean_text("&quot;") == '"'
        assert clean_text("&#39;") == "'"

    def test_html_tag_removal(self):
        assert clean_text("<b>bold</b>") == "bold"
        assert clean_text("<i>italic</i>") == "italic"
        assert clean_text("<div class='x'>content</div>") == "content"

    def test_br_tag_removal(self):
        assert clean_text("Hello <br /> World") == "hello world"
        assert clean_text("line1<br/>line2") == "line1line2"

    def test_encoded_br_tag_removal(self):
        # &lt;br /&gt; must vanish entirely: entity decode first, then
        # tag stripping removes the resulting <br />.
        assert clean_text("&lt;br /&gt;") == ""
        assert clean_text("a &lt;br /&gt; b") == "a b"

    def test_operation_order(self):
        # Entity decoding before tag stripping: &lt;b&gt; becomes <b>,
        # then <b> is stripped. If tag stripping ran first, the literal
        # text "&lt;b&gt;" would remain.
        assert clean_text("&lt;b&gt;bold&lt;/b&gt;") == "bold"


class TestCleanTextCaseAndWhitespace:
    def test_lowercasing(self):
        assert clean_text("HELLO World") == "hello world"
        assert clean_text("MIXED case") == "mixed case"

    def test_multiple_spaces(self):
        assert clean_text("a   b    c") == "a b c"

    def test_newlines(self):
        assert clean_text("a\nb\r\nc") == "a b c"

    def test_leading_trailing_whitespace(self):
        assert clean_text("  hello world  ") == "hello world"
        assert clean_text("\t\thello\n") == "hello"


class TestCleanTextNegationPreservation:
    def test_preserves_not(self):
        assert "not" in clean_text("This is not good")

    def test_preserves_no(self):
        assert "no" in clean_text("no way")

    def test_preserves_never(self):
        assert "never" in clean_text("never again")

    def test_no_stopword_removal(self):
        # Negation words survive cleaning; other common words are also
        # preserved (no stopword list is applied).
        out = clean_text("The not no never of and is")
        for w in ("not", "no", "never"):
            assert w in out


class TestCleanTextEdgeCases:
    def test_empty_input(self):
        assert clean_text("") == ""

    def test_unicode_text(self):
        assert clean_text("café résumé naïve") == "café résumé naïve"

    def test_only_tags(self):
        assert clean_text("<br /><p>x</p>") == "x"

    def test_non_string_input_coerced(self):
        assert clean_text(123) == "123"


# ----------------------------------------------------------------------
# TextCleaner unit tests
# ----------------------------------------------------------------------


class TestTextCleanerFitTransform:
    def test_fit_and_transform(self):
        cleaner = TextCleaner()
        cleaner.fit(["doc one", "doc two"])
        result = cleaner.transform(["Hello <br /> World"])
        assert result == ["hello world"]

    def test_fit_returns_self(self):
        cleaner = TextCleaner()
        assert cleaner.fit(["a", "b"]) is cleaner

    def test_transform_empty(self):
        cleaner = TextCleaner()
        cleaner.fit(["x"])
        assert cleaner.transform([]) == []


class TestTextCleanerRepeatability:
    def test_repeated_transform_identical(self):
        cleaner = TextCleaner()
        cleaner.fit(["x"])
        docs = ["Hello <br /> World", "Foo <i>Bar</i>"]
        assert cleaner.transform(docs) == cleaner.transform(docs)

    def test_stateless_across_batches(self):
        cleaner = TextCleaner()
        cleaner.fit(["batch one"])
        first = cleaner.transform(["Hello"])
        second = cleaner.transform(["World"])
        assert first == ["hello"]
        assert second == ["world"]
        # Transforming again still yields the same result for the same input.
        assert cleaner.transform(["Hello"]) == ["hello"]


class TestTextCleanerPipelineCompatibility:
    def test_sklearn_pipeline_compatibility(self):
        pipeline = Pipeline(
            [
                ("clean", TextCleaner()),
                ("tfidf", TfidfVectorizer(lowercase=False)),
            ]
        )
        docs = ["Hello <br /> World", "Goodbye <i>cruel</i> world"]
        X = pipeline.fit_transform(docs)
        assert X.shape[0] == 2
        assert X.shape[1] > 0

    def test_synthetic_pipeline_integration(self):
        """TextCleaner is the first operation in a small synthetic pipeline."""
        pipeline = Pipeline(
            [
                ("clean", TextCleaner()),
                ("tfidf", TfidfVectorizer(lowercase=False, max_features=10)),
            ]
        )
        corpus = [
            "This <br /> is NOT good.",
            "no way, this is <i>great</i>!",
            "never seen <b>such</b> a thing.",
        ]
        X = pipeline.fit_transform(corpus)
        # Verify the cleaner actually ran: negation words are present in
        # the cleaned text feeding the vectorizer.
        cleaned = pipeline.named_steps["clean"].transform(corpus)
        joined = " ".join(cleaned)
        for neg in ("not", "no", "never"):
            assert neg in joined, f"negation word '{neg}' missing from cleaned corpus"
        assert X.shape[0] == 3
