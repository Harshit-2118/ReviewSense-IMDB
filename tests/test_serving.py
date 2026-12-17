import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import pytest
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from streamlit.testing.v1 import AppTest
from src import config
from src.serve import load_verified_model, predict_review, MAX_INPUT_CHARS
from src.explain import lime_explain


@pytest.fixture
def artifact(tmp_path):
    model = Pipeline([("tfidf", TfidfVectorizer()), ("classifier", MultinomialNB())])
    model.fit(["wonderful excellent movie", "awful boring movie"] * 4, ["positive", "negative"] * 4)
    path = tmp_path / "best_pipeline.joblib"
    joblib.dump(model, path)
    metadata = {
        "model_name": "MultinomialNB", "champion": {"family": "MultinomialNB"},
        "artifact_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "frozen": False,
    }
    (tmp_path / "model_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return tmp_path


def test_integrity_and_raw_prediction(artifact):
    model, metadata, digest = load_verified_model(artifact)
    assert digest == metadata["artifact_sha256"]
    result = predict_review(model, "wonderful excellent movie")
    assert result["label"] == model.predict(["wonderful excellent movie"])[0]
    assert result["model_probability"] > .5
    (artifact / "best_pipeline.joblib").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="integrity"):
        load_verified_model(artifact)


def test_canonical_requires_freeze(artifact, monkeypatch):
    monkeypatch.setattr(config, "MODELS_DIR", artifact)
    with pytest.raises(ValueError, match="frozen"):
        load_verified_model(artifact)


@pytest.mark.parametrize("text", ["", "   ", "<br />", "!!!🎬"])
def test_invalid_input(artifact, text):
    model, _, _ = load_verified_model(artifact)
    with pytest.raises(ValueError):
        predict_review(model, text)


def test_short_and_long_input(artifact):
    model, _, _ = load_verified_model(artifact)
    assert predict_review(model, "wonderful")["short"]
    result = predict_review(model, "wonderful " * 2000)
    assert result["truncated"] and len(result["text"]) == MAX_INPUT_CHARS


def test_lime_escapes_review_html(artifact):
    model, _, _ = load_verified_model(artifact)
    result = lime_explain("<script>alert(1)</script> wonderful movie", model, num_samples=60)
    assert "<script>" not in result["html"]
    assert "&lt;" in result["html"]
    assert result["terms"] and np.isfinite(result["local_fit"])


def test_app_entry_point_and_stale_result(artifact, monkeypatch):
    monkeypatch.setenv("REVIEWSENSE_MODEL_DIR", str(artifact))
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "src/app.py"))
    app.run(timeout=30)
    assert not app.exception
    assert app.warning
    assert any("REVIEW SENSE / REHEARSAL MODEL / LOCAL INFERENCE" in m.value for m in app.markdown)
    assert not any("REVIEW SENSE / FROZEN MODEL / LOCAL INFERENCE" in m.value for m in app.markdown)
    app.text_area[0].set_value("wonderful excellent movie")
    next(button for button in app.button if "READ THE SENTIMENT" in button.label).click().run()
    assert not app.exception
    assert any("POSITIVE" in item.value for item in app.markdown)
    assert any('rs-atmosphere rs-positive' in item.value for item in app.markdown)
    app.checkbox[0].check().run()
    assert any('rs-positive rs-paused' in item.value for item in app.markdown)
    next(button for button in app.button if "EXPLAIN THIS REVIEW" in button.label).click().run()
    assert not app.exception
    assert any("Positive contribution</th>" in item.value for item in app.markdown)
    app.text_area[0].set_value("awful boring movie").run()
    assert any("Review edited" in item.value for item in app.caption)
    assert not any("rs-verdict" in item.value and "[+]" in item.value for item in app.markdown)
    assert not any('class="rs-atmosphere' in item.value for item in app.markdown)
    next(button for button in app.button if "READ THE SENTIMENT" in button.label).click().run()
    assert not app.exception
    assert any('rs-atmosphere rs-negative' in item.value for item in app.markdown)


def test_app_integrity_failure(artifact, monkeypatch):
    monkeypatch.setenv("REVIEWSENSE_MODEL_DIR", str(artifact))
    (artifact / "best_pipeline.joblib").write_bytes(b"corrupted")
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "src/app.py"))
    app.run(timeout=30)
    assert not app.exception
    assert any("integrity" in item.value for item in app.error)


def test_lime_preserves_case_specific_contributions(artifact, monkeypatch):
    from types import SimpleNamespace
    import lime.lime_text

    explanation = SimpleNamespace(
        as_list=lambda label: [("Good", 0.4), ("good", -0.3)], score=0.9,
    )
    monkeypatch.setattr(lime.lime_text.LimeTextExplainer, "explain_instance", lambda *args, **kwargs: explanation)
    model, _, _ = load_verified_model(artifact)
    result = lime_explain("Good good", model)
    assert '<span class="rs-positive-word">Good</span>' in result["html"]
    assert '<span class="rs-negative-word">good</span>' in result["html"]


def test_rejects_uncalibrated_margin_as_probability(artifact):
    from sklearn.svm import LinearSVC

    model = Pipeline([("tfidf", TfidfVectorizer()), ("classifier", LinearSVC(dual=False))])
    model.fit(["wonderful movie", "awful movie"], ["positive", "negative"])
    with pytest.raises(ValueError, match="cannot provide probabilities"):
        predict_review(model, "wonderful movie")


@pytest.mark.parametrize("text,expect_error", [
    ("", True), ("   ", True), ("!!! 🎬 😞", True),
    ("wonderful", False), ("Wonderful!!! 🎬 Great movie???", False),
    ("यह फिल्म बहुत अच्छी है", False),
    ("<p>NOT bad &amp; surprisingly good!</p>", False),
    ("wonderful movie " * 1000, False),
])
def test_app_input_acceptance_matrix(artifact, monkeypatch, text, expect_error):
    monkeypatch.setenv("REVIEWSENSE_MODEL_DIR", str(artifact))
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "src/app.py")).run(timeout=30)
    app.text_area[0].set_value(text)
    next(b for b in app.button if "READ THE SENTIMENT" in b.label).click().run()
    assert not app.exception
    assert bool(app.error) == expect_error
    if expect_error:
        assert not any('class="rs-atmosphere' in m.value for m in app.markdown)
    else:
        assert any("English movie reviews" in c.value for c in app.caption)
        if len(text) > MAX_INPUT_CHARS:
            assert any("first 10,000" in m.value for m in app.info)
            assert not any("EXPLAIN THIS REVIEW" in b.label for b in app.button)
        elif len(text.split()) < 5:
            assert any("fewer than five" in m.value for m in app.info)


@pytest.mark.parametrize("failure", [ImportError("LIME unavailable"), RuntimeError("LIME failed")])
def test_explanation_failure_keeps_prediction_and_clears_old_explanation(artifact, monkeypatch, failure):
    import src.explain
    monkeypatch.setenv("REVIEWSENSE_MODEL_DIR", str(artifact))
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "src/app.py")).run(timeout=30)
    app.text_area[0].set_value("wonderful excellent movie")
    next(b for b in app.button if "READ THE SENTIMENT" in b.label).click().run()
    next(b for b in app.button if "EXPLAIN THIS REVIEW" in b.label).click().run()
    assert any('class="rs-explanation"' in m.value for m in app.markdown)
    def fail(*args, **kwargs):
        raise failure
    monkeypatch.setattr(src.explain, "lime_explain", fail)
    next(b for b in app.button if "EXPLAIN THIS REVIEW" in b.label).click().run()
    assert not app.exception
    assert any("explanation is unavailable" in w.value for w in app.warning)
    assert any("rs-verdict" in m.value and "POSITIVE" in m.value for m in app.markdown)
    assert not any('class="rs-explanation"' in m.value for m in app.markdown)


@pytest.mark.parametrize("metadata", [None, []])
def test_app_missing_artifact_or_invalid_metadata(artifact, monkeypatch, metadata):
    monkeypatch.setenv("REVIEWSENSE_MODEL_DIR", str(artifact))
    if metadata is None:
        (artifact / "best_pipeline.joblib").unlink()
    else:
        (artifact / "model_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "src/app.py")).run(timeout=30)
    assert not app.exception
    assert app.error and any("README" in item.value for item in app.info)
