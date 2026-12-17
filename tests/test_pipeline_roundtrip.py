"""Phase 4 serialization round-trip tests (fresh-process load)."""

import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np

from src import config, train
from src.preprocess import TextCleaner, clean_text


def _training_fixture():
    positive = [
        "excellent wonderful positive story with great acting",
        "brilliant enjoyable positive movie with lovely characters",
        "fantastic film with excellent performances and a happy ending",
    ]
    negative = [
        "awful terrible negative story with bad acting",
        "boring unpleasant negative movie with weak characters",
        "horrible film with terrible performances and a dull ending",
    ]
    X, y = [], []
    for index in range(12):
        X.append(positive[index % len(positive)])
        y.append(config.POSITIVE_LABEL)
    for index in range(12):
        X.append(negative[index % len(negative)])
        y.append(config.NEGATIVE_LABEL)
    return np.asarray(X, dtype=str), np.asarray(y, dtype=str)


def test_text_cleaner_matches_shared_clean_text_function():
    raw = [
        "A <b>Wonderful</b> film<br />with &amp; without markup.",
        "<p>NOT bad</p>\n  at all &quot;really&quot;.",
    ]
    transformed = TextCleaner().transform(raw)
    expected = [clean_text(value) for value in raw]
    assert list(transformed) == expected


def test_pipeline_joblib_roundtrip_in_fresh_python_process(tmp_path):
    X, y = _training_fixture()
    pipeline = train.build_pipeline("MultinomialNB")
    pipeline.set_params(
        **{
            "tfidf__ngram_range": (1, 1),
            "tfidf__min_df": 1,
            "tfidf__sublinear_tf": True,
            "tfidf__max_features": None,
            "classifier__alpha": 0.5,
        }
    )
    pipeline.fit(X, y)

    raw_probe = [
        "<br />excellent &amp; wonderful acting with a positive story",
        "<p>awful terrible acting and a negative story</p>",
    ]
    before = pipeline.predict(raw_probe).tolist()
    artifact_path = tmp_path / "roundtrip_pipeline.joblib"
    joblib.dump(pipeline, artifact_path)

    child_code = "\n".join([
        "import json, sys",
        "import joblib",
        "pipeline = joblib.load(sys.argv[1])",
        "reviews = json.loads(sys.argv[2])",
        "print(json.dumps(pipeline.predict(reviews).tolist()))",
    ])
    project_root = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [sys.executable, "-c", child_code, str(artifact_path), json.dumps(raw_probe)],
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
    )
    after = json.loads(completed.stdout.strip())

    assert after == before
