"""Phase 5 rehearsals use fabricated text and isolated files."""
import hashlib
import json
import os
import socket
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

from scripts import run_evaluation as runner
from src.evaluate import evaluate_reviews
REAL_VERIFIER = runner.verified_model


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "PRIMARY_EVALUATION_APPROVED", False)
    for name, relative in {
        "REPORTS": "reports", "HISTORY": "reports/history.jsonl",
        "LOCK": "reports/lock", "RECOVERY_LOCK": "reports/recovery",
        "EXPORTS": "exports", "REHEARSALS": "rehearsals",
    }.items():
        monkeypatch.setattr(runner, name, tmp_path / relative)
    root = runner.config.TEST_DIR.resolve()
    original = Path.open

    def guard(path, *args, **kwargs):
        if Path(path).resolve().is_relative_to(root):
            pytest.fail("Official test-set access during isolated rehearsal.")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guard)
    frame = pd.DataFrame({
        "review": ["excellent wonderful film", "awful boring film",
                   "great acting wonderful", "terrible acting awful"] * 3,
        "label": ["positive", "negative", "positive", "negative"] * 3,
        "rating": [9, 2, 8, 1] * 3,
    })
    model = Pipeline([("tfidf", TfidfVectorizer()), ("classifier", MultinomialNB())]).fit(frame.review, frame.label)
    monkeypatch.setattr(runner, "verified_model", lambda: (model, "a" * 64))
    return frame, model


def test_metric_direction_and_exports(isolated, tmp_path):
    frame, model = isolated
    result = evaluate_reviews(model, frame, frame.review)
    assert result["metrics"]["accuracy"] == 1
    assert result["metrics"]["f1_positive"] == 1
    assert result["metrics"]["roc_auc"] == 1
    assert result["exact_overlap_rows"] == len(frame)
    report = runner.evaluate_once(lambda: frame, lambda: frame)
    assert report.is_file()
    exported = pd.read_csv(runner.EXPORTS / "evaluation_outputs.csv.gz")
    assert len(exported) == len(frame)
    assert {"prediction", "positive_score", "rating", "word_count", "length_bucket"}.issubset(exported.columns)
    assert [r["status"] for r in runner.read_history()] == ["started", "completed"]
    assert not runner.LOCK.exists()
    assert len(list((runner.REPORTS / "figures").rglob("*.png"))) == 2
    before = report.read_bytes()
    with pytest.raises(PermissionError, match="prior evaluation"):
        runner.evaluate_once(lambda: pytest.fail("Unexpected read"), lambda: frame)
    assert report.read_bytes() == before


def test_started_record_is_durable_before_loader(isolated, monkeypatch):
    frame, _ = isolated
    flushed = []
    original = os.fsync

    def sync(descriptor):
        flushed.append(descriptor)
        original(descriptor)

    monkeypatch.setattr(os, "fsync", sync)

    def loader():
        assert len(flushed) >= 2  # lock payload and started record
        assert runner.read_history()[-1]["status"] == "started"
        return frame

    runner.evaluate_once(loader, lambda: frame)


@pytest.mark.parametrize("status", ["started", "failed", "completed"])
def test_any_prior_attempt_blocks_plain_run(isolated, status):
    frame, _ = isolated
    runner.append_history({"status": status, "run_id": "old"})
    with pytest.raises(PermissionError):
        runner.evaluate_once(lambda: pytest.fail("Data read"), lambda: frame)


def test_failed_attempt_requires_documented_exception(isolated, tmp_path):
    frame, _ = isolated

    def failure():
        raise OSError("fixture load failed")

    with pytest.raises(OSError):
        runner.evaluate_once(failure, lambda: frame)
    assert [r["status"] for r in runner.read_history()] == ["started", "failed"]
    assert not runner.LOCK.exists()
    with pytest.raises(ValueError):
        runner.evaluate_once(lambda: frame, lambda: frame, force=True, reason="retry")
    control = tmp_path / "change_control.txt"
    control.write_text("Authorized fixture retry.", encoding="utf-8")
    primary = runner.evaluate_once(
        lambda: frame, lambda: frame, force=True, reason="fixture retry", change_control=control,
    )
    assert primary.name == "evaluation_report.md"
    before = primary.read_bytes()
    supplement = runner.evaluate_once(
        lambda: frame, lambda: frame, force=True, reason="fixture repeat", change_control=control,
    )
    assert supplement.name == "evaluation_report_run02.md"
    assert primary.read_bytes() == before


@pytest.mark.parametrize("raw", [b"", b"invalid", json.dumps({
    "pid": 99999999, "hostname": "different-host", "run_id": "interrupted",
    "started_at": "2026-12-01",
}).encode()])
def test_explicit_recovery_logs_before_removal(isolated, monkeypatch, raw):
    runner.LOCK.parent.mkdir(parents=True)
    runner.LOCK.write_bytes(raw)
    with pytest.raises(RuntimeError, match="lock is"):
        runner.evaluate_once(lambda: pytest.fail("Data read"), lambda: None)
    original = runner.append_history

    def durable(record):
        assert runner.LOCK.read_bytes() == raw
        original(record)

    monkeypatch.setattr(runner, "append_history", durable)
    runner.recover_lock("fixture recovery")
    assert not runner.LOCK.exists() and not runner.RECOVERY_LOCK.exists()
    assert runner.read_history()[-1]["status"] == "lock_recovered"


def test_active_lock_and_parallel_recovery_are_protected(isolated, monkeypatch):
    runner.LOCK.parent.mkdir(parents=True)
    raw = json.dumps(runner.payload("active")).encode()
    runner.LOCK.write_bytes(raw)
    monkeypatch.setattr(runner, "process_alive", lambda pid, host: True)
    with pytest.raises(RuntimeError, match="Active"):
        runner.recover_lock("fixture")
    assert runner.LOCK.read_bytes() == raw
    owned = runner.acquire(runner.RECOVERY_LOCK, runner.payload("other-recovery"))
    with pytest.raises(RuntimeError, match="Coordination lock"):
        runner.recover_lock("second fixture")
    with pytest.raises(RuntimeError, match="recovery"):
        runner.evaluate_once(lambda: pytest.fail("Data read"), lambda: None)
    runner.release(runner.RECOVERY_LOCK, owned)


def test_changed_lock_is_preserved(isolated, monkeypatch):
    runner.LOCK.parent.mkdir(parents=True)
    runner.LOCK.write_bytes(b"old")
    original = runner.lock_state

    def replace(raw):
        runner.LOCK.write_bytes(b"new")
        return original(raw)

    monkeypatch.setattr(runner, "lock_state", replace)
    with pytest.raises(RuntimeError, match="changed"):
        runner.recover_lock("fixture")
    assert runner.LOCK.read_bytes() == b"new"
    assert not runner.HISTORY.exists()


def test_concurrent_evaluation_cannot_enter_loader_twice(isolated):
    frame, _ = isolated
    entered, finish = Event(), Event()

    def loader():
        entered.set()
        assert finish.wait(15)
        return frame

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(runner.evaluate_once, loader, lambda: frame)
        try:
            assert entered.wait(15)
            with pytest.raises(RuntimeError, match="lock"):
                runner.evaluate_once(lambda: pytest.fail("Concurrent read"), lambda: frame)
        finally:
            finish.set()
        assert first.result().is_file()


def test_model_mismatch_prevents_data_access(isolated, monkeypatch, tmp_path):
    _, model = isolated
    # Restore real verifier without changing the canonical artifact files.
    verifier = REAL_VERIFIER
    artifact = tmp_path / "fixture.joblib"
    joblib.dump(model, artifact)
    metadata = tmp_path / "fixture.json"
    metadata.write_text(json.dumps({
        "frozen": True, "frozen_at": "fixture",
        "scoring_convention": {"verified": True}, "artifact_sha256": "0" * 64,
    }), encoding="utf-8")
    monkeypatch.setattr(runner.config, "CANONICAL_MODEL_ARTIFACT_PATH", artifact)
    monkeypatch.setattr(runner.config, "CANONICAL_MODEL_METADATA_PATH", metadata)
    monkeypatch.setenv("REVIEWSENSE_MODEL_DIR", str(tmp_path / "unrelated"))
    with pytest.raises(ValueError, match="SHA-256"):
        verifier()
    metadata_data = json.loads(metadata.read_text())
    metadata_data["artifact_sha256"] = hashlib.sha256(artifact.read_bytes()).hexdigest()
    metadata.write_text(json.dumps(metadata_data), encoding="utf-8")
    assert verifier()[1] == metadata_data["artifact_sha256"]


def test_primary_gate_and_rehearsal_history_isolation(isolated, monkeypatch):
    frame, _ = isolated
    monkeypatch.setattr(runner, "load_test_reviews", lambda: pytest.fail("Official loader"))
    with pytest.raises(PermissionError, match="approval"):
        runner.main([])
    monkeypatch.setattr(runner.data, "from_processed_cache", lambda: frame)
    directory = runner.rehearse(sample_per_class=2)
    assert (directory / "report.md").is_file()
    assert not runner.HISTORY.exists() and not runner.LOCK.exists()
    assert "held-out test performance" in (directory / "report.md").read_text()


def test_dual_recovery_serializes_history(isolated, monkeypatch):
    runner.LOCK.parent.mkdir(parents=True)
    runner.LOCK.write_bytes(b"malformed fixture")
    entered, finish = Event(), Event()
    original = runner.lock_state

    def pause(raw):
        entered.set()
        assert finish.wait(15)
        return original(raw)

    monkeypatch.setattr(runner, "lock_state", pause)
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(runner.recover_lock, "first fixture recovery")
        try:
            assert entered.wait(15)
            with pytest.raises(RuntimeError, match="Coordination lock"):
                runner.recover_lock("second fixture recovery")
        finally:
            finish.set()
        first.result()
    assert [r["status"] for r in runner.read_history()] == ["lock_recovered"]


def test_terminal_log_failure_keeps_lock(isolated, monkeypatch):
    frame, _ = isolated
    original = runner.append_history

    def fail_terminal(record):
        if record["status"] == "completed":
            raise OSError("fixture history write failure")
        original(record)

    monkeypatch.setattr(runner, "append_history", fail_terminal)
    with pytest.raises(OSError, match="history write failure"):
        runner.evaluate_once(lambda: frame, lambda: frame)
    assert runner.LOCK.exists()
    assert runner.read_history()[-1]["status"] == "started"


def test_recovery_history_failure_preserves_stale_lock(isolated, monkeypatch):
    runner.LOCK.parent.mkdir(parents=True)
    runner.LOCK.write_bytes(b"fixture")

    def fail_history(record):
        raise OSError("fixture durable write failed")

    monkeypatch.setattr(runner, "append_history", fail_history)
    with pytest.raises(OSError):
        runner.recover_lock("fixture")
    assert runner.LOCK.read_bytes() == b"fixture"


def test_publication_failure_rolls_back_output_set(isolated, monkeypatch):
    frame, _ = isolated
    original = os.link

    def fail_export(source, target):
        if str(target).endswith(".csv.gz"):
            raise OSError("fixture export failure")
        return original(source, target)

    monkeypatch.setattr(os, "link", fail_export)
    with pytest.raises(OSError):
        runner.evaluate_once(lambda: frame, lambda: frame)
    assert not (runner.REPORTS / "evaluation_report.md").exists()
    assert runner.read_history()[-1]["status"] == "failed"


def test_invalid_scores_are_rejected(isolated, monkeypatch):
    frame, model = isolated
    monkeypatch.setattr(model, "predict_proba", lambda texts: np.full((len(texts), 2), np.nan))
    with pytest.raises(ValueError, match="finite"):
        evaluate_reviews(model, frame, frame.review)


def test_malformed_history_blocks_data_access(isolated):
    runner.HISTORY.parent.mkdir(parents=True)
    runner.HISTORY.write_text('{"partial":', encoding="utf-8")
    with pytest.raises(ValueError):
        runner.evaluate_once(lambda: pytest.fail("Data read"), lambda: None)
    assert not runner.LOCK.exists()


def test_fixture_review_loader_preserves_labels_and_ratings(isolated, monkeypatch, tmp_path):
    root = tmp_path / "fabricated_reviews"
    for folder, name in (("pos", "1_9.txt"), ("neg", "2_2.txt")):
        (root / folder).mkdir(parents=True)
        (root / folder / name).write_text("fabricated movie review", encoding="utf-8")
    monkeypatch.setattr(runner.config, "TEST_DIR", root)
    counts = dict(runner.config.EXPECTED_FILE_COUNTS)
    counts.update({"test/pos": 1, "test/neg": 1})
    monkeypatch.setattr(runner.config, "EXPECTED_FILE_COUNTS", counts)
    frame = runner.load_test_reviews()
    assert frame.label.tolist() == ["negative", "positive"]
    assert frame.rating.tolist() == [2, 9]


def test_force_cannot_bypass_primary_approval(isolated):
    with pytest.raises(PermissionError, match="approval"):
        runner.main(["--force", "--reason", "fixture", "--change-control", "fixture.txt"])
    assert not runner.HISTORY.exists()


def test_completed_evaluation_requires_new_approval():
    assert runner.PRIMARY_EVALUATION_APPROVED is False


def test_approved_primary_entry_point_uses_fixture_loaders(isolated, monkeypatch):
    frame, _ = isolated
    monkeypatch.setattr(runner, "PRIMARY_EVALUATION_APPROVED", True)
    monkeypatch.setattr(runner, "load_test_reviews", lambda: frame)
    monkeypatch.setattr(runner.data, "from_processed_cache", lambda: frame)
    assert runner.main([]) == 0
    assert [record["status"] for record in runner.read_history()] == ["started", "completed"]
