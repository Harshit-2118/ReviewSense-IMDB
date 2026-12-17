"""Phase 4 runner tests using only temporary files and synthetic fixtures.

The fixture harness tests below are not the canonical R0/R1 execution and
must never be presented as the NFR-01 two-run result.
"""

import builtins
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = PROJECT_ROOT / "scripts" / "run_pipeline.py"
SPEC = importlib.util.spec_from_file_location("reviewsense_phase4_runner_tests", RUNNER_PATH)
runner = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
SPEC.loader.exec_module(runner)


def _install_test_split_open_guard(monkeypatch):
    """Fail if any code attempts to open a path below the official test tree."""
    test_root = runner.config.TEST_DIR.resolve()
    original_path_open = Path.open
    original_builtin_open = builtins.open

    def guarded_path_open(path, *args, **kwargs):
        resolved = Path(path).resolve()
        if resolved == test_root or test_root in resolved.parents:
            raise AssertionError(f"Official test-split path opened: {resolved}")
        return original_path_open(path, *args, **kwargs)

    def guarded_builtin_open(file, *args, **kwargs):
        if isinstance(file, (str, Path)):
            resolved = Path(file).resolve()
            if resolved == test_root or test_root in resolved.parents:
                raise AssertionError(f"Official test-split path opened: {resolved}")
        return original_builtin_open(file, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_path_open)
    monkeypatch.setattr(builtins, "open", guarded_builtin_open)


def test_r0_and_r1_are_enabled():
    assert runner.RUNNER_GATES == {
        "canonical_training": True,
        "reproducibility": True,
        "g1_freeze": True,
    }


def test_freeze_mode_remains_disabled(monkeypatch, tmp_path):
    monkeypatch.setitem(runner.RUNNER_GATES, "g1_freeze", False)
    def forbidden(*args, **kwargs):
        pytest.fail("A disabled mode attempted work.")

    monkeypatch.setattr(runner, "_run_training", forbidden)
    monkeypatch.setattr(runner, "_perform_freeze", forbidden)

    with pytest.raises(PermissionError, match="Stage B freeze requires your explicit G1"):
        runner.main(["--freeze", "--backup-destination", str(tmp_path / "external.joblib")])


def test_approved_freeze_dispatch_uses_explicit_backup(monkeypatch, tmp_path):
    backup = tmp_path / "external.joblib"
    calls = []

    def fake_freeze(destination):
        calls.append(destination)
        return {"external_backup": str(destination)}

    def forbidden(*args, **kwargs):
        pytest.fail("Freeze must not train or load the cache.")

    monkeypatch.setattr(runner, "_perform_freeze", fake_freeze)
    monkeypatch.setattr(runner, "_run_training", forbidden)
    monkeypatch.setattr(runner, "_load_authorized_training_input", forbidden)
    assert runner.main(["--freeze", "--backup-destination", str(backup)]) == 0
    assert calls == [backup]


def test_r1_dispatch_uses_isolated_outputs(monkeypatch, tmp_path):
    digest = "a" * 64
    primary = {"artifact_sha256": digest}
    monkeypatch.setattr(runner, "_assert_repro_prerequisites", lambda: primary)
    monkeypatch.setattr(runner, "_load_primary_run_record", lambda path: primary)
    monkeypatch.setattr(runner.config, "REPRO_MODELS_DIR", tmp_path / "repro")
    calls = []

    def fake_train(**kwargs):
        calls.append(kwargs)
        return {
            "record": {"champion": {"family": "FixtureFamily"}},
            "saved": {
                "artifact_path": kwargs["output_dir"] / "best_pipeline.joblib",
                "artifact_sha256": digest,
            },
            "report_path": kwargs["report_path"],
        }

    monkeypatch.setattr(runner, "_run_training", fake_train)
    assert runner.main(["--repro"]) == 0
    assert len(calls) == 1
    assert calls[0]["mode"] == "repro"
    assert calls[0]["primary_record"] == primary
    assert calls[0]["output_dir"].parent == tmp_path / "repro"
    assert calls[0]["report_path"].parent == calls[0]["output_dir"]
    assert calls[0]["param_grids"] is None


def test_r0_dispatch_uses_canonical_targets(monkeypatch, tmp_path, capsys):
    output = tmp_path / "models"
    artifact = output / "best_pipeline.joblib"
    metadata = output / "model_metadata.json"
    report = tmp_path / "reports" / "model_comparison.md"
    monkeypatch.setattr(runner.config, "MODELS_DIR", output)
    monkeypatch.setattr(runner.config, "CANONICAL_MODEL_ARTIFACT_PATH", artifact)
    monkeypatch.setattr(runner.config, "CANONICAL_MODEL_METADATA_PATH", metadata)
    monkeypatch.setattr(runner, "MODEL_COMPARISON_REPORT", report)
    calls = []

    def fake_train(**kwargs):
        calls.append(kwargs)
        return {
            "record": {"champion": {"family": "FixtureFamily"}},
            "saved": {
                "artifact_path": artifact,
                "metadata_path": metadata,
                "artifact_sha256": "a" * 64,
            },
            "report_path": report,
        }

    monkeypatch.setattr(runner, "_run_training", fake_train)
    assert runner.main([]) == 0
    assert len(calls) == 1
    assert calls[0]["mode"] == "normal"
    assert calls[0]["output_dir"] == output
    assert calls[0]["report_path"] == report
    assert calls[0]["param_grids"] is None
    assert "Canonical R0 training: COMPLETE" in capsys.readouterr().out


@pytest.mark.parametrize("staging_failure", [True, False])
def test_report_failure_leaves_no_model_pair_and_allows_retry(
    monkeypatch, tmp_path, staging_failure
):
    output = tmp_path / "models"
    report = tmp_path / "reports" / "model_comparison.md"
    monkeypatch.setattr(
        runner, "_load_authorized_training_input",
        lambda: (*runner._synthetic_fixture(), "a" * 64),
    )
    original_write = Path.write_text

    def fail_report_write(path, *args, **kwargs):
        if path.name == report.name:
            raise OSError("simulated report write failure")
        return original_write(path, *args, **kwargs)

    def run():
        return runner._run_training(
            "normal", output, report, runner._smoke_param_grids(), "fixture", 0
        )

    if not staging_failure:
        report.parent.mkdir()
        report.write_text("existing report", encoding="utf-8")
    with monkeypatch.context() as patch:
        if staging_failure:
            patch.setattr(Path, "write_text", fail_report_write)
        with pytest.raises(OSError if staging_failure else FileExistsError):
            run()

    assert list(output.iterdir()) == []
    if not staging_failure:
        assert report.read_text(encoding="utf-8") == "existing report"
        report.unlink()
    result = run()
    assert result["saved"]["artifact_path"].is_file()
    assert result["saved"]["metadata_path"].is_file()
    assert report.is_file()


def test_freeze_backup_failure_can_be_retried(monkeypatch, tmp_path):
    canonical = tmp_path / "canonical"
    canonical.mkdir()
    artifact = canonical / "best_pipeline.joblib"
    artifact.write_bytes(b"synthetic model bytes")
    metadata = canonical / "model_metadata.json"
    initial = {
        "frozen": False,
        "frozen_at": None,
        "artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
    }
    metadata.write_text(json.dumps(initial), encoding="utf-8")
    release_dir = canonical / "release"
    backup = tmp_path / "external" / artifact.name
    monkeypatch.setattr(runner.config, "PROJECT_ROOT", canonical)
    monkeypatch.setattr(runner.config, "CANONICAL_MODEL_ARTIFACT_PATH", artifact)
    monkeypatch.setattr(runner.config, "CANONICAL_MODEL_METADATA_PATH", metadata)
    monkeypatch.setattr(runner.config, "RELEASE_MODELS_DIR", release_dir)
    copy = runner.shutil.copyfileobj

    def fail_backup(source, target):
        if Path(target.name) == backup:
            target.write(b"partial backup")
            raise OSError("simulated backup failure")
        copy(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(runner.shutil, "copyfileobj", fail_backup)
        with pytest.raises(OSError, match="simulated backup failure"):
            runner._perform_freeze(backup)

    assert runner._read_metadata(metadata) == initial
    assert list(release_dir.iterdir()) == []
    assert not backup.exists()

    result = runner._perform_freeze(backup)
    assert runner._read_metadata(metadata)["frozen"] is True
    assert runner._read_metadata(metadata)["frozen_at"] == result["frozen_at"]
    assert backup.read_bytes() == artifact.read_bytes()
    assert Path(result["release_copy"]).read_bytes() == artifact.read_bytes()


def test_frozen_metadata_blocks_normal_mode_before_any_training(monkeypatch, tmp_path):
    metadata_path = tmp_path / "canonical_metadata.json"
    metadata_path.write_text(json.dumps({"frozen": True}), encoding="utf-8")
    monkeypatch.setattr(runner.config, "CANONICAL_MODEL_METADATA_PATH", metadata_path)

    with pytest.raises(PermissionError, match="metadata is frozen"):
        runner.main([])


def test_training_cache_loader_selects_only_review_and_label_from_fixture_file(monkeypatch, tmp_path):
    cache_path = tmp_path / "synthetic_cache_placeholder.csv.gz"
    cache_path.write_bytes(b"fixture placeholder; loader is mocked")
    frame = pd.DataFrame({
        "review": ["excellent film", "awful film"],
        "label": ["positive", "negative"],
        "rating": [10, 1],
        "file": ["positive/1.txt", "negative/1.txt"],
        "subset": ["train", "train"],
    })
    calls = []

    def fake_loader(cache_path=None):
        calls.append(Path(cache_path))
        return frame.copy()

    monkeypatch.setattr(runner, "TRAIN_CACHE_PATH", cache_path)
    monkeypatch.setattr(runner.data, "from_processed_cache", fake_loader)

    X, y, digest = runner._load_authorized_training_input()

    assert calls == [cache_path]
    assert X.tolist() == frame["review"].tolist()
    assert y.tolist() == frame["label"].tolist()
    assert digest == hashlib.sha256(cache_path.read_bytes()).hexdigest()
    assert len(X) == len(y) == 2


def test_repro_prerequisites_verify_artifact_hash_and_reject_duplicate_appendix(monkeypatch, tmp_path):
    artifact_path = tmp_path / "canonical.joblib"
    metadata_path = tmp_path / "canonical_metadata.json"
    report_path = tmp_path / "model_comparison.md"
    artifact_path.write_bytes(b"synthetic model bytes")
    digest = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    metadata_path.write_text(json.dumps({"artifact_sha256": digest}), encoding="utf-8")
    report_path.write_text("# R0 fixture report\n", encoding="utf-8")

    monkeypatch.setattr(runner.config, "CANONICAL_MODEL_ARTIFACT_PATH", artifact_path)
    monkeypatch.setattr(runner.config, "CANONICAL_MODEL_METADATA_PATH", metadata_path)
    monkeypatch.setattr(runner, "MODEL_COMPARISON_REPORT", report_path)

    result = runner._assert_repro_prerequisites()
    assert result["artifact_sha256"] == digest

    artifact_path.write_bytes(b"tampered bytes")
    with pytest.raises(RuntimeError, match="SHA-256 does not match"):
        runner._assert_repro_prerequisites()

    artifact_path.write_bytes(b"synthetic model bytes")
    report_path.write_text("# NFR-01 Reproducibility Appendix\n", encoding="utf-8")
    with pytest.raises(FileExistsError, match="already exists"):
        runner._assert_repro_prerequisites()


def test_smoke_mode_uses_synthetic_fixture_and_isolates_output(monkeypatch, tmp_path, capsys):
    _install_test_split_open_guard(monkeypatch)
    smoke_root = tmp_path / "smoke"
    canonical_artifact = tmp_path / "canonical" / "best_pipeline.joblib"
    canonical_metadata = tmp_path / "canonical" / "model_metadata.json"
    monkeypatch.setattr(runner.config, "SMOKE_MODELS_DIR", smoke_root)
    monkeypatch.setattr(runner.config, "CANONICAL_MODEL_ARTIFACT_PATH", canonical_artifact)
    monkeypatch.setattr(runner.config, "CANONICAL_MODEL_METADATA_PATH", canonical_metadata)

    def forbidden_cache_read(*args, **kwargs):
        raise AssertionError("Smoke mode attempted to load the training cache.")

    monkeypatch.setattr(runner.data, "from_processed_cache", forbidden_cache_read)

    assert runner.main(["--smoke"]) == 0
    output = capsys.readouterr().out
    assert "synthetic smoke run: PASS" in output
    assert "Official test split accessed: NO" in output
    assert "Canonical model directory written: NO" in output

    run_dirs = [path for path in smoke_root.iterdir() if path.is_dir()]
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]
    assert (run_dir / "best_pipeline.joblib").is_file()
    assert (run_dir / "model_metadata.json").is_file()
    assert (run_dir / "model_comparison.md").is_file()
    assert not canonical_artifact.exists()
    assert not canonical_metadata.exists()

    metadata = json.loads((run_dir / "model_metadata.json").read_text(encoding="utf-8"))
    assert metadata["frozen"] is False
    assert metadata["frozen_at"] is None
    assert metadata["data_fingerprint"]["train_rows"] == 60
    assert metadata["data_fingerprint"]["test_rows_expected"] == 0


def test_fixture_r0_r1_harness_writes_only_to_injected_output_directories(
    monkeypatch, tmp_path
):
    """Exercise mode routing with injected synthetic data; not canonical NFR-01."""
    _install_test_split_open_guard(monkeypatch)
    X, y = runner._synthetic_fixture()
    fixture_digest = "a" * 64
    loader_calls = []

    def injected_fixture_provider():
        loader_calls.append("called")
        return X.copy(), y.copy(), fixture_digest

    monkeypatch.setattr(runner, "_load_authorized_training_input", injected_fixture_provider)
    monkeypatch.setattr(runner.config, "MODELS_DIR", tmp_path / "canonical_models_must_stay_empty")
    grids = runner._smoke_param_grids()

    r0_dir = tmp_path / "isolated_r0_fixture"
    r0_report = r0_dir / "model_comparison.md"
    r0 = runner._run_training(
        mode="normal",
        output_dir=r0_dir,
        report_path=r0_report,
        param_grids=grids,
        training_scope="Injected synthetic fixture provider only; not canonical data.",
        test_rows_expected=0,
    )

    primary_report = tmp_path / "fixture_primary_report.md"
    primary_report.write_text(r0_report.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(runner, "MODEL_COMPARISON_REPORT", primary_report)

    r1_dir = tmp_path / "isolated_r1_fixture"
    r1_report = r1_dir / "model_comparison.md"
    r1 = runner._run_training(
        mode="repro",
        output_dir=r1_dir,
        report_path=r1_report,
        param_grids=grids,
        training_scope="Injected synthetic fixture provider only; not canonical data.",
        test_rows_expected=0,
        primary_record=r0["record"],
    )

    assert loader_calls == ["called", "called"]
    assert r0["record"]["training_input_sha256"] == fixture_digest
    assert r1["record"]["training_input_sha256"] == fixture_digest
    for run_dir in (r0_dir, r1_dir):
        assert (run_dir / "best_pipeline.joblib").is_file()
        assert (run_dir / "model_metadata.json").is_file()
        assert (run_dir / "model_comparison.md").is_file()
    assert "NFR-01 Reproducibility Appendix" in primary_report.read_text(encoding="utf-8")

    canonical_root = runner.config.MODELS_DIR
    assert not (canonical_root / "best_pipeline.joblib").exists()
    assert not (canonical_root / "model_metadata.json").exists()


def test_runner_main_rejects_backup_destination_without_freeze():
    with pytest.raises(SystemExit) as exc_info:
        runner.main(["--backup-destination", "external.joblib"])

    assert exc_info.value.code == 2
