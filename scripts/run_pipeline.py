"""ReviewSense Phase 4 command-line runner.

Modes:
    default       Canonical R0 training (requires explicit E2 authorization)
    --smoke       Synthetic-only end-to-end workflow
    --repro       Canonical R1 reproducibility run (requires E2 and R0)
    --freeze      Stage B freeze (requires explicit G1 approval)

The runner never loads the official test split. Test evaluation belongs
to the separate Phase 5 evaluation command.

Each authorization switch stays disabled until its corresponding user
authorization or gate is explicitly granted.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
import uuid
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


# Make the repository root importable when this file is run as a script.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import ParameterGrid

from src import config, data, train


# ---------------------------------------------------------------------
# FAIL-CLOSED AUTHORIZATION SWITCHES
# ---------------------------------------------------------------------

RUNNER_GATES = {
    # The user authorized R0 on the existing processed training cache.
    "canonical_training": True,

    # The user authorized R1 on the same cache after successful R0.
    "reproducibility": True,

    # The user approved Gate G1 after reviewing Stage A evidence.
    "g1_freeze": True,
}


# Report and cache paths are derived from the inspected project layout.
REPORTS_DIR = config.PROJECT_ROOT / "reports"
MODEL_COMPARISON_REPORT = REPORTS_DIR / "model_comparison.md"
TRAIN_CACHE_PATH = config.PROJECT_ROOT / "data" / "processed" / "train.csv.gz"

RUN_RECORD_BEGIN = "<!-- REVIEWSENSE_RUN_RECORD_BEGIN"
RUN_RECORD_END = "REVIEWSENSE_RUN_RECORD_END -->"


# ---------------------------------------------------------------------
# SMALL UTILITIES
# ---------------------------------------------------------------------

def _utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _new_run_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"run_{timestamp}_{uuid.uuid4().hex[:8]}"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def _json_dumps(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )


def _require_gate(name: str, explanation: str) -> None:
    if RUNNER_GATES.get(name) is not True:
        raise PermissionError(
            f"Blocked: {explanation} "
            "The runner's authorization switch is intentionally False."
        )


def _read_metadata(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required metadata file not found: {path}")

    with path.open("r", encoding="utf-8") as stream:
        result = json.load(stream)

    if not isinstance(result, dict):
        raise ValueError(f"Metadata must be a JSON object: {path}")

    return result


def _assert_canonical_not_frozen() -> None:
    """Normal mode must refuse writes once frozen metadata is present."""
    metadata_path = config.CANONICAL_MODEL_METADATA_PATH

    if not metadata_path.is_file():
        return

    metadata = _read_metadata(metadata_path)

    if metadata.get("frozen") is True:
        raise PermissionError(
            "Canonical model metadata is frozen. Normal mode refuses "
            "canonical writes. Use an explicitly authorized isolated mode."
        )


def _assert_new_canonical_targets() -> None:
    """Do not overwrite an existing canonical artifact pair or report."""
    targets = (
        config.CANONICAL_MODEL_ARTIFACT_PATH,
        config.CANONICAL_MODEL_METADATA_PATH,
        MODEL_COMPARISON_REPORT,
    )

    existing = [str(path) for path in targets if path.exists()]

    if existing:
        raise FileExistsError(
            "Canonical output already exists; refusing to overwrite: "
            + ", ".join(existing)
        )


def _assert_repro_prerequisites() -> dict[str, Any]:
    """Require an identifiable successful R0 result before attempting R1."""
    artifact_path = config.CANONICAL_MODEL_ARTIFACT_PATH
    metadata_path = config.CANONICAL_MODEL_METADATA_PATH

    if not artifact_path.is_file():
        raise FileNotFoundError(
            f"R0 canonical artifact is missing: {artifact_path}"
        )

    metadata = _read_metadata(metadata_path)

    declared_hash = metadata.get("artifact_sha256")
    actual_hash = _sha256_file(artifact_path)

    if not declared_hash or actual_hash != declared_hash:
        raise RuntimeError(
            "R0 canonical artifact SHA-256 does not match its metadata."
        )

    if not MODEL_COMPARISON_REPORT.is_file():
        raise FileNotFoundError(
            f"R0 comparison report is missing: {MODEL_COMPARISON_REPORT}"
        )

    report_text = MODEL_COMPARISON_REPORT.read_text(encoding="utf-8")
    if "# NFR-01 Reproducibility Appendix" in report_text:
        raise FileExistsError(
            "An NFR-01 reproducibility appendix already exists. "
            "Refusing to append a duplicate R1 record."
        )

    return metadata


# ---------------------------------------------------------------------
# SYNTHETIC FIXTURES
# ---------------------------------------------------------------------

def _synthetic_fixture() -> tuple[np.ndarray, np.ndarray]:
    """Create fabricated reviews in memory; never reads project data."""
    positive_templates = [
        "excellent wonderful positive story and great acting",
        "brilliant enjoyable uplifting movie with good characters",
        "fantastic film with excellent performances and a lovely plot",
        "really good movie positive engaging story and wonderful cast",
    ]

    negative_templates = [
        "awful terrible negative story and bad acting",
        "boring unpleasant depressing movie with poor characters",
        "horrible film with terrible performances and a weak plot",
        "really bad movie negative dull story and awful cast",
    ]

    reviews: list[str] = []
    labels: list[str] = []

    for index in range(30):
        reviews.append(
            positive_templates[index % len(positive_templates)]
            + f" positiveextra{index}"
        )
        labels.append(config.POSITIVE_LABEL)

    for index in range(30):
        reviews.append(
            negative_templates[index % len(negative_templates)]
            + f" negativeextra{index}"
        )
        labels.append(config.NEGATIVE_LABEL)

    return np.asarray(reviews, dtype=str), np.asarray(labels, dtype=str)


def _smoke_param_grids() -> dict[str, dict[str, list[Any]]]:
    """One configuration per family: smoke only, not the canonical grid."""
    return {
        "MultinomialNB": {
            "tfidf__ngram_range": [(1, 1)],
            "tfidf__min_df": [1],
            "classifier__alpha": [0.5],
        },
        "LogisticRegression": {
            "tfidf__ngram_range": [(1, 1)],
            "tfidf__min_df": [1],
            "classifier__C": [1],
        },
        "LinearSVC": {
            "tfidf__ngram_range": [(1, 1)],
            "tfidf__min_df": [1],
            "classifier__C": [0.5],
        },
    }


# ---------------------------------------------------------------------
# CANONICAL TRAINING INPUT — CALLED ONLY AFTER E2 GATE
# ---------------------------------------------------------------------

def _load_authorized_training_input() -> tuple[np.ndarray, np.ndarray, str]:
    """Read and fingerprint only the explicitly authorized train cache.

    This function is called only by normal/repro modes after the runner's
    authorization checks. It does not access the test cache or raw test
    review files.
    """
    if not TRAIN_CACHE_PATH.is_file():
        raise FileNotFoundError(
            f"Processed training cache not found: {TRAIN_CACHE_PATH}"
        )

    digest_before = _sha256_file(TRAIN_CACHE_PATH)

    # The sole project-data loading call in this runner.
    # This code path is unreachable in smoke mode and while E2 is blocked.
    frame = data.from_processed_cache(cache_path=TRAIN_CACHE_PATH)

    required_columns = {"review", "label"}
    missing = required_columns - set(frame.columns)

    if missing:
        raise ValueError(
            f"Training cache is missing required columns: {sorted(missing)!r}"
        )

    # Explicit feature contract: metadata columns can never enter X.
    X = frame["review"].to_numpy(dtype=object)
    y = frame["label"].to_numpy(dtype=object)

    # Detect a concurrent cache change while the input was being consumed.
    digest_after = _sha256_file(TRAIN_CACHE_PATH)

    if digest_before != digest_after:
        raise RuntimeError(
            "Training cache changed while it was being loaded. "
            "Refusing to fit."
        )

    # The training module performs strict one-dimensional string-label checks.
    return X, y, digest_after


# ---------------------------------------------------------------------
# MODEL METADATA AND REPORT PREPARATION
# ---------------------------------------------------------------------

def _model_params(
    family: str,
    best_params: Mapping[str, Any],
) -> dict[str, Any]:
    """Convert pipeline grid keys into the approved metadata layout."""
    tfidf_params = {
        key.split("__", 1)[1]: copy.deepcopy(value)
        for key, value in best_params.items()
        if key.startswith("tfidf__")
    }

    classifier_params = {
        key.split("__", 1)[1]: copy.deepcopy(value)
        for key, value in best_params.items()
        if key.startswith("classifier__")
    }

    # Record fixed vectorizer settings in addition to selected grid values.
    tfidf_params.update({
        "lowercase": config.TFIDF_LOWERCASE,
        "sublinear_tf": config.TFIDF_SUBLINEAR_TF,
        "max_features": config.TFIDF_MAX_FEATURES,
    })

    # Explicitly record estimator-level randomness independently of CV seed.
    if family == "LinearSVC":
        classifier_params["random_state"] = config.LINEAR_SVC_RANDOM_STATE

    elif family == "LogisticRegression":
        classifier_params["random_state"] = config.RANDOM_STATE
        classifier_params["max_iter"] = config.LOGISTIC_REGRESSION_MAX_ITER

    return {
        "tfidf": tfidf_params,
        "clf": classifier_params,
    }


def _explanation_strategy(family: str, calibration: Any) -> str:
    if family == "MultinomialNB":
        return "log_prob_ratio"

    if family == "LogisticRegression":
        return "coef"

    if family == "LinearSVC" and calibration is not None:
        return "lime_calibrated"

    if family == "LinearSVC":
        return "coef"

    raise ValueError(f"Unknown model family: {family!r}")


def _package_versions() -> dict[str, str]:
    return {
        "scikit-learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "joblib": joblib.__version__,
    }


def _fit_accounting(
    param_grids: Mapping[str, Mapping[str, Any]],
    champion_family: str,
) -> dict[str, int]:
    """Keep pipeline-fit counts and calibration-map fits separate."""
    cv_configurations = sum(
        len(list(ParameterGrid(grid)))
        for grid in param_grids.values()
    )

    cv_fits = cv_configurations * config.CV_N_SPLITS
    best_estimator_refits = len(config.MODEL_FAMILY_REGISTRY)

    calibration_pipeline_fits = (
        config.CALIBRATION_CV_N_SPLITS
        if champion_family == "LinearSVC"
        else 0
    )

    calibration_map_fits = (
        config.CALIBRATION_CV_N_SPLITS
        if champion_family == "LinearSVC"
        else 0
    )

    total_pipeline_fits = (
        cv_fits
        + best_estimator_refits
        + calibration_pipeline_fits
    )

    return {
        "configurations": cv_configurations,
        "cv_pipeline_fits": cv_fits,
        "best_estimator_refits": best_estimator_refits,
        "calibration_pipeline_fits": calibration_pipeline_fits,
        "sigmoid_calibration_map_fits": calibration_map_fits,
        "total_pipeline_fits": total_pipeline_fits,
        "total_fitting_operations": total_pipeline_fits + calibration_map_fits,
    }


def _build_metadata(
    finalized: Mapping[str, Any],
    comparison: Mapping[str, Any],
    train_rows: int,
    test_rows_expected: int,
) -> dict[str, Any]:
    family = finalized["family"]

    return {
        "model_name": family.lower(),
        "pipeline_steps": [
            config.CLEANER_PIPELINE_STEP,
            config.TFIDF_PIPELINE_STEP,
            config.CLASSIFIER_PIPELINE_STEP,
        ],
        "explanation_strategy": _explanation_strategy(
            family,
            finalized["calibration"],
        ),
        "params": _model_params(family, finalized["best_params"]),
        "cv_comparison": copy.deepcopy(comparison["comparison_rows"]),
        "champion": {
            "family": family,
            "best_params": copy.deepcopy(finalized["best_params"]),
            "selection_metric": config.MODEL_SELECTION_METRIC,
            "selection_rule": config.MODEL_SELECTION_RULE,
        },
        "scoring_convention": copy.deepcopy(
            finalized["scoring_convention"]
        ),
        "calibration": copy.deepcopy(finalized["calibration"]),
        "random_state": config.RANDOM_STATE,
        "package_versions": _package_versions(),
        "data_fingerprint": {
            "train_rows": int(train_rows),
            "test_rows_expected": int(test_rows_expected),
        },
    }


def _make_run_record(
    mode: str,
    training_scope: str,
    input_digest: str | None,
    train_rows: int,
    comparison: Mapping[str, Any],
    finalized: Mapping[str, Any],
    metadata: Mapping[str, Any],
    artifact_hash: str,
    elapsed_seconds: float,
    fit_accounting: Mapping[str, int],
) -> dict[str, Any]:
    return {
        "run_mode": mode,
        "training_scope": training_scope,
        "training_input_sha256": input_digest,
        "train_rows": int(train_rows),
        "cv_comparison": copy.deepcopy(comparison["comparison_rows"]),
        "champion": {
            "family": finalized["family"],
            "best_params": copy.deepcopy(finalized["best_params"]),
            "selection_metric": config.MODEL_SELECTION_METRIC,
            "selection_rule": config.MODEL_SELECTION_RULE,
        },
        "calibration": copy.deepcopy(finalized["calibration"]),
        "scoring_convention": copy.deepcopy(
            finalized["scoring_convention"]
        ),
        "data_fingerprint": copy.deepcopy(metadata["data_fingerprint"]),
        "artifact_sha256": artifact_hash,
        "fit_accounting": dict(fit_accounting),
        "elapsed_seconds": round(float(elapsed_seconds), 6),
        "created_at": _utc_now(),
    }


def _render_comparison_report(record: Mapping[str, Any]) -> str:
    """Render a Markdown report with all metrics from each selected config."""
    lines = [
        "# ReviewSense — Phase 4 Model Comparison",
        "",
        f"**Run mode:** `{record['run_mode']}`",
        f"**Training scope:** {record['training_scope']}",
        f"**Created:** {record['created_at']}",
        f"**Training rows:** {record['train_rows']}",
        "",
        "> The family comparison below is uncalibrated. All metrics in each",
        "> row come from that family's single `f1_positive`-selected",
        "> configuration (`best_index_`). Calibrated LinearSVC, if selected,",
        "> is finalized only after family selection.",
        "",
    ]

    if record["training_input_sha256"] is None:
        lines.extend([
            "**Training-input SHA-256:** Not applicable — synthetic fixture.",
            "",
            "**Important:** This is a non-canonical smoke result. It is not",
            "the R0 canonical model comparison or the NFR-01 R1 run.",
            "",
        ])
    else:
        lines.extend([
            f"**Consumed training-cache SHA-256:** "
            f"`{record['training_input_sha256']}`",
            "",
        ])

    metric_columns = (
        ("accuracy", "Accuracy"),
        ("precision_positive", "Positive precision"),
        ("recall_positive", "Positive recall"),
        ("f1_positive", "Positive F1"),
        ("precision_macro", "Macro precision"),
        ("recall_macro", "Macro recall"),
        ("f1_macro", "Macro F1"),
        ("roc_auc", "ROC-AUC"),
    )

    lines.append("## Three-family comparison (uncalibrated)")
    lines.append("")
    lines.append("| Family | " + " | ".join(label for _, label in metric_columns) + " |")
    lines.append("|---|" + "|".join("---:" for _ in metric_columns) + "|")

    for row in record["cv_comparison"]:
        values = [
            f"{float(row[f'mean_cv_{key}']):.8f}"
            for key, _ in metric_columns
        ]
        lines.append("| " + str(row["family"]) + " | " + " | ".join(values) + " |")

    champion = record["champion"]

    lines.extend([
        "",
        "## Champion",
        "",
        f"- **Family:** `{champion['family']}`",
        f"- **Selection metric:** `{champion['selection_metric']}`",
        f"- **Selection rule:** {champion['selection_rule']}",
        f"- **Best parameters:** `{json.dumps(champion['best_params'], ensure_ascii=False, default=list)}`",
        "",
        "## Finalization",
        "",
        f"- **Calibration:** `{json.dumps(record['calibration'], ensure_ascii=False, default=list)}`",
        f"- **Scoring convention verified:** `{record['scoring_convention']['verified']}`",
        f"- **Artifact SHA-256:** `{record['artifact_sha256']}`",
        "",
        "## Fit accounting",
        "",
        "| Count | Value |",
        "|---|---:|",
    ])

    for key, value in record["fit_accounting"].items():
        lines.append(f"| {key} | {value} |")

    lines.extend([
        "",
        f"**Elapsed training/finalization/save time:** "
        f"{record['elapsed_seconds']:.3f} seconds",
        "",
        "No official test-split content or ratings were loaded or evaluated.",
        "",
        RUN_RECORD_BEGIN,
        _json_dumps(record),
        RUN_RECORD_END,
        "",
    ])

    return "\n".join(lines)


# ---------------------------------------------------------------------
# REPRODUCIBILITY COMPARISON
# ---------------------------------------------------------------------

def _load_primary_run_record(report_path: Path) -> dict[str, Any]:
    text = report_path.read_text(encoding="utf-8")

    pattern = re.compile(
        re.escape(RUN_RECORD_BEGIN)
        + r"\s*(.*?)\s*"
        + re.escape(RUN_RECORD_END),
        flags=re.DOTALL,
    )

    match = pattern.search(text)

    if match is None:
        raise ValueError(
            "Canonical comparison report has no machine-readable R0 run record."
        )

    record = json.loads(match.group(1))

    if not isinstance(record, dict):
        raise ValueError("R0 run record must be a JSON object.")

    return record


def _assert_reproducible(
    primary_record: Mapping[str, Any],
    current_record: Mapping[str, Any],
) -> None:
    if primary_record.get("training_input_sha256") is None:
        raise ValueError("R0 report does not contain a training-cache digest.")

    if (
        primary_record["training_input_sha256"]
        != current_record.get("training_input_sha256")
    ):
        raise RuntimeError(
            "R1 consumed training-cache digest differs from R0."
        )

    checks = (
        ("cv_comparison", "CV metrics/configuration comparison"),
        ("champion", "champion family/parameters/selection rule"),
    )

    for key, description in checks:
        old_value = json.dumps(
            primary_record.get(key),
            sort_keys=True,
            ensure_ascii=False,
        )
        new_value = json.dumps(
            current_record.get(key),
            sort_keys=True,
            ensure_ascii=False,
        )

        if old_value != new_value:
            raise RuntimeError(
                f"R1 reproducibility check failed: {description} differs."
            )


def _append_reproducibility_appendix(
    report_path: Path,
    primary_record: Mapping[str, Any],
    repro_record: Mapping[str, Any],
) -> None:
    appendix = [
        "",
        "---",
        "",
        "# NFR-01 Reproducibility Appendix",
        "",
        f"- **R0 input SHA-256:** `{primary_record['training_input_sha256']}`",
        f"- **R1 input SHA-256:** `{repro_record['training_input_sha256']}`",
        "- **Input digest match:** PASS",
        "- **CV metrics and selected configurations:** exact JSON equality PASS",
        "- **Champion and selection rule:** exact JSON equality PASS",
        f"- **R1 artifact SHA-256:** `{repro_record['artifact_sha256']}`",
        f"- **R1 elapsed seconds:** {repro_record['elapsed_seconds']:.3f}",
        "",
        "R1 is a complete second canonical training run on the same",
        "authorized training input. A fixture-based routing test or smoke",
        "run is not a substitute for this NFR-01 evidence.",
        "",
    ]

    with report_path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(appendix))


# ---------------------------------------------------------------------
# TRAINING ORCHESTRATION
# ---------------------------------------------------------------------

def _run_training(
    mode: str,
    output_dir: Path,
    report_path: Path,
    param_grids: Mapping[str, Mapping[str, Any]] | None,
    training_scope: str,
    test_rows_expected: int,
    primary_record: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()

    if mode == "smoke":
        X, y = _synthetic_fixture()
        input_digest = None
    else:
        X, y, input_digest = _load_authorized_training_input()

    comparison = train.compare_families(
        X,
        y,
        param_grids=param_grids,
    )

    finalized = train.finalize_champion(comparison, X, y)

    if param_grids is None:
        effective_grids = {}
        for family in config.MODEL_FAMILY_REGISTRY:
            grid = copy.deepcopy(config.TFIDF_PARAM_GRID)
            grid.update(copy.deepcopy(config.MODEL_FAMILY_PARAM_GRIDS[family]))
            effective_grids[family] = grid
    else:
        effective_grids = copy.deepcopy(dict(param_grids))

    accounting = _fit_accounting(
        effective_grids,
        finalized["family"],
    )

    metadata = _build_metadata(
        finalized,
        comparison,
        train_rows=len(y),
        test_rows_expected=test_rows_expected,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=output_dir) as model_stage, \
            tempfile.TemporaryDirectory(dir=report_path.parent) as report_stage:
        saved = train.save_champion(finalized["pipeline"], metadata, Path(model_stage))
        record = _make_run_record(
            mode=mode,
            training_scope=training_scope,
            input_digest=input_digest,
            train_rows=len(y),
            comparison=comparison,
            finalized=finalized,
            metadata=metadata,
            artifact_hash=saved["artifact_sha256"],
            elapsed_seconds=time.perf_counter() - started,
            fit_accounting=accounting,
        )

        if mode == "repro":
            if primary_record is None:
                raise ValueError("R1 is missing its primary R0 reference record.")
            _assert_reproducible(primary_record, record)

        staged_report = Path(report_stage) / report_path.name
        staged_report.write_text(
            _render_comparison_report(record), encoding="utf-8", newline="\n"
        )
        staged_artifact = saved["artifact_path"]
        staged_metadata = saved["metadata_path"]
        artifact_path = output_dir / staged_artifact.name
        metadata_path = output_dir / staged_metadata.name

        # Publish only fully written files. A link fails if another run
        # already claimed the destination. Roll back only our own links.
        with ExitStack() as rollback:
            for source, target in (
                (staged_artifact, artifact_path),
                (staged_report, report_path),
                (staged_metadata, metadata_path),
            ):
                os.link(source, target)
                rollback.callback(target.unlink, missing_ok=True)

            if mode == "repro":
                _append_reproducibility_appendix(MODEL_COMPARISON_REPORT, primary_record, record)

            rollback.pop_all()

    saved["artifact_path"] = artifact_path
    saved["metadata_path"] = metadata_path

    return {
        "record": record,
        "saved": saved,
        "report_path": report_path,
        "output_dir": output_dir,
    }


# ---------------------------------------------------------------------
# FREEZE — G1 STAGE B ONLY
# ---------------------------------------------------------------------

def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            stream.write(_json_dumps(payload))
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())

        os.replace(temporary_path, path)
        temporary_path = None

    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _perform_freeze(backup_destination: Path) -> dict[str, Any]:
    """Execute the Stage B freeze after the explicit G1 gate is enabled."""
    artifact_path = config.CANONICAL_MODEL_ARTIFACT_PATH
    metadata_path = config.CANONICAL_MODEL_METADATA_PATH

    if not artifact_path.is_file():
        raise FileNotFoundError(f"Canonical artifact missing: {artifact_path}")

    metadata = _read_metadata(metadata_path)

    if metadata.get("frozen") is not False:
        raise RuntimeError(
            "Freeze requires canonical metadata to state frozen: false explicitly."
        )

    if metadata.get("frozen_at") is not None:
        raise RuntimeError(
            "Freeze requires frozen_at to be null before Stage B."
        )

    actual_hash = _sha256_file(artifact_path)
    declared_hash = metadata.get("artifact_sha256")

    if not declared_hash or actual_hash != declared_hash:
        raise RuntimeError(
            "Canonical artifact SHA-256 does not match metadata. "
            "Freeze refused."
        )

    backup_path = backup_destination.expanduser().resolve()
    project_root = config.PROJECT_ROOT.resolve()

    if backup_path == project_root or backup_path.is_relative_to(project_root):
        raise ValueError(
            "External backup destination must be outside the project directory."
        )

    short_hash = actual_hash[:12]
    release_path = (
        config.RELEASE_MODELS_DIR
        / f"best_pipeline_{short_hash}.joblib"
    )

    if release_path.exists():
        raise FileExistsError(f"Release copy already exists: {release_path}")

    if backup_path.exists():
        raise FileExistsError(f"External backup already exists: {backup_path}")

    with ExitStack() as rollback:
        for source, target in ((artifact_path, release_path), (release_path, backup_path)):
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open("rb") as source_stream, target.open("xb") as target_stream:
                rollback.callback(target.unlink, missing_ok=True)
                shutil.copyfileobj(source_stream, target_stream)
                target_stream.flush()
                os.fsync(target_stream.fileno())
            if _sha256_file(target) != actual_hash:
                raise RuntimeError(f"Freeze copy SHA-256 does not match: {target}")

        metadata["frozen"] = True
        metadata["frozen_at"] = _utc_now()
        _write_json_atomic(metadata_path, metadata)
        rollback.pop_all()

    return {
        "canonical_artifact": str(artifact_path),
        "release_copy": str(release_path),
        "external_backup": str(backup_path),
        "sha256": actual_hash,
        "frozen_at": metadata["frozen_at"],
    }


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ReviewSense Phase 4 model pipeline runner."
    )

    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--smoke",
        action="store_true",
        help="Run the complete workflow on synthetic fixtures only.",
    )
    modes.add_argument(
        "--repro",
        action="store_true",
        help="Run the second canonical training search (R1).",
    )
    modes.add_argument(
        "--freeze",
        action="store_true",
        help="Perform the G1 Stage B freeze (requires explicit approval).",
    )

    parser.add_argument(
        "--backup-destination",
        type=Path,
        help="External backup file path; valid only with --freeze.",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.freeze:
        if args.backup_destination is None:
            parser.error("--freeze requires --backup-destination.")
    elif args.backup_destination is not None:
        parser.error("--backup-destination is valid only with --freeze.")

    # -------------------------------------------------------------
    # SMOKE — synthetic fixture-only training.
    # -------------------------------------------------------------
    if args.smoke:
        run_id = _new_run_id()
        output_dir = config.SMOKE_MODELS_DIR / run_id
        report_path = output_dir / "model_comparison.md"

        result = _run_training(
            mode="smoke",
            output_dir=output_dir,
            report_path=report_path,
            param_grids=_smoke_param_grids(),
            training_scope="Synthetic fabricated reviews only; no project data.",
            test_rows_expected=0,
        )

        print("ReviewSense synthetic smoke run: PASS")
        print(f"Champion: {result['record']['champion']['family']}")
        print(f"Artifact: {result['saved']['artifact_path']}")
        print(f"Metadata: {result['saved']['metadata_path']}")
        print(f"Report: {result['report_path']}")
        print(f"Artifact SHA-256: {result['saved']['artifact_sha256']}")
        print(
            "Elapsed seconds: "
            f"{result['record']['elapsed_seconds']:.3f}"
        )
        print("Official test split accessed: NO")
        print("Canonical model directory written: NO")
        return 0

    # -------------------------------------------------------------
    # FREEZE — only after explicit G1 approval.
    # -------------------------------------------------------------
    if args.freeze:
        _require_gate(
            "g1_freeze",
            "Stage B freeze requires your explicit G1 approval.",
        )

        result = _perform_freeze(args.backup_destination)

        print("Stage B freeze verification: PASS")
        for key, value in result.items():
            print(f"{key}: {value}")

        print(
            "Next governance action: review and commit exactly "
            "models/model_metadata.json; do not stage the model binary."
        )
        return 0

    # -------------------------------------------------------------
    # REPRO — requires E2 and successful R0.
    # -------------------------------------------------------------
    if args.repro:
        _require_gate(
            "canonical_training",
            "R1 consumes the separately authorized canonical training input.",
        )
        _require_gate(
            "reproducibility",
            "R1 requires the R0 run and explicit reproducibility authorization.",
        )

        canonical_metadata = _assert_repro_prerequisites()
        primary_record = _load_primary_run_record(MODEL_COMPARISON_REPORT)

        if canonical_metadata.get("artifact_sha256") != primary_record.get("artifact_sha256"):
            raise RuntimeError(
                "R0 metadata artifact hash does not match its report record."
            )

        run_id = _new_run_id()
        output_dir = config.REPRO_MODELS_DIR / run_id
        report_path = output_dir / "model_comparison.md"

        expected_test_rows = (
            int(config.EXPECTED_LABELED_REVIEW_COUNT)
            - int(config.EXPECTED_LABELED_REVIEW_COUNT // 2)
        )

        result = _run_training(
            mode="repro",
            output_dir=output_dir,
            report_path=report_path,
            param_grids=None,
            training_scope="Authorized processed training cache; R1.",
            test_rows_expected=expected_test_rows,
            primary_record=primary_record,
        )

        print("NFR-01 R1 reproducibility run: PASS")
        print(f"Champion: {result['record']['champion']['family']}")
        print(f"Artifact: {result['saved']['artifact_path']}")
        print(f"Report: {result['report_path']}")
        print(f"Artifact SHA-256: {result['saved']['artifact_sha256']}")
        return 0

    # -------------------------------------------------------------
    # NORMAL — canonical R0 on the authorized training cache.
    # -------------------------------------------------------------
    _assert_canonical_not_frozen()

    _require_gate(
        "canonical_training",
        "Canonical R0 requires your separate E2 training-input authorization.",
    )

    _assert_new_canonical_targets()

    expected_test_rows = (
        int(config.EXPECTED_LABELED_REVIEW_COUNT)
        - int(config.EXPECTED_LABELED_REVIEW_COUNT // 2)
    )

    result = _run_training(
        mode="normal",
        output_dir=config.MODELS_DIR,
        report_path=MODEL_COMPARISON_REPORT,
        param_grids=None,
        training_scope="Authorized processed training cache; canonical R0.",
        test_rows_expected=expected_test_rows,
    )

    print("Canonical R0 training: COMPLETE")
    print(f"Champion: {result['record']['champion']['family']}")
    print(f"Artifact: {result['saved']['artifact_path']}")
    print(f"Metadata: {result['saved']['metadata_path']}")
    print(f"Report: {result['report_path']}")
    print(f"Artifact SHA-256: {result['saved']['artifact_sha256']}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(2)
