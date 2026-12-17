"""Phase 4 model development for ReviewSense.

This module implements training and champion-finalization logic only.
It never loads the dataset or accesses the processed cache.

Callers must supply a one-dimensional sequence of raw review strings
and a separate one-dimensional sequence of sentiment labels.

Canonical use of this module is subject to the separate E2
training-input authorization and the C1 configuration lock.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import (
    GridSearchCV,
    ParameterGrid,
    StratifiedKFold,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config import (
    CALIBRATION_CV_N_SPLITS,
    CALIBRATION_CV_RANDOM_STATE,
    CALIBRATION_CV_SHUFFLE,
    CALIBRATION_ENSEMBLE,
    CALIBRATION_METHOD,
    CANONICAL_MODEL_ARTIFACT_PATH,
    CANONICAL_MODEL_METADATA_PATH,
    CLASSIFIER_PIPELINE_STEP,
    CV_N_SPLITS,
    CV_RANDOM_STATE,
    CV_SHUFFLE,
    LINEAR_SVC_RANDOM_STATE,
    LOGISTIC_REGRESSION_MAX_ITER,
    MODEL_ARTIFACT_FILENAME,
    MODEL_FAMILY_PARAM_GRIDS,
    MODEL_FAMILY_REGISTRY,
    MODEL_FAMILY_SIMPLICITY_ORDER,
    MODEL_METADATA_FILENAME,
    MODEL_SELECTION_METRIC,
    MODEL_SELECTION_RULE,
    MODELS_DIR,
    POSITIVE_LABEL,
    NEGATIVE_LABEL,
    RANDOM_STATE,
    TFIDF_LOWERCASE,
    TFIDF_MAX_FEATURES,
    TFIDF_MIN_DF_GRID,
    TFIDF_NGRAM_RANGE_GRID,
    TFIDF_PARAM_GRID,
    TFIDF_PIPELINE_STEP,
    TFIDF_SUBLINEAR_TF,
    CLEANER_PIPELINE_STEP,
)
from src.evaluate import positive_class_scores
from src.preprocess import TextCleaner


# ---------------------------------------------------------------------
# MULTI-METRIC SCORING
# ---------------------------------------------------------------------

# Positive-class metrics explicitly use the semantic string label.
# Macro metrics are reporting-only: GridSearchCV refits solely on
# MODEL_SELECTION_METRIC ("f1_positive").
# Built-in roc_auc selects decision_function when available, otherwise
# predict_proba. The approved binary labels sort as negative, positive.

SCORING = {
    "accuracy": "accuracy",
    "precision_positive": make_scorer(
        precision_score,
        pos_label=POSITIVE_LABEL,
        zero_division=0,
    ),
    "recall_positive": make_scorer(
        recall_score,
        pos_label=POSITIVE_LABEL,
        zero_division=0,
    ),
    "f1_positive": make_scorer(
        f1_score,
        pos_label=POSITIVE_LABEL,
        zero_division=0,
    ),
    "precision_macro": make_scorer(
        precision_score,
        average="macro",
        zero_division=0,
    ),
    "recall_macro": make_scorer(
        recall_score,
        average="macro",
        zero_division=0,
    ),
    "f1_macro": make_scorer(
        f1_score,
        average="macro",
        zero_division=0,
    ),
    "roc_auc": "roc_auc",
}

COMPARISON_METRICS = (
    "accuracy",
    "precision_positive",
    "recall_positive",
    "f1_positive",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "roc_auc",
)

REQUIRED_METADATA_FIELDS = (
    "model_name",
    "pipeline_steps",
    "explanation_strategy",
    "params",
    "cv_comparison",
    "champion",
    "scoring_convention",
    "calibration",
    "random_state",
    "package_versions",
    "data_fingerprint",
)


# ---------------------------------------------------------------------
# INPUT VALIDATION
# ---------------------------------------------------------------------

def _validate_training_inputs(X: Any, y: Any) -> tuple[np.ndarray, np.ndarray]:
    """Validate separate one-dimensional review and label inputs.

    DataFrames are deliberately rejected. The caller must select only
    the review feature and label target before entering this module.
    """
    if hasattr(X, "columns") or hasattr(y, "columns"):
        raise TypeError(
            "X and y must be separate one-dimensional inputs; "
            "DataFrames with metadata columns are not accepted."
        )

    X_values = np.asarray(X, dtype=object)
    y_values = np.asarray(y, dtype=object)

    if X_values.ndim != 1:
        raise ValueError("X must be one-dimensional raw review text.")

    if y_values.ndim != 1:
        raise ValueError("y must be one-dimensional sentiment labels.")

    if X_values.size == 0 or y_values.size == 0:
        raise ValueError("Training inputs cannot be empty.")

    if X_values.size != y_values.size:
        raise ValueError("X and y must contain the same number of rows.")

    if not all(isinstance(value, str) for value in X_values):
        raise TypeError("Every X value must be a raw review string.")

    if not all(isinstance(value, str) for value in y_values):
        raise TypeError("Every y value must be a string sentiment label.")

    labels = set(y_values.tolist())
    expected_labels = {NEGATIVE_LABEL, POSITIVE_LABEL}

    if labels != expected_labels:
        raise ValueError(
            "Training labels must contain exactly the configured classes: "
            f"{sorted(expected_labels)!r}; received {sorted(labels)!r}."
        )

    counts = {
        label: int(np.count_nonzero(y_values == label))
        for label in expected_labels
    }

    if min(counts.values()) < CV_N_SPLITS:
        raise ValueError(
            f"Each class must contain at least {CV_N_SPLITS} rows for "
            f"stratified CV; received {counts!r}."
        )

    return (
        np.asarray(X_values, dtype=str),
        np.asarray(y_values, dtype=str),
    )


def _make_cv() -> StratifiedKFold:
    """Create the approved deterministic training-only CV splitter."""
    return StratifiedKFold(
        n_splits=CV_N_SPLITS,
        shuffle=CV_SHUFFLE,
        random_state=CV_RANDOM_STATE,
    )


def _default_param_grid(family: str) -> dict[str, list[Any]]:
    """Combine the shared TF-IDF grid with one family's estimator grid."""
    if family not in MODEL_FAMILY_REGISTRY:
        raise ValueError(f"Unknown model family: {family!r}")

    grid = copy.deepcopy(TFIDF_PARAM_GRID)
    grid.update(copy.deepcopy(MODEL_FAMILY_PARAM_GRIDS[family]))
    return grid


# ---------------------------------------------------------------------
# PIPELINE CONSTRUCTION
# ---------------------------------------------------------------------

def build_pipeline(family: str) -> Pipeline:
    """Build one of the three approved unfitted model pipelines.

    Exact structure:
        TextCleaner -> TfidfVectorizer -> classifier

    LinearSVC receives its explicit random state. The CV splitter has
    its own separately controlled seed.
    """
    if family == "MultinomialNB":
        classifier = MultinomialNB()

    elif family == "LogisticRegression":
        classifier = LogisticRegression(
            max_iter=LOGISTIC_REGRESSION_MAX_ITER,
            random_state=RANDOM_STATE,
        )

    elif family == "LinearSVC":
        classifier = LinearSVC(
            random_state=LINEAR_SVC_RANDOM_STATE,
        )

    else:
        raise ValueError(
            f"Unsupported model family {family!r}. "
            f"Expected one of {MODEL_FAMILY_REGISTRY!r}."
        )

    vectorizer = TfidfVectorizer(
        lowercase=TFIDF_LOWERCASE,
        ngram_range=TFIDF_NGRAM_RANGE_GRID[0],
        min_df=TFIDF_MIN_DF_GRID[0],
        sublinear_tf=TFIDF_SUBLINEAR_TF,
        max_features=TFIDF_MAX_FEATURES,
    )

    return Pipeline([
        (CLEANER_PIPELINE_STEP, TextCleaner()),
        (TFIDF_PIPELINE_STEP, vectorizer),
        (CLASSIFIER_PIPELINE_STEP, classifier),
    ])


# ---------------------------------------------------------------------
# INDIVIDUAL FAMILY SEARCH
# ---------------------------------------------------------------------

def run_grid_search(
    X: Any,
    y: Any,
    family: str,
    param_grid: Mapping[str, Any] | None = None,
) -> GridSearchCV:
    """Fit one family's GridSearchCV on caller-supplied training inputs.

    The default grid is the complete approved D-04 grid. An explicit
    param_grid argument is available for small synthetic tests and the
    fixture smoke mode; canonical callers must use the locked defaults.

    This function performs fitting. It does not load data or authorize
    access to any project dataset.
    """
    X_values, y_values = _validate_training_inputs(X, y)

    estimator = build_pipeline(family)

    selected_grid = (
        _default_param_grid(family)
        if param_grid is None
        else copy.deepcopy(dict(param_grid))
    )

    if not selected_grid:
        raise ValueError("Parameter grid cannot be empty.")

    valid_keys = set(estimator.get_params(deep=True))
    invalid_keys = set(selected_grid) - valid_keys

    if invalid_keys:
        raise ValueError(
            f"Invalid pipeline parameter keys: {sorted(invalid_keys)!r}."
        )

    if len(ParameterGrid(selected_grid)) == 0:
        raise ValueError("Parameter grid generated no configurations.")

    search = GridSearchCV(
        estimator=estimator,
        param_grid=selected_grid,
        scoring=SCORING,
        refit=MODEL_SELECTION_METRIC,
        cv=_make_cv(),
        return_train_score=False,
        error_score="raise",
        n_jobs=None,
    )

    search.fit(X_values, y_values)
    return search


# ---------------------------------------------------------------------
# SAME-CONFIGURATION COMPARISON AND DETERMINISTIC SELECTION
# ---------------------------------------------------------------------

def _comparison_row(
    family: str,
    search: GridSearchCV,
) -> dict[str, Any]:
    """Read all reported CV metrics from one best_index_ configuration."""
    selected_index = int(search.best_index_)
    results = search.cv_results_

    row: dict[str, Any] = {
        "family": family,
        "best_index": selected_index,
        "best_params": copy.deepcopy(search.best_params_),
    }

    for metric in COMPARISON_METRICS:
        key = f"mean_test_{metric}"

        if key not in results:
            raise KeyError(
                f"GridSearchCV result is missing expected metric {key!r}."
            )

        value = float(results[key][selected_index])

        if not np.isfinite(value):
            raise ValueError(
                f"Selected configuration produced non-finite {metric}: "
                f"{value!r}."
            )

        row[f"mean_cv_{metric}"] = value

    return row


def select_champion(comparison_rows: list[dict[str, Any]]) -> str:
    """Apply the exact pre-declared D-03 deterministic selection rule.

    Ordering:
      1. mean CV f1_positive descending
      2. mean CV ROC-AUC descending
      3. simplicity order MNB < LogisticRegression < LinearSVC
      4. family name
    """
    if len(comparison_rows) != len(MODEL_FAMILY_REGISTRY):
        raise ValueError(
            "Champion selection requires exactly three family rows."
        )

    families = [row.get("family") for row in comparison_rows]

    if len(set(families)) != len(families):
        raise ValueError("Duplicate model family in comparison rows.")

    if set(families) != set(MODEL_FAMILY_REGISTRY):
        raise ValueError(
            "Comparison rows must contain exactly the three approved "
            f"families: {MODEL_FAMILY_REGISTRY!r}."
        )

    simplicity = {
        family: index
        for index, family in enumerate(MODEL_FAMILY_SIMPLICITY_ORDER)
    }

    for row in comparison_rows:
        for metric in ("mean_cv_f1_positive", "mean_cv_roc_auc"):
            if metric not in row or not np.isfinite(float(row[metric])):
                raise ValueError(
                    f"Missing or invalid selection metric {metric!r}."
                )

    ordered = sorted(
        comparison_rows,
        key=lambda row: (
            -float(row["mean_cv_f1_positive"]),
            -float(row["mean_cv_roc_auc"]),
            simplicity[row["family"]],
            row["family"],
        ),
    )

    return str(ordered[0]["family"])


def compare_families(
    X: Any,
    y: Any,
    param_grids: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Fit and compare exactly the three approved uncalibrated families.

    Every comparison row reads all metrics from that family's single
    f1_positive-selected configuration.

    param_grids is intended for synthetic smoke tests only. Canonical
    callers must omit it and use the complete C1-locked configuration.
    """
    X_values, y_values = _validate_training_inputs(X, y)

    if param_grids is not None:
        if set(param_grids) != set(MODEL_FAMILY_REGISTRY):
            raise ValueError(
                "A fixture grid override must explicitly cover all "
                "three approved model families."
            )

    searches: dict[str, GridSearchCV] = {}
    rows: list[dict[str, Any]] = []

    for family in MODEL_FAMILY_REGISTRY:
        family_grid = (
            None if param_grids is None else param_grids[family]
        )

        search = run_grid_search(
            X_values,
            y_values,
            family,
            param_grid=family_grid,
        )

        searches[family] = search
        rows.append(_comparison_row(family, search))

    champion_family = select_champion(rows)

    return {
        "searches": searches,
        "comparison_rows": rows,
        "champion_family": champion_family,
        "champion_search": searches[champion_family],
        "selection_metric": MODEL_SELECTION_METRIC,
        "selection_rule": MODEL_SELECTION_RULE,
    }


# ---------------------------------------------------------------------
# CHAMPION FINALIZATION AND CONDITIONAL CALIBRATION
# ---------------------------------------------------------------------

def _classifier_and_classes(estimator: Any) -> tuple[Any, np.ndarray]:
    """Return the final classifier and its fitted class order."""
    named_steps = getattr(estimator, "named_steps", None)

    if named_steps is None:
        classifier = estimator
    else:
        try:
            classifier = named_steps[CLASSIFIER_PIPELINE_STEP]
        except (KeyError, TypeError) as exc:
            raise TypeError(
                "Fitted pipeline is missing its classifier step."
            ) from exc

    classes = getattr(classifier, "classes_", None)

    if classes is None:
        raise ValueError("Fitted estimator has no classes_ attribute.")

    class_values = np.asarray(classes)

    if class_values.ndim != 1 or class_values.size != 2:
        raise ValueError("Expected exactly two fitted classes.")

    positive_indices = np.flatnonzero(class_values == POSITIVE_LABEL)

    if positive_indices.size != 1:
        raise ValueError(
            f"Positive class {POSITIVE_LABEL!r} is absent or ambiguous."
        )

    return classifier, class_values


def _score_method(estimator: Any) -> str:
    """Identify the score response used by an estimator."""
    if callable(getattr(estimator, "predict_proba", None)):
        return "predict_proba"

    if callable(getattr(estimator, "decision_function", None)):
        return "decision_function"

    raise TypeError(
        "Champion must expose predict_proba or decision_function."
    )


def _verify_positive_scores(
    estimator: Any,
    X_preview: np.ndarray,
) -> dict[str, Any]:
    """Assert C-35 class order and score extraction on a small input slice."""
    _, classes = _classifier_and_classes(estimator)

    positive_index = int(
        np.flatnonzero(classes == POSITIVE_LABEL)[0]
    )

    scores = np.asarray(positive_class_scores(estimator, X_preview))

    if scores.ndim != 1 or scores.shape[0] != len(X_preview):
        raise ValueError(
            "positive_class_scores returned an invalid output shape."
        )

    if not np.issubdtype(scores.dtype, np.number):
        raise TypeError("Positive-class scores are not numeric.")

    if not np.all(np.isfinite(scores)):
        raise ValueError("Positive-class scores contain non-finite values.")

    return {
        "classes": [str(value) for value in classes.tolist()],
        "positive_class_index": positive_index,
        "score_method": _score_method(estimator),
        "score_count": int(scores.size),
    }


def finalize_champion(
    comparison: Mapping[str, Any],
    X: Any,
    y: Any,
) -> dict[str, Any]:
    """Finalize the selected family and calibrate LinearSVC only if needed.

    NB and LogisticRegression reuse the winning GridSearchCV best_estimator_.
    LinearSVC is calibrated only after uncalibrated family selection.
    Calibration wraps a newly rebuilt complete pipeline, so every
    calibration fold refits TextCleaner and TF-IDF inside that fold.
    """
    X_values, y_values = _validate_training_inputs(X, y)

    required = {"searches", "comparison_rows", "champion_family"}
    if not required.issubset(comparison):
        raise ValueError(
            f"Comparison result is missing keys: {sorted(required - set(comparison))!r}."
        )

    comparison_rows = comparison["comparison_rows"]

    if comparison.get("selection_metric") != MODEL_SELECTION_METRIC:
        raise ValueError(
            "Comparison selection metric does not match the locked configuration."
        )

    if comparison.get("selection_rule") != MODEL_SELECTION_RULE:
        raise ValueError(
            "Comparison selection rule does not match D-03."
        )

    family = select_champion(comparison_rows)
    declared_family = str(comparison["champion_family"])

    if declared_family != family:
        raise ValueError(
            "Declared champion does not match the D-03 comparison winner: "
            f"declared={declared_family!r}, selected={family!r}."
        )

    searches = comparison["searches"]
    if family not in searches:
        raise ValueError("Champion search object is missing.")

    search = searches[family]
    uncalibrated_pipeline = search.best_estimator_

    # C-35: verify the selected, uncalibrated estimator's score convention.
    preview = X_values[: min(32, len(X_values))]
    selection_convention = _verify_positive_scores(
        uncalibrated_pipeline,
        preview,
    )

    calibration_metadata: dict[str, Any] | None = None

    if family == "LinearSVC":
        # Rebuild the complete pipeline unfitted, then apply winning params.
        calibration_estimator = build_pipeline("LinearSVC")
        calibration_estimator.set_params(**search.best_params_)

        calibrated = CalibratedClassifierCV(
            estimator=calibration_estimator,
            method=CALIBRATION_METHOD,
            cv=StratifiedKFold(
                n_splits=CALIBRATION_CV_N_SPLITS,
                shuffle=CALIBRATION_CV_SHUFFLE,
                random_state=CALIBRATION_CV_RANDOM_STATE,
            ),
            ensemble=CALIBRATION_ENSEMBLE,
        )

        calibrated.fit(X_values, y_values)

        fitted_pairs = getattr(calibrated, "calibrated_classifiers_", None)

        if fitted_pairs is None or len(fitted_pairs) != CALIBRATION_CV_N_SPLITS:
            raise RuntimeError(
                "CalibratedClassifierCV did not produce the expected "
                "number of fitted calibration-fold pairs."
            )

        expected_steps = [
            CLEANER_PIPELINE_STEP,
            TFIDF_PIPELINE_STEP,
            CLASSIFIER_PIPELINE_STEP,
        ]

        # Structural leakage check: each of the five fitted estimators
        # must contain the complete cleaner + TF-IDF + classifier pipeline.
        for fold_index, pair in enumerate(fitted_pairs):
            fitted_pipeline = getattr(pair, "estimator", None)
            fitted_steps = getattr(fitted_pipeline, "named_steps", None)

            if fitted_steps is None or list(fitted_steps) != expected_steps:
                raise RuntimeError(
                    "Calibration fold "
                    f"{fold_index} does not contain the complete pipeline."
                )

        champion_pipeline = calibrated

        calibration_metadata = {
            "method": CALIBRATION_METHOD,
            "cv_n_splits": CALIBRATION_CV_N_SPLITS,
            "cv_shuffle": CALIBRATION_CV_SHUFFLE,
            "cv_random_state": CALIBRATION_CV_RANDOM_STATE,
            "ensemble": CALIBRATION_ENSEMBLE,
            "wrapped_pipeline_steps": expected_steps,
            "fitted_calibration_pairs": len(fitted_pairs),
            "full_data_refit": False,
        }

    else:
        # Reuse the GridSearchCV full-data best_estimator_; no separate refit.
        champion_pipeline = uncalibrated_pipeline

    # C-35: verify the final champion's positive score method and class order.
    champion_convention = _verify_positive_scores(
        champion_pipeline,
        preview,
    )

    scoring_convention = {
        "positive_label": POSITIVE_LABEL,
        "selection_estimator": selection_convention,
        "final_champion_estimator": champion_convention,
        "helper": "src.evaluate.positive_class_scores",
        "verified": True,
        "verification_sample_size": int(len(preview)),
    }

    selected_rows = [
        row
        for row in comparison["comparison_rows"]
        if row["family"] == family
    ]

    if len(selected_rows) != 1:
        raise ValueError("Champion must have exactly one comparison row.")

    return {
        "family": family,
        "pipeline": champion_pipeline,
        "best_params": copy.deepcopy(search.best_params_),
        "selection_row": copy.deepcopy(selected_rows[0]),
        "selection_metric": MODEL_SELECTION_METRIC,
        "selection_rule": MODEL_SELECTION_RULE,
        "scoring_convention": scoring_convention,
        "calibration": calibration_metadata,
    }


# ---------------------------------------------------------------------
# ARTIFACT HASHING AND PAIR SAVING
# ---------------------------------------------------------------------

def _sha256_file(path: Path) -> str:
    """Compute SHA-256 incrementally without loading the full file in memory."""
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def save_champion(
    champion_pipeline: Any,
    metadata: Mapping[str, Any],
    output_dir: str | Path,
) -> dict[str, Any]:
    """Save a champion artifact and metadata as a new, unfrozen pair.

    output_dir is mandatory to prevent accidental implicit writes to the
    canonical models/ directory. The runner is responsible for choosing
    the canonical, smoke, or reproducibility destination.

    Existing artifact or metadata files are never overwritten.
    """
    if output_dir is None:
        raise ValueError("An explicit output_dir is required.")

    if not isinstance(metadata, Mapping):
        raise TypeError("metadata must be a mapping.")

    missing = set(REQUIRED_METADATA_FIELDS) - set(metadata)
    if missing:
        raise ValueError(
            f"Metadata is missing required fields: {sorted(missing)!r}."
        )

    metadata_copy = copy.deepcopy(dict(metadata))

    if metadata_copy.get("frozen") is True:
        raise ValueError("save_champion cannot write frozen metadata.")

    if int(metadata_copy.get("random_state", -1)) != RANDOM_STATE:
        raise ValueError(
            f"Metadata random_state must equal {RANDOM_STATE}."
        )

    champion_metadata = metadata_copy.get("champion")
    if not isinstance(champion_metadata, dict):
        raise TypeError("metadata['champion'] must be a dictionary.")

    if champion_metadata.get("selection_rule") != MODEL_SELECTION_RULE:
        raise ValueError(
            "Metadata champion.selection_rule does not match D-03."
        )

    if len(metadata_copy.get("cv_comparison", [])) != len(MODEL_FAMILY_REGISTRY):
        raise ValueError(
            "Metadata cv_comparison must contain exactly three families."
        )

    if "test_metrics" in metadata_copy or "final_test_metrics" in metadata_copy:
        raise ValueError(
            "Phase 4 metadata must not contain official test metrics."
        )

    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    artifact_path = target_dir / MODEL_ARTIFACT_FILENAME
    metadata_path = target_dir / MODEL_METADATA_FILENAME

    if artifact_path.exists() or metadata_path.exists():
        raise FileExistsError(
            "Refusing to overwrite an existing artifact/metadata pair."
        )

    temporary_id = uuid.uuid4().hex
    temporary_artifact = target_dir / f".{MODEL_ARTIFACT_FILENAME}.{temporary_id}.tmp"
    temporary_metadata = target_dir / f".{MODEL_METADATA_FILENAME}.{temporary_id}.tmp"

    created_artifact = False
    created_metadata = False

    try:
        joblib.dump(champion_pipeline, temporary_artifact)
        artifact_hash = _sha256_file(temporary_artifact)

        metadata_copy["artifact_sha256"] = artifact_hash
        metadata_copy["frozen"] = False
        metadata_copy["frozen_at"] = None

        if not metadata_copy.get("created_at"):
            metadata_copy["created_at"] = (
                datetime.now(timezone.utc)
                .isoformat()
                .replace("+00:00", "Z")
            )

        serialized_metadata = json.dumps(
            metadata_copy,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ) + "\n"

        with temporary_metadata.open(
            "x",
            encoding="utf-8",
            newline="\n",
        ) as stream:
            stream.write(serialized_metadata)

        # Each replacement is atomic on the same filesystem. If the
        # second replacement fails, remove the newly created artifact
        # so an incomplete pair is not left behind.
        os.replace(temporary_artifact, artifact_path)
        created_artifact = True

        os.replace(temporary_metadata, metadata_path)
        created_metadata = True

    except Exception:
        if created_metadata and metadata_path.exists():
            metadata_path.unlink()

        if created_artifact and artifact_path.exists():
            artifact_path.unlink()

        raise

    finally:
        if temporary_artifact.exists():
            temporary_artifact.unlink()

        if temporary_metadata.exists():
            temporary_metadata.unlink()

    return {
        "artifact_path": artifact_path,
        "metadata_path": metadata_path,
        "artifact_sha256": artifact_hash,
    }