"""Shared positive-class score extraction for ReviewSense.

The guarded command in scripts/run_evaluation.py controls dataset access.
"""

from typing import Any

import numpy as np

from src.config import CLASSIFIER_PIPELINE_STEP, POSITIVE_LABEL


def positive_class_scores(pipeline: Any, X: Any) -> np.ndarray:
    """Return scores oriented toward the configured positive class.

    Supports either:
    - an ordinary fitted Pipeline with a classifier step; or
    - a fitted CalibratedClassifierCV wrapping the complete pipeline.

    For predict_proba estimators, the positive-class column is located
    by label lookup in classes_.

    For binary decision_function estimators, scikit-learn's raw scores
    point toward classes_[1]. Scores are negated when the positive label
    is classes_[0].

    This function never fits or modifies an estimator.
    """
    named_steps = getattr(pipeline, "named_steps", None)

    if named_steps is None:
        # CalibratedClassifierCV wrapping the complete Pipeline.
        classifier = pipeline
    else:
        try:
            classifier = named_steps[CLASSIFIER_PIPELINE_STEP]
        except (KeyError, TypeError) as exc:
            raise TypeError(
                "pipeline is missing the required classifier step "
                f"{CLASSIFIER_PIPELINE_STEP!r}."
            ) from exc

    classes = getattr(classifier, "classes_", None)
    if classes is None:
        raise ValueError(
            "The fitted classifier does not expose classes_."
        )

    class_values = np.asarray(classes)

    if class_values.ndim != 1 or class_values.size != 2:
        raise ValueError(
            "positive_class_scores requires exactly two fitted classes."
        )

    positive_indices = np.flatnonzero(class_values == POSITIVE_LABEL)

    if positive_indices.size != 1:
        raise ValueError(
            f"Positive label {POSITIVE_LABEL!r} must occur exactly once "
            f"in classifier.classes_; received {class_values.tolist()!r}."
        )

    positive_index = int(positive_indices[0])

    predict_proba = getattr(pipeline, "predict_proba", None)
    if callable(predict_proba):
        scores = np.asarray(predict_proba(X))

        if scores.ndim != 2 or scores.shape[1] != class_values.size:
            raise ValueError(
                "predict_proba must return a 2D array with one column "
                "per fitted class."
            )

        if not np.issubdtype(scores.dtype, np.number):
            raise ValueError("predict_proba returned non-numeric scores.")

        return scores[:, positive_index]

    decision_function = getattr(pipeline, "decision_function", None)
    if callable(decision_function):
        scores = np.asarray(decision_function(X))

        if scores.ndim != 1:
            raise ValueError(
                "Binary decision_function must return a one-dimensional "
                "score array."
            )

        if not np.issubdtype(scores.dtype, np.number):
            raise ValueError(
                "decision_function returned non-numeric scores."
            )

        if positive_index == 1:
            return scores

        return -scores

    raise TypeError(
        "The fitted classifier must expose predict_proba or "
        "decision_function."
    )


def evaluate_reviews(model, frame, training_reviews):
    """Compute evaluation results and descriptive exact training overlap."""
    import hashlib
    import pandas as pd
    from sklearn.metrics import (
        accuracy_score, confusion_matrix, precision_recall_fscore_support,
        roc_auc_score, roc_curve,
    )
    from src.preprocess import clean_text

    required = {"review", "label"}
    if not required.issubset(frame.columns) or frame.empty:
        raise ValueError("Evaluation requires review and label columns with rows.")
    labels = frame["label"].to_numpy()
    if set(labels) != {"positive", "negative"}:
        raise ValueError("Evaluation requires both configured sentiment classes.")
    texts = frame["review"].tolist()
    if not all(isinstance(text, str) and text.strip() for text in texts):
        raise ValueError("Evaluation review text must contain nonempty strings.")
    predictions = np.asarray(model.predict(texts))
    scores = positive_class_scores(model, texts)
    if predictions.shape != labels.shape or scores.shape != labels.shape:
        raise ValueError("Prediction/score shape differs from evaluation labels.")
    if not np.isfinite(scores).all():
        raise ValueError("Evaluation scores must be finite.")
    if not set(predictions).issubset({"positive", "negative"}):
        raise ValueError("Estimator returned unknown sentiment labels.")
    metrics = {"accuracy": float(accuracy_score(labels, predictions))}
    for average in ("binary", "macro"):
        positive_options = {"pos_label": POSITIVE_LABEL} if average == "binary" else {}
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, predictions, average=average, zero_division=0,
            **positive_options,
        )
        suffix = "positive" if average == "binary" else "macro"
        metrics.update({
            "precision_" + suffix: float(precision),
            "recall_" + suffix: float(recall),
            "f1_" + suffix: float(f1),
        })
    metrics["roc_auc"] = float(roc_auc_score(labels == POSITIVE_LABEL, scores))

    def text_hash(text):
        return hashlib.sha256(clean_text(text).encode("utf-8")).hexdigest()

    training_hashes = {text_hash(text) for text in training_reviews}
    result = frame.copy()
    result["prediction"] = predictions
    result["positive_score"] = scores
    result["correct"] = predictions == labels
    result["word_count"] = result["review"].str.split().str.len()
    result["length_bucket"] = pd.cut(
        result["word_count"], [0, 50, 200, 500, float("inf")],
        labels=["1-50", "51-200", "201-500", "501+"],
    )
    result["exact_training_overlap"] = [
        text_hash(text) in training_hashes for text in texts
    ]
    if "rating" not in result:
        result["rating"] = pd.NA
    fpr, tpr, _ = roc_curve(labels == POSITIVE_LABEL, scores)
    return {
        "metrics": metrics,
        "rows": result,
        "confusion_matrix": confusion_matrix(
            labels, predictions, labels=["negative", "positive"]
        ),
        "roc": (fpr, tpr),
        "exact_overlap_rows": int(result["exact_training_overlap"].sum()),
    }


def write_evaluation(result, directory, *, run_id, artifact_hash, scope):
    """Write a report, plots and error-analysis export into a staging directory."""
    from pathlib import Path
    from datetime import datetime, timezone
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(
        result["confusion_matrix"], display_labels=["negative", "positive"]
    ).plot(ax=ax, colorbar=False)
    fig.tight_layout()
    fig.savefig(directory / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(*result["roc"], label=f'AUC {result["metrics"]["roc_auc"]:.4f}')
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    ax.legend()
    fig.tight_layout()
    fig.savefig(directory / "roc_curve.png", dpi=150)
    plt.close(fig)
    result["rows"].to_csv(
        directory / "evaluation_outputs.csv.gz", index=False, compression="gzip",
    )
    lines = [
        "# ReviewSense evaluation", "", f"Scope — {scope}", "",
        f"Run ID — {run_id}", f"Verified model SHA-256 — {artifact_hash}",
        f"Generated UTC — {datetime.now(timezone.utc).isoformat()}",
        f'Evaluation rows — {len(result["rows"])}', "",
        "| Metric | Value |", "|---|---:|",
    ]
    lines.extend(f"| {key} | {value:.8f} |" for key, value in result["metrics"].items())
    lines.extend([
        "", "![Confusion matrix](confusion_matrix.png)",
        "", "![ROC curve](roc_curve.png)",
        "", "## Exact overlap diagnostic", "",
        f'Rows matching cleaned training text — {result["exact_overlap_rows"]}',
        "Overlap is descriptive. All evaluation rows contribute to the reported metrics.",
        "This diagnostic detects exact cleaned-text matches.",
        "", "## Error-analysis export", "",
        "evaluation_outputs.csv.gz contains review, label, prediction, positive score,",
        "correctness, length bucket, rating when supplied, and exact training overlap.",
        "Manual error categorization is pending review of the exported rows.", "",
        "## Target comparison", "",
    ])
    for column in ("length_bucket", "rating"):
        lines.extend(["", f"## Accuracy by {column}", "", "| Group | Rows | Accuracy |", "|---|---:|---:|"])
        for group, rows in result["rows"].groupby(column, observed=True):
            lines.append(f"| {group} | {len(rows)} | {rows['correct'].mean():.8f} |")
    lines.extend(["", "## Quality targets", ""])
    if scope == "primary" or scope == "authorized exception":
        for metric in ("accuracy", "f1_positive"):
            lines.append(f'D-06 {metric} target 0.85 — {"met" if result["metrics"][metric] >= 0.85 else "missed"}.')
        lines.append("The frozen model is retained regardless of test performance.")
    else:
        lines.append(
            "Rehearsal uses training data or fabricated fixtures. Its scores do not "
            "estimate held-out test performance. D-06 is reserved for the primary evaluation."
        )
    (directory / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
