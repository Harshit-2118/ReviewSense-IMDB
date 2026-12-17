"""Phase 4 tests for positive-class score direction (C-35)."""

from types import SimpleNamespace

import numpy as np
import pytest

from src.evaluate import positive_class_scores


class ProbaEstimator:
    def __init__(self, classes, probabilities):
        self.classes_ = np.asarray(classes)
        self._probabilities = np.asarray(probabilities, dtype=float)

    def predict_proba(self, X):
        assert len(X) == len(self._probabilities)
        return self._probabilities


class DecisionEstimator:
    def __init__(self, classes, scores):
        self.classes_ = np.asarray(classes)
        self._scores = np.asarray(scores, dtype=float)

    def decision_function(self, X):
        assert len(X) == len(self._scores)
        return self._scores


def test_predict_proba_uses_positive_label_lookup_not_fixed_column():
    estimator = ProbaEstimator(
        classes=["positive", "negative"],
        probabilities=[[0.91, 0.09], [0.20, 0.80]],
    )

    scores = positive_class_scores(estimator, ["a", "b"])

    np.testing.assert_allclose(scores, [0.91, 0.20])


def test_decision_function_is_flipped_when_positive_is_classes_zero():
    estimator = DecisionEstimator(
        classes=["positive", "negative"],
        scores=[2.5, -1.25, 0.0],
    )

    scores = positive_class_scores(estimator, ["a", "b", "c"])

    np.testing.assert_allclose(scores, [-2.5, 1.25, -0.0])


def test_decision_function_is_unchanged_when_positive_is_classes_one():
    estimator = DecisionEstimator(
        classes=["negative", "positive"],
        scores=[-2.5, 1.25],
    )

    scores = positive_class_scores(estimator, ["a", "b"])

    np.testing.assert_allclose(scores, [-2.5, 1.25])


def test_pipeline_style_estimator_uses_classifier_step_classes():
    classifier = SimpleNamespace(classes_=np.asarray(["negative", "positive"]))

    class PipelineStub:
        def __init__(self, classifier_step):
            self.named_steps = {"classifier": classifier_step}

        @staticmethod
        def predict_proba(X):
            return np.asarray([[0.15, 0.85], [0.70, 0.30]])

    scores = positive_class_scores(PipelineStub(classifier), ["a", "b"])

    np.testing.assert_allclose(scores, [0.85, 0.30])


def test_calibrated_wrapper_style_estimator_uses_wrapper_classes():
    estimator = ProbaEstimator(
        classes=["negative", "positive"],
        probabilities=[[0.35, 0.65], [0.95, 0.05]],
    )

    scores = positive_class_scores(estimator, ["a", "b"])

    np.testing.assert_allclose(scores, [0.65, 0.05])


def test_missing_classes_raises_value_error():
    estimator = SimpleNamespace(predict_proba=lambda X: np.ones((len(X), 2)))

    with pytest.raises(ValueError, match="does not expose classes_"):
        positive_class_scores(estimator, ["a"])


def test_non_binary_classes_raises_value_error():
    estimator = ProbaEstimator(
        classes=["negative", "neutral", "positive"],
        probabilities=[[0.2, 0.3, 0.5]],
    )

    with pytest.raises(ValueError, match="exactly two fitted classes"):
        positive_class_scores(estimator, ["a"])


def test_missing_positive_class_raises_value_error():
    estimator = ProbaEstimator(
        classes=["negative", "neutral"],
        probabilities=[[0.2, 0.8]],
    )

    with pytest.raises(ValueError, match="must occur exactly once"):
        positive_class_scores(estimator, ["a"])


def test_invalid_predict_proba_shape_raises_value_error():
    estimator = ProbaEstimator(
        classes=["negative", "positive"],
        probabilities=[[0.2, 0.3, 0.5]],
    )

    with pytest.raises(ValueError, match="one column per fitted class"):
        positive_class_scores(estimator, ["a"])


def test_invalid_decision_function_shape_raises_value_error():
    estimator = SimpleNamespace(
        classes_=np.asarray(["negative", "positive"]),
        decision_function=lambda X: np.asarray([[0.1, 0.9]]),
    )

    with pytest.raises(ValueError, match="one-dimensional"):
        positive_class_scores(estimator, ["a"])


def test_estimator_without_supported_score_method_raises_type_error():
    estimator = SimpleNamespace(classes_=np.asarray(["negative", "positive"]))

    with pytest.raises(TypeError, match="must expose predict_proba or decision_function"):
        positive_class_scores(estimator, ["a"])


def test_pipeline_missing_classifier_step_raises_type_error():
    class BrokenPipeline:
        named_steps = {}

    with pytest.raises(TypeError, match="missing the required classifier step"):
        positive_class_scores(BrokenPipeline(), ["a"])
