"""Phase 4 unit tests for model construction, selection, calibration and saving."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import ParameterGrid
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src import config, train


@pytest.fixture
def training_data():
    positive = [
        "excellent wonderful uplifting story with lovely performances and great acting",
        "brilliant enjoyable positive film with excellent characters and a beautiful plot",
        "fantastic movie with a positive story and wonderful cast",
    ]
    negative = [
        "awful terrible dull story with poor performances and bad acting",
        "boring unpleasant negative film with terrible characters and a weak plot",
        "horrible movie with a negative story and awful cast",
    ]
    X, y = [], []
    for index in range(15):
        X.append(positive[index % len(positive)] + " sharedreview")
        y.append(config.POSITIVE_LABEL)
    for index in range(15):
        X.append(negative[index % len(negative)] + " sharedreview")
        y.append(config.NEGATIVE_LABEL)
    return np.asarray(X, dtype=str), np.asarray(y, dtype=str)


def family_grid(family):
    grid = {
        "tfidf__ngram_range": [(1, 1)],
        "tfidf__min_df": [1],
        "tfidf__sublinear_tf": [True],
        "tfidf__max_features": [None],
    }
    classifier_key = {
        "MultinomialNB": "classifier__alpha",
        "LogisticRegression": "classifier__C",
        "LinearSVC": "classifier__C",
    }[family]
    classifier_value = {
        "MultinomialNB": 0.5,
        "LogisticRegression": 1.0,
        "LinearSVC": 0.5,
    }[family]
    grid[classifier_key] = [classifier_value]
    return grid


def best_params(family):
    params = {
        "tfidf__ngram_range": (1, 1),
        "tfidf__min_df": 1,
        "tfidf__sublinear_tf": True,
        "tfidf__max_features": None,
    }
    params["classifier__alpha" if family == "MultinomialNB" else "classifier__C"] = {
        "MultinomialNB": 0.5,
        "LogisticRegression": 1.0,
        "LinearSVC": 0.5,
    }[family]
    return params


def comparison_fixture(winner, fitted_pipeline, best_params):
    rows = []
    for family in config.MODEL_FAMILY_REGISTRY:
        is_winner = family == winner
        rows.append({
            "family": family,
            "best_index": 0,
            "best_params": dict(best_params) if is_winner else {},
            "mean_cv_f1_positive": 0.95 if is_winner else 0.50,
            "mean_cv_roc_auc": 0.95 if is_winner else 0.50,
        })
    searches = {
        family: SimpleNamespace(
            best_estimator_=(fitted_pipeline if family == winner else None),
            best_params_=(dict(best_params) if family == winner else {}),
        )
        for family in config.MODEL_FAMILY_REGISTRY
    }
    return {
        "searches": searches,
        "comparison_rows": rows,
        "champion_family": winner,
        "champion_search": searches[winner],
        "selection_metric": config.MODEL_SELECTION_METRIC,
        "selection_rule": config.MODEL_SELECTION_RULE,
    }


def metadata_fixture():
    rows = [
        {"family": family, "mean_cv_f1_positive": 0.5, "mean_cv_roc_auc": 0.5}
        for family in config.MODEL_FAMILY_REGISTRY
    ]
    return {
        "model_name": "multinomialnb",
        "pipeline_steps": ["cleaner", "tfidf", "classifier"],
        "explanation_strategy": "log_prob_ratio",
        "params": {"tfidf": {}, "clf": {}},
        "cv_comparison": rows,
        "champion": {
            "family": "MultinomialNB",
            "best_params": {},
            "selection_metric": config.MODEL_SELECTION_METRIC,
            "selection_rule": config.MODEL_SELECTION_RULE,
        },
        "scoring_convention": {"verified": True},
        "calibration": None,
        "random_state": config.RANDOM_STATE,
        "package_versions": {"scikit-learn": "fixture"},
        "data_fingerprint": {"train_rows": 30, "test_rows_expected": 0},
    }


def test_training_input_validation_accepts_string_labels(training_data):
    X, y = training_data
    X_out, y_out = train._validate_training_inputs(X, y)
    assert X_out.dtype.kind in "US"
    assert y_out.dtype.kind in "US"
    assert set(y_out.tolist()) == {config.NEGATIVE_LABEL, config.POSITIVE_LABEL}


def test_training_input_validation_rejects_dataframe_features(training_data):
    X, y = training_data
    frame = pd.DataFrame({"review": X, "rating": [10] * len(X), "file": ["poison"] * len(X)})
    with pytest.raises(TypeError, match="DataFrames with metadata columns are not accepted"):
        train._validate_training_inputs(frame, y)


def test_training_input_validation_rejects_invalid_dimension(training_data):
    X, y = training_data
    with pytest.raises(ValueError, match="X must be one-dimensional"):
        train._validate_training_inputs(X.reshape(-1, 1), y)


def test_training_input_validation_requires_both_classes(training_data):
    X, y = training_data
    with pytest.raises(ValueError, match="exactly the configured classes"):
        train._validate_training_inputs(X, np.asarray([config.POSITIVE_LABEL] * len(y)))


def test_training_input_validation_requires_enough_rows_per_class():
    X = np.asarray(["good"] * 4 + ["bad"] * 4)
    y = np.asarray([config.POSITIVE_LABEL] * 4 + [config.NEGATIVE_LABEL] * 4)
    with pytest.raises(ValueError, match="at least 5 rows"):
        train._validate_training_inputs(X, y)


def test_pipeline_has_cleaner_tfidf_classifier_order():
    pipeline = train.build_pipeline("MultinomialNB")
    assert isinstance(pipeline, Pipeline)
    assert list(pipeline.named_steps) == ["cleaner", "tfidf", "classifier"]


def test_linear_svc_has_explicit_estimator_random_state():
    pipeline = train.build_pipeline("LinearSVC")
    classifier = pipeline.named_steps["classifier"]
    assert isinstance(classifier, LinearSVC)
    assert classifier.random_state == config.LINEAR_SVC_RANDOM_STATE
    assert classifier.random_state == config.RANDOM_STATE


def test_unknown_family_is_rejected():
    with pytest.raises(ValueError, match="Unsupported model family"):
        train.build_pipeline("UnknownFamily")


def test_locked_grids_contain_forty_configurations():
    counts = {
        family: len(ParameterGrid(train._default_param_grid(family)))
        for family in config.MODEL_FAMILY_REGISTRY
    }
    assert counts == {"MultinomialNB": 12, "LogisticRegression": 12, "LinearSVC": 16}
    assert sum(counts.values()) == 40


def test_grid_search_scores_string_labels_and_refits_on_positive_f1(training_data):
    X, y = training_data
    search = train.run_grid_search(X, y, "MultinomialNB", family_grid("MultinomialNB"))

    assert search.refit == "f1_positive"
    assert search.cv.n_splits == config.CV_N_SPLITS
    assert search.cv.shuffle is True
    assert search.cv.random_state == config.CV_RANDOM_STATE
    for metric in train.COMPARISON_METRICS:
        assert f"mean_test_{metric}" in search.cv_results_
    assert search.best_estimator_ is not None
    assert search.best_score_ == pytest.approx(search.cv_results_["mean_test_f1_positive"][search.best_index_])


def test_grid_search_rejects_invalid_pipeline_parameter(training_data):
    X, y = training_data
    with pytest.raises(ValueError, match="Invalid pipeline parameter keys"):
        train.run_grid_search(X, y, "MultinomialNB", {"not_a_parameter": [1]})


def test_comparison_row_uses_one_best_index_for_all_metrics(training_data):
    X, y = training_data
    search = train.run_grid_search(X, y, "MultinomialNB", family_grid("MultinomialNB"))
    row = train._comparison_row("MultinomialNB", search)
    index = search.best_index_
    for metric in train.COMPARISON_METRICS:
        assert row[f"mean_cv_{metric}"] == pytest.approx(search.cv_results_[f"mean_test_{metric}"][index])


def test_deterministic_selection_is_independent_of_row_order():
    rows = [
        {"family": "LinearSVC", "mean_cv_f1_positive": 0.90, "mean_cv_roc_auc": 0.90},
        {"family": "LogisticRegression", "mean_cv_f1_positive": 0.90, "mean_cv_roc_auc": 0.90},
        {"family": "MultinomialNB", "mean_cv_f1_positive": 0.90, "mean_cv_roc_auc": 0.90},
    ]
    assert train.select_champion(rows) == "MultinomialNB"
    assert train.select_champion(list(reversed(rows))) == "MultinomialNB"


def test_roc_auc_is_the_second_tie_break_before_simplicity():
    rows = [
        {"family": "MultinomialNB", "mean_cv_f1_positive": 0.90, "mean_cv_roc_auc": 0.91},
        {"family": "LogisticRegression", "mean_cv_f1_positive": 0.90, "mean_cv_roc_auc": 0.95},
        {"family": "LinearSVC", "mean_cv_f1_positive": 0.89, "mean_cv_roc_auc": 0.99},
    ]
    assert train.select_champion(rows) == "LogisticRegression"


def test_selection_rejects_missing_or_duplicate_family_rows():
    row = {"family": "MultinomialNB", "mean_cv_f1_positive": 0.5, "mean_cv_roc_auc": 0.5}
    with pytest.raises(ValueError, match="exactly three family rows"):
        train.select_champion([row])
    with pytest.raises(ValueError, match="Duplicate model family"):
        train.select_champion([row, dict(row), {"family": "LinearSVC", "mean_cv_f1_positive": 0.5, "mean_cv_roc_auc": 0.5}])


def test_finalize_non_svc_winner_does_not_calibrate(training_data):
    X, y = training_data
    pipeline = train.build_pipeline("MultinomialNB")
    params = best_params("MultinomialNB")
    pipeline.set_params(**params)
    pipeline.fit(X, y)
    comparison = comparison_fixture("MultinomialNB", pipeline, params)

    finalized = train.finalize_champion(comparison, X, y)

    assert finalized["family"] == "MultinomialNB"
    assert finalized["pipeline"] is pipeline
    assert finalized["calibration"] is None
    assert finalized["scoring_convention"]["verified"] is True


def test_finalize_linear_svc_calibrates_complete_pipeline_in_all_five_folds(training_data):
    X, y = training_data
    params = {
        "tfidf__ngram_range": (1, 1),
        "tfidf__min_df": 1,
        "tfidf__sublinear_tf": True,
        "tfidf__max_features": None,
        "classifier__C": 0.5,
    }
    pipeline = train.build_pipeline("LinearSVC")
    pipeline.set_params(**params)
    pipeline.fit(X, y)
    comparison = comparison_fixture("LinearSVC", pipeline, params)

    finalized = train.finalize_champion(comparison, X, y)

    champion = finalized["pipeline"]
    assert isinstance(champion, CalibratedClassifierCV)
    assert finalized["calibration"]["fitted_calibration_pairs"] == 5
    assert finalized["calibration"]["full_data_refit"] is False
    assert len(champion.calibrated_classifiers_) == config.CALIBRATION_CV_N_SPLITS

    for fitted_pair in champion.calibrated_classifiers_:
        fitted_pipeline = fitted_pair.estimator
        assert isinstance(fitted_pipeline, Pipeline)
        assert list(fitted_pipeline.named_steps) == ["cleaner", "tfidf", "classifier"]
        classifier = fitted_pipeline.named_steps["classifier"]
        assert isinstance(classifier, LinearSVC)
        assert classifier.random_state == config.LINEAR_SVC_RANDOM_STATE


def test_finalize_rejects_declared_champion_that_disagrees_with_rule(training_data):
    X, y = training_data
    pipeline = train.build_pipeline("MultinomialNB")
    params = best_params("MultinomialNB")
    pipeline.set_params(**params)
    pipeline.fit(X, y)
    comparison = comparison_fixture("MultinomialNB", pipeline, params)
    comparison["champion_family"] = "LinearSVC"
    with pytest.raises(ValueError, match="Declared champion does not match"):
        train.finalize_champion(comparison, X, y)


def test_save_champion_writes_hash_matched_unfrozen_pair(training_data, tmp_path):
    X, y = training_data
    pipeline = train.build_pipeline("MultinomialNB")
    pipeline.set_params(**best_params("MultinomialNB"))
    pipeline.fit(X, y)

    saved = train.save_champion(pipeline, metadata_fixture(), tmp_path / "pair")

    import json
    metadata = json.loads(saved["metadata_path"].read_text(encoding="utf-8"))
    actual_hash = train._sha256_file(saved["artifact_path"])
    assert actual_hash == saved["artifact_sha256"] == metadata["artifact_sha256"]
    assert metadata["frozen"] is False
    assert metadata["frozen_at"] is None
    assert not list((tmp_path / "pair").glob(".*.tmp"))


def test_save_champion_refuses_to_overwrite_existing_pair(training_data, tmp_path):
    X, y = training_data
    pipeline = train.build_pipeline("MultinomialNB")
    pipeline.set_params(**best_params("MultinomialNB"))
    pipeline.fit(X, y)
    output_dir = tmp_path / "existing"
    train.save_champion(pipeline, metadata_fixture(), output_dir)

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        train.save_champion(pipeline, metadata_fixture(), output_dir)


def test_save_champion_rejects_official_test_metrics_before_writing(training_data, tmp_path):
    X, y = training_data
    pipeline = train.build_pipeline("MultinomialNB")
    pipeline.set_params(**best_params("MultinomialNB"))
    pipeline.fit(X, y)
    metadata = metadata_fixture()
    metadata["test_metrics"] = {"accuracy": 1.0}
    output_dir = tmp_path / "must_not_exist"

    with pytest.raises(ValueError, match="must not contain official test metrics"):
        train.save_champion(pipeline, metadata, output_dir)
    assert not output_dir.exists()


def test_save_champion_rejects_wrong_selection_rule(training_data, tmp_path):
    X, y = training_data
    pipeline = train.build_pipeline("MultinomialNB")
    pipeline.set_params(**best_params("MultinomialNB"))
    pipeline.fit(X, y)
    metadata = metadata_fixture()
    metadata["champion"]["selection_rule"] = "not-the-approved-rule"

    with pytest.raises(ValueError, match="does not match D-03"):
        train.save_champion(pipeline, metadata, tmp_path / "bad_rule")
