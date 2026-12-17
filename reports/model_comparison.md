# ReviewSense — Phase 4 Model Comparison

**Run mode:** `normal`
**Training scope:** Authorized processed training cache; canonical R0.
**Created:** 2026-12-01T12:27:20Z
**Training rows:** 25000

> The family comparison below is uncalibrated. All metrics in each
> row come from that family's single `f1_positive`-selected
> configuration (`best_index_`). Calibrated LinearSVC, if selected,
> is finalized only after family selection.

**Consumed training-cache SHA-256:** `e54424bf0a32cce8a79735b7898331d102a172392b9afd37f0f7e5368f638656`

## Three-family comparison (uncalibrated)

| Family | Accuracy | Positive precision | Positive recall | Positive F1 | Macro precision | Macro recall | Macro F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MultinomialNB | 0.89112000 | 0.89564081 | 0.88544000 | 0.89050175 | 0.89118692 | 0.89112000 | 0.89111542 | 0.95699130 |
| LogisticRegression | 0.90596000 | 0.89876446 | 0.91504000 | 0.90681217 | 0.90612499 | 0.90596000 | 0.90595031 | 0.96732451 |
| LinearSVC | 0.90872000 | 0.90222740 | 0.91688000 | 0.90946909 | 0.90887531 | 0.90872000 | 0.90871113 | 0.96849360 |

## Champion

- **Family:** `LinearSVC`
- **Selection metric:** `f1_positive`
- **Selection rule:** mean CV f1_positive descending → mean CV roc_auc descending → pre-declared simplicity order MultinomialNB < LogisticRegression < LinearSVC → family name
- **Best parameters:** `{"classifier__C": 2, "tfidf__max_features": null, "tfidf__min_df": 2, "tfidf__ngram_range": [1, 2], "tfidf__sublinear_tf": true}`

## Finalization

- **Calibration:** `{"method": "sigmoid", "cv_n_splits": 5, "cv_shuffle": true, "cv_random_state": 42, "ensemble": true, "wrapped_pipeline_steps": ["cleaner", "tfidf", "classifier"], "fitted_calibration_pairs": 5, "full_data_refit": false}`
- **Scoring convention verified:** `True`
- **Artifact SHA-256:** `83abc9aa00cdac448b48728a4f29355bc788974dbd28308386982f68eca712f5`

## Fit accounting

| Count | Value |
|---|---:|
| configurations | 40 |
| cv_pipeline_fits | 200 |
| best_estimator_refits | 3 |
| calibration_pipeline_fits | 5 |
| sigmoid_calibration_map_fits | 5 |
| total_pipeline_fits | 208 |
| total_fitting_operations | 213 |

**Elapsed training/finalization/save time:** 3782.341 seconds

No official test-split content or ratings were loaded or evaluated.

<!-- REVIEWSENSE_RUN_RECORD_BEGIN
{
  "run_mode": "normal",
  "training_scope": "Authorized processed training cache; canonical R0.",
  "training_input_sha256": "e54424bf0a32cce8a79735b7898331d102a172392b9afd37f0f7e5368f638656",
  "train_rows": 25000,
  "cv_comparison": [
    {
      "family": "MultinomialNB",
      "best_index": 1,
      "best_params": {
        "classifier__alpha": 0.1,
        "tfidf__max_features": null,
        "tfidf__min_df": 2,
        "tfidf__ngram_range": [
          1,
          2
        ],
        "tfidf__sublinear_tf": true
      },
      "mean_cv_accuracy": 0.8911199999999999,
      "mean_cv_precision_positive": 0.8956408059187346,
      "mean_cv_recall_positive": 0.88544,
      "mean_cv_f1_positive": 0.8905017497015937,
      "mean_cv_precision_macro": 0.8911869220403549,
      "mean_cv_recall_macro": 0.8911199999999999,
      "mean_cv_f1_macro": 0.8911154207916206,
      "mean_cv_roc_auc": 0.956991296
    },
    {
      "family": "LogisticRegression",
      "best_index": 9,
      "best_params": {
        "classifier__C": 10,
        "tfidf__max_features": null,
        "tfidf__min_df": 2,
        "tfidf__ngram_range": [
          1,
          2
        ],
        "tfidf__sublinear_tf": true
      },
      "mean_cv_accuracy": 0.90596,
      "mean_cv_precision_positive": 0.8987644574808791,
      "mean_cv_recall_positive": 0.91504,
      "mean_cv_f1_positive": 0.9068121665209887,
      "mean_cv_precision_macro": 0.906124990524218,
      "mean_cv_recall_macro": 0.90596,
      "mean_cv_f1_macro": 0.9059503130186579,
      "mean_cv_roc_auc": 0.9673245119999999
    },
    {
      "family": "LinearSVC",
      "best_index": 13,
      "best_params": {
        "classifier__C": 2,
        "tfidf__max_features": null,
        "tfidf__min_df": 2,
        "tfidf__ngram_range": [
          1,
          2
        ],
        "tfidf__sublinear_tf": true
      },
      "mean_cv_accuracy": 0.9087200000000001,
      "mean_cv_precision_positive": 0.9022273994307364,
      "mean_cv_recall_positive": 0.9168799999999999,
      "mean_cv_f1_positive": 0.9094690910539273,
      "mean_cv_precision_macro": 0.9088753058107688,
      "mean_cv_recall_macro": 0.9087200000000001,
      "mean_cv_f1_macro": 0.9087111315057997,
      "mean_cv_roc_auc": 0.9684936000000001
    }
  ],
  "champion": {
    "family": "LinearSVC",
    "best_params": {
      "classifier__C": 2,
      "tfidf__max_features": null,
      "tfidf__min_df": 2,
      "tfidf__ngram_range": [
        1,
        2
      ],
      "tfidf__sublinear_tf": true
    },
    "selection_metric": "f1_positive",
    "selection_rule": "mean CV f1_positive descending → mean CV roc_auc descending → pre-declared simplicity order MultinomialNB < LogisticRegression < LinearSVC → family name"
  },
  "calibration": {
    "method": "sigmoid",
    "cv_n_splits": 5,
    "cv_shuffle": true,
    "cv_random_state": 42,
    "ensemble": true,
    "wrapped_pipeline_steps": [
      "cleaner",
      "tfidf",
      "classifier"
    ],
    "fitted_calibration_pairs": 5,
    "full_data_refit": false
  },
  "scoring_convention": {
    "positive_label": "positive",
    "selection_estimator": {
      "classes": [
        "negative",
        "positive"
      ],
      "positive_class_index": 1,
      "score_method": "decision_function",
      "score_count": 32
    },
    "final_champion_estimator": {
      "classes": [
        "negative",
        "positive"
      ],
      "positive_class_index": 1,
      "score_method": "predict_proba",
      "score_count": 32
    },
    "helper": "src.evaluate.positive_class_scores",
    "verified": true,
    "verification_sample_size": 32
  },
  "data_fingerprint": {
    "train_rows": 25000,
    "test_rows_expected": 25000
  },
  "artifact_sha256": "83abc9aa00cdac448b48728a4f29355bc788974dbd28308386982f68eca712f5",
  "fit_accounting": {
    "configurations": 40,
    "cv_pipeline_fits": 200,
    "best_estimator_refits": 3,
    "calibration_pipeline_fits": 5,
    "sigmoid_calibration_map_fits": 5,
    "total_pipeline_fits": 208,
    "total_fitting_operations": 213
  },
  "elapsed_seconds": 3782.340794,
  "created_at": "2026-12-01T12:27:20Z"
}
REVIEWSENSE_RUN_RECORD_END -->

---

# NFR-01 Reproducibility Appendix

- **R0 input SHA-256:** `e54424bf0a32cce8a79735b7898331d102a172392b9afd37f0f7e5368f638656`
- **R1 input SHA-256:** `e54424bf0a32cce8a79735b7898331d102a172392b9afd37f0f7e5368f638656`
- **Input digest match:** PASS
- **CV metrics and selected configurations:** exact JSON equality PASS
- **Champion and selection rule:** exact JSON equality PASS
- **R1 artifact SHA-256:** `83abc9aa00cdac448b48728a4f29355bc788974dbd28308386982f68eca712f5`
- **R1 elapsed seconds:** 3929.718

R1 is a complete second canonical training run on the same
authorized training input. A fixture-based routing test or smoke
run is not a substitute for this NFR-01 evidence.
