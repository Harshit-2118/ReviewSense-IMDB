# ReviewSense evaluation

Scope — authorized exception

Run ID — 2da4a8ee42144dc8b3648ed48f864cb8
Verified model SHA-256 — 83abc9aa00cdac448b48728a4f29355bc788974dbd28308386982f68eca712f5
Generated UTC — 2026-12-02T02:15:27.147387+00:00
Evaluation rows — 25000

| Metric | Value |
|---|---:|
| accuracy | 0.90552000 |
| precision_positive | 0.91044534 |
| recall_positive | 0.89952000 |
| f1_positive | 0.90494970 |
| precision_macro | 0.90557840 |
| recall_macro | 0.90552000 |
| f1_macro | 0.90551660 |
| roc_auc | 0.96699798 |

![Confusion matrix](figures/2da4a8ee42144dc8b3648ed48f864cb8/confusion_matrix.png)

![ROC curve](figures/2da4a8ee42144dc8b3648ed48f864cb8/roc_curve.png)

## Exact overlap diagnostic

Rows matching cleaned training text — 123
Overlap is descriptive. All evaluation rows contribute to the reported metrics.
This diagnostic detects exact cleaned-text matches.

## Error-analysis export

evaluation_outputs.csv.gz contains review, label, prediction, positive score,
correctness, length bucket, rating when supplied, and exact training overlap.
Manual error categorization is pending review of the exported rows.

## Target comparison


## Accuracy by length_bucket

| Group | Rows | Accuracy |
|---|---:|---:|
| 1-50 | 657 | 0.92085236 |
| 51-200 | 14265 | 0.90704522 |
| 201-500 | 8193 | 0.90223361 |
| 501+ | 1885 | 0.90291777 |

## Accuracy by rating

| Group | Rows | Accuracy |
|---|---:|---:|
| 1 | 5022 | 0.95778574 |
| 2 | 2302 | 0.94135534 |
| 3 | 2541 | 0.89649744 |
| 4 | 2635 | 0.81176471 |
| 7 | 2307 | 0.79930646 |
| 8 | 2850 | 0.89789474 |
| 9 | 2344 | 0.92150171 |
| 10 | 4999 | 0.93638728 |

## Quality targets

D-06 accuracy target 0.85 — met.
D-06 f1_positive target 0.85 — met.
The frozen model is retained regardless of test performance.
