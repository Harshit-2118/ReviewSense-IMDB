# ReviewSense error-analysis review

Completed evaluation run 2da4a8ee42144dc8b3648ed48f864cb8.
Reviewed on 2026-12-02 using saved evaluation outputs.

## Evaluation history

The first approved primary attempt was interrupted by PowerShell handling of a nonfatal warning.
Its started record is preserved. Explicit user approval authorized one retry after stale-lock recovery.
The retry completed with trigger=exception and produced the first completed evaluation report.
The history contains two started attempts, one recovery record and one completed evaluation.
The current evaluation gate is disabled. The model remains frozen.

## Overall results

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

Both D-06 targets are met. Accuracy and positive-class F1 exceed 0.85.
All 25,000 official test reviews contribute to these results.
Correct predictions total 22,638 and misclassifications total 2,362.
Positive reviews misclassified as negative total 1,256.
Negative reviews misclassified as positive total 1,106.

## Descriptive patterns

Accuracy is lowest near the binary rating boundary.
Rating 4 reviews have accuracy 0.811765 and rating 7 reviews have accuracy 0.799306.
Rating 1 reviews have accuracy 0.957786 and rating 10 reviews have accuracy 0.936387.
These are observed group differences within the evaluation data.

Accuracy by length ranges from 0.902234 to 0.920852.
The 1–50 word group contains 657 reviews and has the highest observed accuracy.
The limited size and composition of this group should inform interpretation.

There are 123 exact cleaned-text matches with training reviews, or 0.492% of the test rows.
All 123 are correctly classified. The remaining 24,877 rows have accuracy 0.905053.
The primary metrics retain every row. This is an exact lexical overlap diagnostic.

## Qualitative review

Eighteen selected errors were reviewed using their exported text.
The sample includes high-confidence errors, short reviews and reviews with mixed-language cues.
Mixed sentiment, target attribution and idiomatic or negated phrasing appear in selected cases.
Several texts appear inconsistent with their source numeric ratings.
Possible sarcasm and label noise remain interpretations of this small sample.
The sample does not establish the prevalence or cause of each category across all errors.

| Review file | Category | Observation |
|---|---|---|
| pos/8134_7.txt | mixed sentiment | The review praises familiar comedy while strongly criticizing its premise and ending. |
| pos/11410_7.txt | rating-text disagreement | The text recommends skipping the film while retaining a positive numeric rating. |
| pos/2795_7.txt | mixed sentiment | Technical praise accompanies extensive criticism of the story, performances and ending. |
| pos/5387_8.txt | target attribution | Hostile language addresses other viewers while the reviewed show receives explicit approval. |
| neg/6170_4.txt | target attribution | Praise for performers and related films dominates the reviewed excerpt despite its negative source rating. |
| neg/12130_1.txt | rating-text disagreement | The text contains strong praise and a high stated score despite the filename's negative rating. |
| neg/3486_1.txt | rating-text disagreement | The text repeatedly praises the film while the source rating places it in the negative class. |
| neg/4201_1.txt | rating-text disagreement | The review praises the action and filmmaking despite its negative source rating. |
| neg/6637_1.txt | possible sarcasm / uncertain label | A very short review uses exaggerated praise that conflicts with its negative rating. Intent is ambiguous. |
| neg/12253_3.txt | very short / mixed sentiment | A short review moves from an average first impression to enjoyment while retaining a negative rating. |
| neg/240_4.txt | very short / mixed sentiment | Enjoyment of a silly film coexists with an unfavorable quality judgment. |
| neg/2815_4.txt | negation / rating-text disagreement | Negation rejects a criticism of the characters and the rest of the text is positive despite the source rating. |
| pos/10923_7.txt | negation / plot language | Repeated negative or doubtful wording describes the narrative alongside an emotional response. |
| pos/5259_7.txt | mixed sentiment | A favorable overall rating accompanies detailed criticism followed by a substantial positive section. |
| neg/7017_2.txt | target attribution | Praise centers on the original film and stage performers while criticism concerns the reviewed screen performance. |
| neg/5532_4.txt | mixed sentiment | Praise for actors and one segment appears alongside an ultimately negative recommendation. |
| pos/3648_10.txt | plot language | Negative-sounding descriptions of cartoon action accompany clear appreciation of the comedy. |
| pos/6231_9.txt | negation / idiomatic praise | The reviewer enjoys genre excess and expresses approval using language about poor quality. |

## Artifacts

The executed notebooks/03_error_analysis.ipynb analyzes only the saved export.
It verifies the export hash and history, recalculates summary metrics, plots group accuracies,
and displays selected errors and the manual-review table.
An audit hook blocks raw dataset, processed training-cache and model-binary reads inside the notebook.
The report generated by the evaluation command is preserved as the original automatic output.

## Model integrity

Frozen champion SHA-256 83abc9aa00cdac448b48728a4f29355bc788974dbd28308386982f68eca712f5.
The model artifact and metadata match the frozen checkpoint. No model was refitted or tuned.
Gate G2 sign-off remains pending review of the completed evidence.
