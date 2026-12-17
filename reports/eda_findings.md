# ReviewSense Phase 3 — EDA Findings Report

Generated: 2026-11-25T20:30:54.350654

- Training row count: 25,000
- Positive reviews: 12,500
- Negative reviews: 12,500
- Training cache SHA-256: e54424bf0a32cce8a79735b7898331d102a172392b9afd37f0f7e5368f638656
- Python: 3.11.9 on Windows-10-10.0.26200-SP0
- Libraries: pandas 2.2.3, NumPy 1.26.4, scikit-learn 1.5.2, matplotlib 3.9.2 (backend Agg), NLTK 3.9.1
- Word counting (approved plan §5.2): raw view = whitespace split of the original review; cleaned view = `[a-z']+` tokens of the production-cleaned text. Top-k = 20.
- Duplicate audit: 5-word shingles, MinHash 128 permutations, LSH 16 bands × 8 rows, exact Jaccard ≥ 0.8, seed 42
- Stopwords available: True

## 1. Class Balance

| label | count | proportion |
| --- | --- | --- |
| negative | 12500 | 0.5 |
| positive | 12500 | 0.5 |

Class counts match the approved expected counts in configuration (12,500 positive / 12,500 negative).

![Class balance](figures/fig_01_class_balance.png)

## 2. Review Length

Word counting (approved plan §5.2): the raw view is a whitespace split of the original review; the cleaned view is the `[a-z']+` token count of the production-cleaned text. Character counting is `str.len()`. All statistics below are computed from the actual per-review values.

### Negative (n=12,500)

| Metric | mean | median | std | min | p5 | p25 | p75 | p95 | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| word_count_raw | 230.868 | 174 | 166.663 | 10 | 69 | 128 | 278 | 575 | 1,522 |
| word_count_clean | 229.284 | 173 | 165.449 | 10 | 69 | 127 | 276 | 574.05 | 1,509 |
| char_count_raw | 1,302.979 | 976.5 | 957.068 | 52 | 379 | 709 | 1,568 | 3,282 | 8,969 |
| char_count_clean | 1,277.633 | 958 | 937.903 | 52 | 376 | 698 | 1,534.25 | 3,216.05 | 8,681 |

### Positive (n=12,500)

| Metric | mean | median | std | min | p5 | p25 | p75 | p95 | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| word_count_raw | 236.707 | 174 | 180.486 | 12 | 60 | 125 | 291 | 619.05 | 2,470 |
| word_count_clean | 235.403 | 173 | 179.428 | 12 | 60 | 125 | 289 | 617.05 | 2,455 |
| char_count_raw | 1,347.16 | 982 | 1,046.747 | 70 | 337 | 695 | 1,651 | 3,564 | 13,704 |
| char_count_clean | 1,323.492 | 967 | 1,028.43 | 70 | 333 | 687 | 1,622 | 3,502.3 | 13,584 |

*Conventions:* std is the sample standard deviation (ddof=1); `n/a` marks the undefined standard deviation of a class with fewer than two reviews. Percentiles use linear interpolation (NumPy/pandas default).

- Negative (n=12,500): mean 229.3 / median 173 cleaned words; mean 1278 / median 958 cleaned characters.
- Positive (n=12,500): mean 235.4 / median 173 cleaned words; mean 1323 / median 967 cleaned characters.

*Observation:* the word-count and character-count distributions are reported as two separate figures below; the box plot shows the cleaned word-count spread per class.

![Cleaned word-count distribution](figures/fig_02_length_words_hist.png)

![Cleaned character-count distribution](figures/fig_03_length_chars_hist.png)

![Cleaned word-count box plot](figures/fig_04_length_box.png)

## 3. Frequent Terms

Raw and stopword-filtered views are computed as separate analyses. Each figure shows both classes side by side.

### Negative top unigrams (raw)

| term | count | subset | n |
| --- | --- | --- | --- |
| the | 163085 | negative | 1 |
| a | 79360 | negative | 1 |
| and | 74372 | negative | 1 |
| of | 68996 | negative | 1 |
| to | 68962 | negative | 1 |
| is | 50068 | negative | 1 |
| in | 43734 | negative | 1 |
| this | 40879 | negative | 1 |
| i | 40829 | negative | 1 |
| it | 39699 | negative | 1 |

### Negative top bigrams (raw)

| term | count | subset | n |
| --- | --- | --- | --- |
| of the | 17859 | negative | 2 |
| in the | 12255 | negative | 2 |
| this movie | 8928 | negative | 2 |
| to be | 6814 | negative | 2 |
| the movie | 6486 | negative | 2 |
| and the | 6055 | negative | 2 |
| the film | 5900 | negative | 2 |
| to the | 5443 | negative | 2 |
| this film | 5440 | negative | 2 |
| is a | 5147 | negative | 2 |

### Positive top unigrams (raw)

| term | count | subset | n |
| --- | --- | --- | --- |
| the | 172995 | positive | 1 |
| and | 89728 | positive | 1 |
| a | 83710 | positive | 1 |
| of | 76843 | positive | 1 |
| to | 66730 | positive | 1 |
| is | 57232 | positive | 1 |
| in | 50191 | positive | 1 |
| it | 39404 | positive | 1 |
| i | 36315 | positive | 1 |
| this | 35056 | positive | 1 |

### Positive top bigrams (raw)

| term | count | subset | n |
| --- | --- | --- | --- |
| of the | 21299 | positive | 2 |
| in the | 13055 | positive | 2 |
| is a | 7980 | positive | 2 |
| and the | 7259 | positive | 2 |
| the film | 6800 | positive | 2 |
| this movie | 6690 | positive | 2 |
| to the | 6558 | positive | 2 |
| it is | 5939 | positive | 2 |
| this film | 5372 | positive | 2 |
| this is | 5195 | positive | 2 |

![Top unigrams, raw, both classes](figures/fig_05_top_unigrams.png)

![Top bigrams, raw, both classes](figures/fig_07_top_bigrams.png)

### Negative top unigrams (stopword-filtered)

| term | count | subset | n |
| --- | --- | --- | --- |
| movie | 24699 | negative | 1 |
| film | 18725 | negative | 1 |
| one | 13019 | negative | 1 |
| like | 11235 | negative | 1 |
| even | 7684 | negative | 1 |
| good | 7393 | negative | 1 |
| bad | 7367 | negative | 1 |
| would | 6902 | negative | 1 |
| really | 6261 | negative | 1 |
| time | 6193 | negative | 1 |

### Negative top bigrams (stopword-filtered)

| term | count | subset | n |
| --- | --- | --- | --- |
| ever seen | 824 | negative | 2 |
| special effects | 682 | negative | 2 |
| low budget | 592 | negative | 2 |
| looks like | 585 | negative | 2 |
| year old | 498 | negative | 2 |
| much better | 494 | negative | 2 |
| even though | 465 | negative | 2 |
| look like | 408 | negative | 2 |
| pretty much | 369 | negative | 2 |
| worst movie | 352 | negative | 2 |

### Positive top unigrams (stopword-filtered)

| term | count | subset | n |
| --- | --- | --- | --- |
| film | 20365 | positive | 1 |
| movie | 18857 | positive | 1 |
| one | 13492 | positive | 1 |
| like | 9034 | positive | 1 |
| good | 7700 | positive | 1 |
| story | 6714 | positive | 1 |
| time | 6490 | positive | 1 |
| great | 6408 | positive | 1 |
| well | 6404 | positive | 1 |
| see | 6014 | positive | 1 |

### Positive top bigrams (stopword-filtered)

| term | count | subset | n |
| --- | --- | --- | --- |
| even though | 575 | positive | 2 |
| first time | 494 | positive | 2 |
| ever seen | 482 | positive | 2 |
| new york | 469 | positive | 2 |
| special effects | 423 | positive | 2 |
| real life | 381 | positive | 2 |
| years ago | 380 | positive | 2 |
| must see | 371 | positive | 2 |
| year old | 367 | positive | 2 |
| well done | 366 | positive | 2 |

![Top unigrams, filtered, both classes](figures/fig_06_top_unigrams_filtered.png)

![Top bigrams, filtered, both classes](figures/fig_08_top_bigrams_filtered.png)

*Note: NLTK stopword filtering is display-only. In the saved run, the observed NLTK English stopword members among the checked negation words were `no`, `nor` and `not`; `never` was not a member in that recorded execution. The filtered charts therefore omit n-grams containing those observed stopword members, but this does not mean that all negation information is removed: the raw views remain unfiltered, and the approved production preprocessing (D-01) does not remove stopwords and preserves negation. The recorded membership is an environment-specific observation from the saved run, not a universal guarantee about every NLTK installation.*

## 4. Cleaning Effect

- Total reviews: 25,000
- Changed reviews: 24,935
- Raw characters (total): 33,126,741
- Cleaned characters (total): 32,514,064
- Characters removed (total): 612,677
- Percentage removed: 1.85%

Aggregate measurements (approved plan §5.6):

- Mean characters removed per review: 24.5071
- Median characters removed per review: 12.0000
- Mean token-count delta per review: 1.4435
- Reviews containing at least one HTML tag: 58.67%
- Reviews containing at least one HTML entity: 0.02%
- Markup share of total raw characters: 1.85% (612,111 markup characters)

*Definitions:* characters removed per review is `len(raw) − len(cleaned)` on the production-cleaner output; the mean token-count delta per review is `word_count_raw − word_count_clean` (whitespace-split raw count minus `[a-z']+` cleaned count — the two approved plan §5.2 counting rules). Tag/entity detection applies `<[^>]+>` and `&[a-z#0-9]+;` to the ORIGINAL raw text. The markup share counts characters inside the UNION of detected tag and entity match spans (overlapping and adjacent intervals merged, so an entity nested inside a tag is counted once, never twice) and is deliberately NOT the total character reduction: whitespace normalisation and entity decoding also change character counts (e.g. `&amp;` contributes 5 markup characters but only 4 removed characters once decoded to `&`).

*Observation:* fig_09 shows the per-review raw vs cleaned character-count distributions and the mean per-review reduction.

![Cleaning effect](figures/fig_09_cleaning_effect.png)

### Synthetic before/after examples

- Raw: `This <br /> is a <b>great</b> movie!`
  Cleaned: `this is a great movie!`
- Raw: `I did not like it at all.`
  Cleaned: `i did not like it at all.`
- Raw: `<i>Never</i> again   will   I watch this.`
  Cleaned: `never again will i watch this.`

*All examples are synthetic — never sampled from real reviews.*

## 5. Duplicate Audit (Descriptive Diagnostics)

- Total reviews audited: 25,000
- Exact duplicate groups: 93
- Exact duplicated rows: 97
- Cross-label exact groups: 0
- Near-duplicate clusters: 17
- Near cluster member rows: 34
- Cross-label near clusters: 0
- LSH candidate pairs: 21
- Jaccard-verified pairs: 17
- Short document exclusions: 0

**Thresholds:** shingle size 5; MinHash permutations 128; LSH 16 bands × 8 rows; exact Jaccard ≥ 0.8; hash seed 42.

**Limitations:** (1) candidate recall at exactly J = 0.8 is approximately 95% by LSH design; (2) paraphrases and semantic rewrites below the threshold are not detected — this is a lexical audit; (3) results depend on the shingle size; (4) cross-split overlap is out of scope here and belongs to the final evaluation; (5) cross-label duplicate groups, when present, indicate label noise in the source data.

![Duplicate audit](figures/fig_10_duplicate_audit.png)

**RSK-06:** this audit is a descriptive diagnostic. No records are removed, no data is modified, and no Phase 4 modelling decision is triggered or altered by these findings.

## 6. Rating Sanity

Rating metadata was supplied; the distribution below was computed from it, separately from the sentiment-label analyses.

| rating | label | count |
| --- | --- | --- |
| 1 | negative | 5100 |
| 1 | positive | 0 |
| 2 | negative | 2284 |
| 2 | positive | 0 |
| 3 | negative | 2420 |
| 3 | positive | 0 |
| 4 | negative | 2696 |
| 4 | positive | 0 |
| 5 | negative | 0 |
| 5 | positive | 0 |
| 6 | negative | 0 |
| 6 | positive | 0 |
| 7 | negative | 0 |
| 7 | positive | 2496 |
| 8 | negative | 0 |
| 8 | positive | 3009 |
| 9 | negative | 0 |
| 9 | positive | 2263 |
| 10 | negative | 0 |
| 10 | positive | 4732 |

![Rating distribution](figures/fig_11_rating_distribution.png)
*Convention check: negative ratings must be 1-4 and positive ratings 7-10; ratings 5-6 must be absent.*

## 7. Implications for Phase 4 (Informative Only)

*Observations (training split only):*
- Observed class counts: 12,500 positive / 12,500 negative.
- Mean cleaned review length: 235.4 words (positive), 229.3 words (negative).
- Duplicate audit: 93 exact group(s), 17 near cluster(s).

*Informative-only notes — no decisions are made here:*
- The review-length spread is context for the Phase 4 feature-grid finalisation (e.g. `min_df` behaviour on a corpus whose lengths span two orders of magnitude).
- In the saved run, the unigram `not` is visible in the negative raw unigram top-20 (16,348 occurrences), and no negation-bearing bigram appears in either class's displayed raw top-20 bigram table. This is a top-20 visibility observation, not evidence that negation-bearing bigrams never occur elsewhere in the full dataset; the raw views remain unfiltered and the approved production preprocessing (D-01) preserves negation.
- Duplicate findings are descriptive diagnostics only; they do not remove data and do not alter any Phase 4 modelling decision (RSK-06).

## 8. Performance Measurements

All timings are wall-clock seconds measured with `time.perf_counter()` in the environment recorded in the header above (actual measurements — not estimates).

- Duplicate-audit runtime: 95.5275 s
- Duplicate-audit candidate pairs (LSH): 21
- Duplicate-audit verified pairs (Jaccard ≥ 0.8): 17
- EDA orchestrator elapsed time (inside `run_eda_analysis`): 187.7079 s

*Timing boundaries:* stage durations (class balance, length distributions, n-grams, cleaning effect, duplicate audit, rating distribution when supplied, plot generation, report writing) are recorded in `timings` in `eda_summary.json`. The EDA orchestrator elapsed time begins inside `run_eda_analysis` — after the CLI entry point has loaded the training cache/DataFrame and any rating metadata — and is captured immediately before this performance section is appended and the findings report is written to disk; the performance-section formatting, the report file write and the JSON summary serialization are EXCLUDED from the total. The `report_writing` timer spans report-content construction plus the final Markdown write, so its measured window OVERLAPS the total; stage durations and the total are not independent sequential stages and must not be added together. The duplicate-audit runtime above and the orchestrator elapsed time are the same measurements as `timings["duplicate_audit"]` and `total_elapsed_seconds` in `eda_summary.json` (the JSON carries them at the recorded precision).
