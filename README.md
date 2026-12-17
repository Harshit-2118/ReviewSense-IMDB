# ReviewSense · IMDb sentiment analysis

[![Try the live demo on Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://reviewsense-imdb.streamlit.app/) **[Try ReviewSense live](https://reviewsense-imdb.streamlit.app/)**

Pick an example or paste an English movie review, then select **Read the sentiment**. Choose **Explain this review** to see which words influenced the prediction. If the app is asleep, wake it and allow a moment for the model to load.

**90.55% accuracy on 25,000 held-out movie reviews** with a calibrated linear SVM, TF-IDF features and a CPU-only Streamlit app.

ReviewSense predicts whether an English-language movie review is positive or negative. The app shows the predicted probability and uses LIME to highlight words that influenced the prediction. The monochrome interface uses falling autumn leaves for positive reviews and snowflakes for negative reviews.

[Run locally](#try-the-app) · [Compare models](reports/model_comparison.md) · [Inspect the evaluation](reports/evaluation_report.md) · [Explore errors](reports/error_analysis.md)

## Results

| Accuracy | Positive precision | Positive recall | Positive F1 | Macro F1 | ROC AUC |
|---:|---:|---:|---:|---:|---:|
| 90.55% | 91.04% | 89.95% | 90.49% | 90.55% | 0.9670 |

The classifier got **22,638 of 25,000** test reviews right. A useful clue to its limits comes from the original IMDb ratings. Accuracy was 95.8% for one-star reviews and 79.9% for seven-star reviews, the lowest rating in the positive class.

![Confusion matrix for the held-out IMDb reviews](reports/figures/2da4a8ee42144dc8b3648ed48f864cb8/confusion_matrix.png)

The published metrics include all 123 test reviews with exact cleaned-text matches in the training set. Excluding those matches gives 90.51% accuracy. See the [overlap analysis](reports/error_analysis.md) for details.

## How the model was selected

ReviewSense uses the [Stanford Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/) from Maas et al. (2011). The official split provides 25,000 labeled reviews for training and 25,000 for testing.

1. Fit text cleaning and TF-IDF inside each training fold. Compare three families using stratified five-fold cross-validation and select by positive-class F1.
2. Calibrate the winning linear SVM on training data to estimate probabilities. The selected configuration uses word unigrams and bigrams, sublinear term frequency and `C=2`.
3. Freeze the pipeline and verify its SHA-256 before evaluation and serving. One interrupted evaluation attempt was followed by one completed retry. The primary evaluation gate remains disabled.

| Classifier | Cross-validation accuracy | Positive F1 |
|---|---:|---:|
| Multinomial Naive Bayes | 89.11% | 89.05% |
| Logistic regression | 90.60% | 90.68% |
| Linear SVM before calibration | 90.87% | 90.95% |

## Try the app

The app downloads the [frozen V1 model](https://github.com/Harshit-2118/ReviewSense-IMDB/releases/tag/v1.0.0) on first launch (60 MiB) and checks its SHA-256 before loading it. No IMDb dataset download is needed for inference.

Run these commands in PowerShell with Git and Python 3.11 installed.

```powershell
git clone https://github.com/Harshit-2118/ReviewSense-IMDB.git
cd ReviewSense-IMDB
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r cloud/requirements.txt
python -m streamlit run cloud/streamlit_app.py
```

Try changing the final sentence of this example and compare the explanations.

> The sets looked cheap and the dialogue was ridiculous. I loved every minute.

## Train on IMDb locally

Install the full dependencies with `python -m pip install -r requirements.txt`. Use a separate directory so the published metadata and comparison report remain intact. Start in the cloned repository with the virtual environment active. The download includes both official splits. The commands below build the cache from training reviews only.

```powershell
git archive --format=zip -o ../reviewsense-fit.zip v1.0.0 src scripts .streamlit
Expand-Archive ../reviewsense-fit.zip ../reviewsense-fit
cd ../reviewsense-fit
python scripts/download_data.py
python -c "from src import config, data; data.to_processed_cache(data.load_training_split(config.DATASET_DIR))"
python scripts/run_pipeline.py
Copy-Item ./models ./local-model -Recurse
$env:REVIEWSENSE_MODEL_DIR = (Resolve-Path ./local-model).Path
python -m streamlit run src/app.py
```

This produces a local model with its own metadata. The evaluated model's fingerprint is in [model_metadata.json](models/model_metadata.json). Only load models you trust.

## Explore the project

- [Notebooks](notebooks/) cover data verification, exploration, model development and error analysis. Outputs are cleared for publication. Some cells require locally generated files, including the per-review evaluation export, which is excluded from this release.
- [Training data findings](reports/eda_findings.md) and [figures](reports/figures/) document the class balance, review lengths and duplicate checks.
- [Serving](src/serve.py) checks model integrity and input length. [Explanations](src/explain.py) show which words mattered locally.
- [Tests](tests/) include small synthetic fixtures. Run `python -m pytest -q tests/test_preprocess.py` for a quick check. The EDA tests also require `python -m nltk.downloader stopwords`.

## Limitations

The binary classifier has no neutral label. Local word weights can mislead when a reviewer quotes someone else, uses sarcasm or enjoys a film about a grim subject. LIME approximates one prediction and cannot establish how a reader understood the review.

[Cold-load measurements](reports/app_performance.json) put verified model loading at about 6.1 seconds before accounting for imports, above the five-second target. Subsequent requests reuse the cached model.
