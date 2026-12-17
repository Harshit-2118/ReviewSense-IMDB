"""User-facing explanations of the loaded model and its text pipeline."""
import streamlit as st
from src.preprocess import clean_text
from src.serve import MAX_INPUT_CHARS


def render_model_details(metadata, *, rehearsal=False, review=""):
    st.divider()
    with st.expander("[ + ] HOW REVIEWSENSE WORKS"):
        preprocessing, features, model, validation = st.tabs(
            ["Preprocessing", "Text features", "The model", "Validation & limits"]
        )
        with preprocessing:
            st.markdown("#### Raw review → clean text → TF-IDF → classifier → probability")
            st.markdown(
                "Cleaning runs inside the saved pipeline, in this order:\n\n"
                "1. Decode HTML entities such as `&amp;`.\n"
                "2. Remove HTML tags, including `<br />`.\n"
                "3. Convert text to lowercase.\n"
                "4. Collapse repeated whitespace and trim the edges."
            )
            st.write(
                "The cleaner keeps negation words such as ‘not’, ‘no’, and ‘never’. "
                "It does not remove stopwords, stem words, or lemmatize them. "
                "TF-IDF tokenization happens after cleaning."
            )
            st.caption("CLEANING PREVIEW / YOUR CURRENT REVIEW" if review else "CLEANING PREVIEW / EXAMPLE")
            sample = review[:MAX_INPUT_CHARS] if review else "  <p>NOT bad &amp; surprisingly good!</p>  "
            st.code(sample, language=None)
            st.caption("AFTER CLEANING")
            st.code(clean_text(sample), language=None)
            if len(review) > MAX_INPUT_CHARS:
                st.caption("This preview uses the same first 10,000 characters as prediction.")
        with features:
            st.write(
                "TF-IDF turns text into a sparse numeric representation. A term's weight "
                "depends on its frequency in the review and how uncommon it was in the "
                "training documents. The vocabulary and IDF weights are learned during "
                "training, then reused here without fitting again."
            )
            settings = metadata.get("params", {}).get("tfidf", {})
            if settings:
                ngrams = settings.get("ngram_range")
                st.markdown("**Selected feature settings from this model's metadata**")
                if ngrams:
                    st.write(f"Word n-grams: {ngrams[0]} to {ngrams[1]} words per feature.")
                if ngrams == [1, 2]:
                    st.caption("For example, ‘not good’ can contribute as a pair as well as individual words.")
                if "min_df" in settings:
                    st.write(f"Minimum document frequency: {settings['min_df']} training documents.")
                if "sublinear_tf" in settings:
                    st.write("Sublinear term frequency: " + ("enabled (1 + log of the count)." if settings["sublinear_tf"] else "disabled."))
                if "max_features" in settings:
                    limit = settings["max_features"]
                    st.write(f"Vocabulary cap: {limit if limit is not None else 'no fixed feature-count cap'}.")
            else:
                st.caption("Detailed feature settings are not recorded in this artifact's metadata.")
        with model:
            family = metadata.get("champion", {}).get("family", metadata.get("model_name", "Sentiment classifier"))
            st.write(f"Loaded model family: {family}.")
            if str(family).lower() == "linearsvc":
                st.write(
                    "LinearSVC learns a linear boundary between positive and negative "
                    "reviews in TF-IDF feature space. Its original margin is a score, "
                    "so the champion uses a separate calibration step for probabilities."
                )
            calibration = metadata.get("calibration")
            if calibration:
                st.write(
                    f"Calibration: {calibration.get('method', 'recorded method')}, "
                    f"with {calibration.get('cv_n_splits', 'recorded')} training folds."
                )
                if calibration.get("ensemble"):
                    st.write(
                        "The saved ensemble averages the probabilities from separately "
                        "fitted pipeline/calibration pairs. Each calibrator uses held-out "
                        "training-fold predictions."
                    )
                if calibration.get("full_data_refit") is False:
                    st.caption("This calibrated ensemble has no additional full-data pipeline refit.")
            else:
                st.caption("No separate calibration step is recorded for this model.")
            settings = metadata.get("params", {}).get("clf", {})
            if "C" in settings:
                st.write(f"Selected classifier C: {settings['C']} (regularization setting).")
            if metadata.get("cv_comparison"):
                st.markdown("**Training cross-validation comparison · before calibration**")
                rows = ["| Family | Mean positive F1 | Mean ROC-AUC |", "| --- | ---: | ---: |"]
                for entry in metadata["cv_comparison"]:
                    rows.append(f"| {entry['family']} | {entry['mean_cv_f1_positive']:.5f} | {entry['mean_cv_roc_auc']:.5f} |")
                st.markdown("\n".join(rows))
                st.caption(
                    "Selection used mean positive-class F1, then ROC-AUC, then the "
                    "predeclared simplicity order. These are training CV scores, not official test scores."
                )
        with validation:
            if rehearsal:
                st.info("This is a rehearsal artifact. Its results do not represent the evaluated champion.")
            else:
                rows = metadata.get("data_fingerprint", {}).get("train_rows")
                if rows is not None:
                    st.write(f"Training data: {rows:,} labeled IMDB movie reviews.")
                st.write(
                    "The project uses Stanford's labeled IMDB training split for model "
                    "development. Cross-validation keeps feature fitting inside each "
                    "training fold. The separate official test split was evaluated after "
                    "the champion was frozen; the app displays saved report metrics."
                )
            st.write(
                "The app verifies the loaded artifact's SHA-256 against its metadata. "
                "It performs local inference without training or reading the official test data."
            )
            st.markdown(
                "**Reading the result.** The displayed probability belongs to the predicted "
                "class. It is model confidence, not a guarantee of correctness.\n\n"
                "**Reading LIME.** LIME perturbs words and fits a local surrogate to approximate "
                "changes in positive-class probability. The app uses 200 seeded perturbations "
                "and shows the local R²; word contributions are approximations, not causes.\n\n"
                "**Limits.** English movie reviews only; sarcasm, mixed opinions, unfamiliar "
                "language, and other domains can be misclassified. Input is limited to the "
                "first 10,000 characters, and interactive LIME to 2,000 characters."
            )
