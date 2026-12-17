
"""Central configuration for the ReviewSense project.

Dataset paths and verification constants are defined here so that
the data utilities, scripts, tests, and notebooks use one source
of truth.
"""

from pathlib import Path


# ---------------------------------------------------------------------
# PROJECT DIRECTORIES
# ---------------------------------------------------------------------

# Project root is the parent directory of src/.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"


# ---------------------------------------------------------------------
# DATASET LOCATIONS
# ---------------------------------------------------------------------

DATASET_NAME = "aclImdb"

DATASET_DIR = RAW_DATA_DIR / DATASET_NAME
ARCHIVE_PATH = RAW_DATA_DIR / "aclImdb_v1.tar.gz"

TRAIN_DIR = DATASET_DIR / "train"
TEST_DIR = DATASET_DIR / "test"
UNLABELED_TRAIN_DIR = TRAIN_DIR / "unsup"

TRAIN_POS_DIR = TRAIN_DIR / "pos"
TRAIN_NEG_DIR = TRAIN_DIR / "neg"

TEST_POS_DIR = TEST_DIR / "pos"
TEST_NEG_DIR = TEST_DIR / "neg"


# ---------------------------------------------------------------------
# DATASET SOURCE AND ARCHIVE VERIFICATION
# ---------------------------------------------------------------------

STANFORD_DATASET_PAGE_URL = (
    "https://ai.stanford.edu/~amaas/data/sentiment/"
)

STANFORD_ARCHIVE_URL = (
    "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
)

EXPECTED_ARCHIVE_SHA256 = (
    "c40f74a18d3b61f90feba1e17730e0d38e8b97c05fde7008942e91923d1658fe"
)

EXPECTED_ARCHIVE_SIZE_BYTES = 84_125_825

ARCHIVE_VERIFICATION_NOTE = (
    "The local archive SHA-256 matches the recorded reference hash "
    "for the Hugging Face mirror copy of the Stanford archive. "
    "This does not establish that the local file was downloaded "
    "directly from Stanford."
)

DOWNLOAD_PROVENANCE = (
    "Original dataset source: Stanford (ai.stanford.edu/~amaas/data/sentiment/). "
    "Immediate file delivery source: Z.ai project download. "
    "Hash comparison reference: Hugging Face mirror copy. "
    "Direct Stanford download: not established / not performed."
)


# ---------------------------------------------------------------------
# DATASET LABELS AND FILE FORMAT
# ---------------------------------------------------------------------

# Directory names in the extracted archive (DO NOT CHANGE)
TRAIN_POS_DIRNAME = "pos"
TRAIN_NEG_DIRNAME = "neg"
TEST_POS_DIRNAME = "pos"
TEST_NEG_DIRNAME = "neg"
UNSUP_DIRNAME = "unsup"

# Semantic sentiment labels for modeling (used in DataFrames, metrics, UI)
POSITIVE_LABEL = "positive"
NEGATIVE_LABEL = "negative"

CLASS_LABELS = (
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
)

REVIEW_FILE_EXTENSION = ".txt"


# ---------------------------------------------------------------------
# EXPECTED DATASET COUNTS
# ---------------------------------------------------------------------

EXPECTED_FILE_COUNTS = {
    "train/pos": 12_500,
    "train/neg": 12_500,
    "train/unsup": 50_000,
    "test/pos": 12_500,
    "test/neg": 12_500,
}

EXPECTED_LABELED_REVIEW_COUNT = 50_000
EXPECTED_UNLABELED_REVIEW_COUNT = 50_000
EXPECTED_TOTAL_REVIEW_FILE_COUNT = 100_000


# ---------------------------------------------------------------------
# PHASE 3 — EDA CONFIGURATION (additive; see PHASE3 plan §4.1)
# ---------------------------------------------------------------------
# EDA output directory (D-09): committed PNG figures written here by
# scripts/run_eda.py via src.eda.save_fig().
FIGURES_DIR = REPORTS_DIR / "figures"

# Figure rendering DPI (matplotlib only; pinned dependency).
EDA_FIGURE_DPI = 150

# Top-k terms per class per n for top_unigram / top_bigram charts.
EDA_TOP_K_TERMS = 20

# Class colour palette for all EDA figures (single palette, defined once).
EDA_CLASS_COLORS = {
    "negative": "#4C72B0",
    "positive": "#DD8452",
}

# Duplicate-detection settings (within-training-split only; RSK-06).
# Shingle size: 5-gram tokens hashed to 64-bit integers (plan §6.2).
DUPLICATE_SHINGLE_SIZE = 5
# MinHash: 128 seeded permutations (p = 2^61 − 1, a_i odd).
DUPLICATE_MINHASH_PERMUTATIONS = 128
# LSH banding: 16 bands × 8 rows = 128 signature components.
DUPLICATE_LSH_BANDS = 16
DUPLICATE_LSH_ROWS_PER_BAND = 8
# Exact Jaccard acceptance threshold after LSH candidate generation.
DUPLICATE_JACCARD_THRESHOLD = 0.8
# Hash seed for permutation coefficients (NFR-01 seed convention).
DUPLICATE_HASH_SEED = 42


# ---------------------------------------------------------------------
# PHASE 4 — MODEL DEVELOPMENT CONFIGURATION
# ---------------------------------------------------------------------
# D-04 finalization: reports/ReviewSense_Phase4_P1_D04_Finalization_Record.md
# The full approved 40-configuration grid is retained.
# max_features=None: PI-2 did not provide representative corpus vocabulary
# measurements, so no numerical feature cap is justified by the evidence.

RANDOM_STATE = 42

# Pipeline step names. src/train.py must use these exact names.
CLEANER_PIPELINE_STEP = "cleaner"
TFIDF_PIPELINE_STEP = "tfidf"
CLASSIFIER_PIPELINE_STEP = "classifier"

# Training-only stratified cross-validation (D-02, NFR-01).
CV_N_SPLITS = 5
CV_SHUFFLE = True
CV_RANDOM_STATE = RANDOM_STATE

# Exactly three uncalibrated comparison families.
# The order is also the pre-declared D-03 simplicity order.
MODEL_FAMILY_REGISTRY = (
    "MultinomialNB",
    "LogisticRegression",
    "LinearSVC",
)

MODEL_FAMILY_SIMPLICITY_ORDER = MODEL_FAMILY_REGISTRY

# Shared TF-IDF grid: 2 n-gram choices x 2 min_df choices = 4 variants.
# TextCleaner performs lowercasing; TfidfVectorizer must not repeat it.
TFIDF_LOWERCASE = False
TFIDF_SUBLINEAR_TF = True
TFIDF_NGRAM_RANGE_GRID = [
    (1, 1),
    (1, 2),
]
TFIDF_MIN_DF_GRID = [2, 5]

# Approved P1 decision: no feature cap.
TFIDF_MAX_FEATURES = None

# These keys require the pipeline step name "tfidf".
TFIDF_PARAM_GRID = {
    "tfidf__ngram_range": TFIDF_NGRAM_RANGE_GRID,
    "tfidf__min_df": TFIDF_MIN_DF_GRID,
    "tfidf__sublinear_tf": [TFIDF_SUBLINEAR_TF],
    "tfidf__max_features": [TFIDF_MAX_FEATURES],
}

# Family-specific estimator grids.
# These keys require the pipeline step name "classifier".
MODEL_FAMILY_PARAM_GRIDS = {
    "MultinomialNB": {
        "classifier__alpha": [0.1, 0.5, 1.0],
    },
    "LogisticRegression": {
        "classifier__C": [1, 4, 10],
    },
    "LinearSVC": {
        "classifier__C": [0.25, 0.5, 1, 2],
    },
}

# Fixed estimator settings.
LOGISTIC_REGRESSION_MAX_ITER = 1000

# LinearSVC has randomized feature selection in its solver.
# Its random state is controlled independently of the CV splitter.
LINEAR_SVC_RANDOM_STATE = RANDOM_STATE

# Champion selection: all family searches refit only on f1_positive.
MODEL_SELECTION_METRIC = "f1_positive"

# Preserve this exact rule in model_metadata.json -> champion.selection_rule.
MODEL_SELECTION_RULE = (
    "mean CV f1_positive descending → "
    "mean CV roc_auc descending → "
    "pre-declared simplicity order MultinomialNB < LogisticRegression "
    "< LinearSVC → family name"
)

# Conditional post-selection calibration: LinearSVC winner only.
CALIBRATION_METHOD = "sigmoid"
CALIBRATION_CV_N_SPLITS = 5
CALIBRATION_CV_SHUFFLE = True
CALIBRATION_CV_RANDOM_STATE = RANDOM_STATE
CALIBRATION_ENSEMBLE = True

# Model artifact and metadata filenames.
MODEL_ARTIFACT_FILENAME = "best_pipeline.joblib"
MODEL_METADATA_FILENAME = "model_metadata.json"

# Canonical artifact pair.
CANONICAL_MODEL_ARTIFACT_PATH = MODELS_DIR / MODEL_ARTIFACT_FILENAME
CANONICAL_MODEL_METADATA_PATH = MODELS_DIR / MODEL_METADATA_FILENAME

# C-34 isolated output directories. Defining these paths does not create them.
SMOKE_MODELS_DIR = MODELS_DIR / "smoke"
REPRO_MODELS_DIR = MODELS_DIR / "repro_run"
RELEASE_MODELS_DIR = MODELS_DIR / "release"
