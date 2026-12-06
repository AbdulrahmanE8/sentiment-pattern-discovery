"""Artifact paths and shared settings for notebook 06, the app and the dev stub.

Set ARTIFACTS=dev to use the stub artifacts in models/_dev/ and outputs/_dev/.
The default is "real", so stub output can never be picked up by accident.
"""

import os
from pathlib import Path

import pandas as pd

from src.preprocess import clean_review, normalize_review

ROOT = Path(__file__).resolve().parent
ARTIFACTS = os.environ.get("ARTIFACTS", "real").strip().lower()
if ARTIFACTS not in {"real", "dev"}:
    raise ValueError(f"ARTIFACTS must be 'real' or 'dev', got {ARTIFACTS!r}")
IS_DEV = ARTIFACTS == "dev"

# Shared data (Abdelrahman). Read the gzip files directly.
TRAIN_CSV = ROOT / "data" / "processed" / "train.csv.gz"
TEST_CSV = ROOT / "data" / "processed" / "test.csv.gz"
LABEL_COLUMN = "sentiment"

# Verified 6 Dec: models/tfidf_vectorizer.pkl rebuilds X_test_tfidf.npz exactly from this column
# (outputs/tfidf_config.json agrees). The app cleans raw input with the src function that produced it.
TEXT_COLUMN = "normalized_review"
CLEANERS = {"normalized_review": normalize_review, "clean_review": clean_review}
clean_text = CLEANERS[TEXT_COLUMN]

# Artifact folders (README layout); the dev stub mirrors them under _dev/.
MODELS_DIR = ROOT / "models" / ("_dev" if IS_DEV else "")
FEATURES_DIR = MODELS_DIR if IS_DEV else ROOT / "data" / "features"
OUTPUTS_DIR = ROOT / "outputs" / ("_dev" if IS_DEV else "")
FIGURES_DIR = OUTPUTS_DIR / "figures"

VECTORIZER = MODELS_DIR / "tfidf_vectorizer.pkl"          # Hussein (02): TfidfVectorizer
FEATURE_SCORES = FEATURES_DIR / "feature_scores.csv"      # Hussein (03): rank, feature, mi (nats), ...
MI_COLUMN = "mi"
# Ahmed Hany (04): dict {vectorizer, selected_indices (None = all features), model, label_names, config}
BEST_MODEL = MODELS_DIR / "best_model.pkl"
EXPERIMENT_RESULTS = OUTPUTS_DIR / "experiment_results.csv"  # one row per model x feature_set
CONFUSION_MATRIX = OUTPUTS_DIR / "confusion_matrix.json"  # mine (notebook 06): selected model on the test set
PATTERNS = OUTPUTS_DIR / "patterns.csv"                   # mine, from notebook 06
TEST_METRICS = ["test_accuracy", "test_precision", "test_recall", "test_f1"]
TRAIN_TIME = "train_time_s"  # final fit time; cv_fit_time_mean is the per-fold CV time
# For CSVs with a vocabulary column: the vocabulary contains the term "nan", which pandas
# would read as NaN by default. Not for numeric files, where blanks must stay NaN.
CSV_KW = {"keep_default_na": False}

# Look and feel, shared by figures and the app.
POS_COLOR = "#1b9e77"
NEG_COLOR = "#d95f02"
LABELS = {0: "Negative", 1: "Positive"}
# Number formats, valid both as Python format specs and as d3 formats (Altair).
PCT_FMT = ".1%"      # rates, shares, confidence
METRIC_FMT = ".2%"   # accuracy, precision, recall, F1
METRIC_NAMES = ("accuracy", "precision", "recall", "f1")


def is_metric(column: str) -> bool:
    """True for model-quality columns such as test_f1, cv_accuracy_mean or cv_f1_std."""
    return any(name in column.lower() for name in METRIC_NAMES)


_LABEL_WORDS = {"cv": "CV", "test": "Test", "f1": "F1"}


def metric_label(column: str) -> str:
    """test_f1 -> Test F1, cv_accuracy_mean -> CV accuracy, cv_f1_std -> CV F1 std."""
    words = column.removesuffix("_mean").split("_")
    label = " ".join(_LABEL_WORDS.get(w, w) for w in words)
    return label[0].upper() + label[1:]


DPI = 160
RANDOM_STATE = 42

# Readable model names for cards, legends and tables. Unknown names pass through.
MODEL_NAMES = {
    "LogisticRegression": "Logistic Regression",
    "MultinomialNB": "Naive Bayes",
    "ComplementNB": "Naive Bayes",
    "BernoulliNB": "Naive Bayes",
    "LinearSVC": "Linear SVM",
    "LinearSVM": "Linear SVM",
}


def model_name(name) -> str:
    return MODEL_NAMES.get(str(name), str(name))


def split_results(results: pd.DataFrame, n_vocab: int):
    """Split experiment results into (selected, full): MI-selected runs vs all-features runs.

    A run is all-features when its n_features reaches the vocabulary size.
    """
    full = results["n_features"] >= n_vocab
    return results[~full], results[full]
