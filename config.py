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

# Verified 3 Dec: models/tfidf.joblib rebuilds X_train_mi.npz exactly from this column.
# The app cleans raw input with the src function that produced this column.
TEXT_COLUMN = "normalized_review"
CLEANERS = {"normalized_review": normalize_review, "clean_review": clean_review}
clean_text = CLEANERS[TEXT_COLUMN]

# Artifact folders. Real paths follow the README; file names are the team plan's
# and get confirmed as each teammate pushes.
MODELS_DIR = ROOT / "models" / ("_dev" if IS_DEV else "")
FEATURES_DIR = MODELS_DIR if IS_DEV else ROOT / "data" / "features"
OUTPUTS_DIR = ROOT / "outputs" / ("_dev" if IS_DEV else "")
FIGURES_DIR = OUTPUTS_DIR / "figures"

VECTORIZER = MODELS_DIR / "tfidf.joblib"                  # Ahmad (PR #2): TfidfVectorizer, final
FEATURE_SCORES = FEATURES_DIR / "mi_scores.csv"           # PR #2: feature, mi, selected
MI_COLUMN = "mi"
SELECTED_INDICES = MODELS_DIR / "mi_selector.joblib"      # PR #2: fitted MISelector (idx_), or a .npy index array
BEST_MODEL = MODELS_DIR / "best_model.pkl"                # Ahmed Hany: estimator or full Pipeline (name TBC)
BEST_CONFIG = MODELS_DIR / "best_config.json"             # {"model", "k", "indices_path"}
EXPERIMENT_RESULTS = OUTPUTS_DIR / "experiment_results.csv"
CONFUSION_MATRIX = OUTPUTS_DIR / "confusion_matrix.json"  # {"labels": [...], "matrix": [[...]]}
PATTERNS = OUTPUTS_DIR / "patterns.csv"                   # mine, from notebook 06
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
    """True for model-quality columns such as accuracy, f1 or f1_macro."""
    return any(name in column.lower() for name in METRIC_NAMES)
DPI = 160
RANDOM_STATE = 42


def resolve(path_str: str) -> Path:
    """Resolve a path stored in best_config.json (repo-relative or absolute)."""
    path = Path(path_str)
    return path if path.is_absolute() else ROOT / path


# Readable model names for cards, legends and tables. Unknown names pass through.
MODEL_NAMES = {
    "LogisticRegression": "Logistic Regression",
    "MultinomialNB": "Naive Bayes",
    "ComplementNB": "Naive Bayes",
    "BernoulliNB": "Naive Bayes",
    "LinearSVC": "Linear SVM",
}


def model_name(name) -> str:
    return MODEL_NAMES.get(str(name), str(name))


def split_results(results: pd.DataFrame, n_features: int | None = None):
    """Split experiment results into (by_k, baseline).

    Baseline rows are the all-features runs: k missing, non-numeric (e.g. "all"),
    or at least the vocabulary size. by_k gets an integer k column.
    """
    k = pd.to_numeric(results["k"], errors="coerce")
    baseline = k.isna() | (k >= n_features if n_features else False)
    return results[~baseline].assign(k=k[~baseline].astype(int)), results[baseline]
