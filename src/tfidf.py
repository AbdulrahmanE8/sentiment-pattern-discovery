"""TF-IDF feature extraction shared by notebook 02 and the later stages.

The vectorizer is fitted on training reviews only. Configurations are compared
with stratified cross-validation on the training set, and the vectorizer is
refitted inside every fold, so validation reviews never influence the
vocabulary or the IDF weights. The test set is only transformed, once, after
the configuration has been chosen.

Command line (rebuilds the saved artifacts from outputs/tfidf_config.json):

    python -m src.tfidf
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC

RANDOM_STATE = 42
N_FOLDS = 5
LABEL_COLUMN = "sentiment"
PRIMARY_PROBE = "linear_svm"

# scikit-learn's default token pattern keeps tokens of two or more characters, so
# "i" and "a" disappear before n-grams are formed ("not a good" -> "not good").
DEFAULT_TOKENS = r"(?u)\b\w\w+\b"
# Keeps one-letter words. The preprocessing already reduced the text to lowercase
# letter-only tokens separated by single spaces.
ALL_TOKENS = r"(?u)\b\w+\b"

BASE_CONFIG: dict = {
    "text_column": "normalized_review",
    "ngram_range": (1, 2),
    "min_df": 5,
    "max_df": 1.0,
    "max_features": None,
    "sublinear_tf": True,
    "token_pattern": DEFAULT_TOKENS,
}

# One-factor-at-a-time design: every experiment changes one setting of BASE_CONFIG.
# eligible=False marks reference runs that are measured and reported but cannot
# become the final configuration:
#   - trigrams: the project plan fixes the representation to unigrams and bigrams;
#   - max_features caps: keeping the most frequent terms is a feature-selection
#     method, and feature selection is evaluated by Mutual Information in stage 3.
#     The capped runs are kept as a frequency-based reference for that comparison.
EXPERIMENTS: dict[str, dict] = {
    "base": {"group": "base", "overrides": {}, "eligible": True},
    "ngram=(1,1)": {"group": "ngram_range", "overrides": {"ngram_range": (1, 1)}, "eligible": True},
    "ngram=(1,3)": {"group": "ngram_range", "overrides": {"ngram_range": (1, 3)}, "eligible": False},
    "min_df=1": {"group": "min_df", "overrides": {"min_df": 1}, "eligible": True},
    "min_df=2": {"group": "min_df", "overrides": {"min_df": 2}, "eligible": True},
    "min_df=10": {"group": "min_df", "overrides": {"min_df": 10}, "eligible": True},
    "min_df=20": {"group": "min_df", "overrides": {"min_df": 20}, "eligible": True},
    "max_df=0.9": {"group": "max_df", "overrides": {"max_df": 0.9}, "eligible": True},
    "max_df=0.7": {"group": "max_df", "overrides": {"max_df": 0.7}, "eligible": True},
    "max_df=0.5": {"group": "max_df", "overrides": {"max_df": 0.5}, "eligible": True},
    "max_features=10k": {"group": "max_features", "overrides": {"max_features": 10_000}, "eligible": False},
    "max_features=50k": {"group": "max_features", "overrides": {"max_features": 50_000}, "eligible": False},
    "max_features=100k": {"group": "max_features", "overrides": {"max_features": 100_000}, "eligible": False},
    "raw tf": {"group": "sublinear_tf", "overrides": {"sublinear_tf": False}, "eligible": True},
    "clean_review": {"group": "text_column", "overrides": {"text_column": "clean_review"}, "eligible": True},
    "1-letter tokens": {"group": "token_pattern", "overrides": {"token_pattern": ALL_TOKENS}, "eligible": True},
}


def full_config(overrides: dict | None = None) -> dict:
    """BASE_CONFIG with the given settings replaced."""
    config = {**BASE_CONFIG, **(overrides or {})}
    config["ngram_range"] = tuple(config["ngram_range"])  # JSON stores tuples as lists
    return config


def saved_config(root: Path | str = ".") -> dict:
    """The selected stage-2 settings from outputs/tfidf_config.json (BASE_CONFIG if the file is missing)."""
    path = Path(root) / "outputs" / "tfidf_config.json"
    if not path.exists():
        path = Path(__file__).resolve().parents[1] / "outputs" / "tfidf_config.json"
    if not path.exists():
        return full_config()
    return full_config(json.loads(path.read_text(encoding="utf-8"))["config"])


def make_vectorizer(config: dict) -> TfidfVectorizer:
    """An unfitted TfidfVectorizer for a configuration (text_column is not a vectorizer setting).

    lowercase stays on (a no-op: the text is already lowercase); norm="l2" and
    smooth_idf=True are the scikit-learn defaults. float32 halves the memory and
    file size of the matrices without changing results in any meaningful way.
    """
    return TfidfVectorizer(
        ngram_range=tuple(config["ngram_range"]),
        min_df=config["min_df"],
        max_df=config["max_df"],
        max_features=config["max_features"],
        sublinear_tf=config["sublinear_tf"],
        token_pattern=config["token_pattern"],
        dtype=np.float32,
    )


def probes() -> dict:
    """Fixed linear classifiers used only to compare representations.

    They are not the project's final models (stage 4 tunes those). Both are fast
    and standard for sparse text features; the linear SVM is the primary probe.
    """
    return {
        "linear_svm": LinearSVC(C=1.0, random_state=RANDOM_STATE),
        "logistic_regression": LogisticRegression(solver="liblinear", C=1.0, random_state=RANDOM_STATE),
    }


def _evaluate_fold(texts, y, fit_idx, val_idx, config, fold) -> list[dict]:
    vectorizer = make_vectorizer(config)
    start = time.perf_counter()
    X_fit = vectorizer.fit_transform(texts[fit_idx])  # vocabulary and IDF from this fold's training part only
    vectorizer_seconds = time.perf_counter() - start
    X_val = vectorizer.transform(texts[val_idx])
    rows = []
    for name, probe in probes().items():
        start = time.perf_counter()
        probe.fit(X_fit, y[fit_idx])
        probe_seconds = time.perf_counter() - start
        predicted = probe.predict(X_val)
        rows.append({
            "fold": fold,
            "probe": name,
            "accuracy": accuracy_score(y[val_idx], predicted),
            "f1_macro": f1_score(y[val_idx], predicted, average="macro"),
            "vocab_size": len(vectorizer.vocabulary_),
            "nnz_per_review": X_fit.nnz / X_fit.shape[0],
            "vectorizer_seconds": vectorizer_seconds,
            "probe_seconds": probe_seconds,
        })
    return rows


def cross_validate_config(train: pd.DataFrame, config: dict, n_jobs: int = 1) -> pd.DataFrame:
    """Per-fold scores of one configuration, refitting the vectorizer inside each fold."""
    texts = train[config["text_column"]].to_numpy()
    y = train[LABEL_COLUMN].to_numpy()
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE).split(texts, y)
    results = Parallel(n_jobs=n_jobs)(
        delayed(_evaluate_fold)(texts, y, fit_idx, val_idx, config, fold)
        for fold, (fit_idx, val_idx) in enumerate(folds)
    )
    return pd.DataFrame([row for fold_rows in results for row in fold_rows])


def run_experiments(train: pd.DataFrame, experiments: dict, n_jobs: int = 1, log=print) -> pd.DataFrame:
    """Cross-validate every experiment; one row per configuration, fold and probe."""
    frames = []
    for name, spec in experiments.items():
        start = time.perf_counter()
        folds = cross_validate_config(train, full_config(spec["overrides"]), n_jobs=n_jobs)
        frames.append(folds.assign(config=name, group=spec["group"], eligible=spec["eligible"]))
        primary = folds[folds.probe == PRIMARY_PROBE].accuracy
        log(f"{name:<18} accuracy {primary.mean():.4f} ± {primary.std():.4f}  ({time.perf_counter() - start:.0f}s)")
    return pd.concat(frames, ignore_index=True)


def summarize(fold_results: pd.DataFrame) -> pd.DataFrame:
    """Mean, standard deviation and standard error per configuration and probe."""
    summary = (
        fold_results.groupby(["config", "group", "eligible", "probe"], sort=False)
        .agg(accuracy_mean=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
             f1_macro_mean=("f1_macro", "mean"), vocab_size=("vocab_size", "mean"),
             nnz_per_review=("nnz_per_review", "mean"),
             vectorizer_seconds=("vectorizer_seconds", "mean"), probe_seconds=("probe_seconds", "mean"),
             folds=("fold", "nunique"))
        .reset_index()
    )
    summary["accuracy_se"] = summary.accuracy_std / np.sqrt(summary.folds)
    return summary


def improving_overrides(summary: pd.DataFrame) -> dict:
    """Settings whose best eligible value beat the base by more than one standard error.

    Used to build a combined configuration in a second round, because the
    one-factor-at-a-time design cannot see how improvements interact.
    """
    primary = summary[summary.probe == PRIMARY_PROBE].set_index("config")
    base = primary.loc["base"]
    threshold = base.accuracy_mean + base.accuracy_se
    single_factor = primary.index.isin(list(EXPERIMENTS)) & primary.eligible & (primary.group != "base")
    combined = {}
    for group, rows in primary[single_factor].groupby("group"):
        best = rows.accuracy_mean.idxmax()
        if rows.loc[best, "accuracy_mean"] > threshold:
            combined.update(EXPERIMENTS[best]["overrides"])
    return combined


def select_config(summary: pd.DataFrame) -> str:
    """Selection rule: keep the base unless a change clearly improves it.

    The eligible configuration with the highest mean CV accuracy of the primary
    probe is selected only if it beats the base by more than one standard error
    of the base (the same threshold improving_overrides uses); otherwise "base".
    Smaller differences are within fold-to-fold noise and do not justify a change.
    """
    primary = summary[(summary.probe == PRIMARY_PROBE) & summary.eligible].set_index("config")
    best = primary.accuracy_mean.idxmax()
    base = primary.loc["base"]
    return best if primary.loc[best, "accuracy_mean"] > base.accuracy_mean + base.accuracy_se else "base"


def best_by_mean(summary: pd.DataFrame) -> str:
    """The eligible configuration with the highest mean accuracy, ignoring noise (reported for transparency)."""
    primary = summary[(summary.probe == PRIMARY_PROBE) & summary.eligible]
    return primary.set_index("config").accuracy_mean.idxmax()


def overrides_for(name: str, summary: pd.DataFrame) -> dict:
    """Settings of a named configuration; "combined" is rebuilt from the first-round results."""
    return EXPERIMENTS[name]["overrides"] if name in EXPERIMENTS else improving_overrides(summary)


def feature_table(vectorizer: TfidfVectorizer, X_train) -> pd.DataFrame:
    """One row per matrix column: name, n-gram type, training document frequency and IDF."""
    names = vectorizer.get_feature_names_out()
    doc_freq = np.asarray((X_train > 0).sum(axis=0)).ravel()
    return pd.DataFrame({
        "column": np.arange(len(names)),
        "feature": names,
        "ngram": np.where(pd.Series(names).str.contains(" "), "bigram", "unigram"),
        "doc_freq": doc_freq,
        "idf": vectorizer.idf_,
    })


def fit_and_save(train: pd.DataFrame, test: pd.DataFrame, config: dict, root: Path,
                 selection: dict | None = None) -> dict:
    """Fit on training text only, transform the test text, and save every stage-2 artifact."""
    root = Path(root)
    models_dir, features_dir, outputs_dir = root / "models", root / "data" / "features", root / "outputs"
    for folder in (models_dir, features_dir, outputs_dir):
        folder.mkdir(parents=True, exist_ok=True)

    vectorizer = make_vectorizer(config)
    start = time.perf_counter()
    X_train = vectorizer.fit_transform(train[config["text_column"]])  # the only fit: training data
    fit_seconds = time.perf_counter() - start
    X_test = vectorizer.transform(test[config["text_column"]])

    joblib.dump(vectorizer, models_dir / "tfidf_vectorizer.pkl")
    sparse.save_npz(features_dir / "X_train_tfidf.npz", X_train)
    sparse.save_npz(features_dir / "X_test_tfidf.npz", X_test)
    np.save(features_dir / "y_train.npy", train[LABEL_COLUMN].to_numpy(dtype=np.int8))
    np.save(features_dir / "y_test.npy", test[LABEL_COLUMN].to_numpy(dtype=np.int8))
    features = feature_table(vectorizer, X_train)
    features.to_csv(features_dir / "tfidf_feature_names.csv", index=False)

    record = {
        "config": {**config, "ngram_range": list(config["ngram_range"])},
        "selection": selection or {},
        "vectorizer_class": "sklearn.feature_extraction.text.TfidfVectorizer",
        "norm": "l2",
        "smooth_idf": True,
        "dtype": "float32",
        "fitted_on": "training split only",
        "n_features": int(X_train.shape[1]),
        "n_unigrams": int((features.ngram == "unigram").sum()),
        "n_bigrams": int((features.ngram == "bigram").sum()),
        "train_shape": list(X_train.shape),
        "test_shape": list(X_test.shape),
        "train_density": float(X_train.nnz / np.prod(X_train.shape)),
        "fit_seconds": round(fit_seconds, 1),
        "scikit_learn": sklearn.__version__,
        "artifacts": {
            "vectorizer": "models/tfidf_vectorizer.pkl",
            "X_train": "data/features/X_train_tfidf.npz",
            "X_test": "data/features/X_test_tfidf.npz",
            "y_train": "data/features/y_train.npy",
            "y_test": "data/features/y_test.npy",
            "feature_names": "data/features/tfidf_feature_names.csv",
        },
    }
    (outputs_dir / "tfidf_config.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return {"vectorizer": vectorizer, "X_train": X_train, "X_test": X_test, "features": features, "record": record}


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild the TF-IDF artifacts from outputs/tfidf_config.json.")
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    saved = json.loads((args.root / "outputs" / "tfidf_config.json").read_text(encoding="utf-8"))
    config = full_config(saved["config"])
    train = pd.read_csv(args.root / "data" / "processed" / "train.csv.gz")
    test = pd.read_csv(args.root / "data" / "processed" / "test.csv.gz")
    result = fit_and_save(train, test, config, args.root, saved.get("selection"))
    print(json.dumps({k: result["record"][k] for k in ("n_features", "train_shape", "test_shape")}, indent=2))


if __name__ == "__main__":
    main()
