"""Mutual Information scoring and feature selection (stage 3).

Every TF-IDF column is reduced to a binary variable, "the review contains the
term" (weight > 0), and its Mutual Information with the sentiment label is
computed exactly from the 2x2 table of document counts. This is the same
plug-in estimate as scikit-learn's mutual_info_classif(discrete_features=True),
but vectorized over all columns at once. Selection only chooses columns: the
selected columns keep their original TF-IDF weights for model training.

Scores are computed on the training set only. Test matrices are only sliced
with the indices chosen on training data.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import sparse
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC

from src import tfidf

RANDOM_STATE = 42
N_FOLDS = 5
K_VALUES = (100, 500, 1_000, 5_000)                # the plan's configurations; "all" is the baseline
CURVE_K = K_VALUES + (10_000, 20_000, 50_000)       # extra points for the leakage/frequency comparison


def presence_counts(X, y) -> dict:
    """2x2 document counts per column from binary presence (weight > 0).

    n11: reviews containing the term that are positive; n10: containing, negative;
    n01: not containing, positive; n00: not containing, negative.
    """
    y = np.asarray(y).astype(np.int64)
    present = sparse.csr_matrix(X, copy=True)
    present.data = (present.data > 0).astype(np.int64)
    present.eliminate_zeros()
    n = present.shape[0]
    doc_freq = np.asarray(present.sum(axis=0)).ravel()
    n11 = np.asarray(present.T @ y).ravel()
    n10 = doc_freq - n11
    n_pos = int(y.sum())
    return {"n": n, "n_pos": n_pos, "n_neg": n - n_pos, "doc_freq": doc_freq,
            "n11": n11, "n10": n10, "n01": n_pos - n11, "n00": (n - n_pos) - n10}


def entropy(probabilities, base=np.e) -> float:
    """Shannon entropy of a discrete distribution; zero probabilities contribute nothing."""
    p = np.asarray(probabilities, dtype=float)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(base))


def mutual_information(X, y, base=np.e) -> np.ndarray:
    """I(presence of term; label) for every column, in nats by default (base=2 gives bits).

    I(X;Y) = sum over x, y of p(x,y) * log( p(x,y) / (p(x) p(y)) ), with the
    probabilities estimated by document counts. Cells with a zero count add 0.
    """
    c = presence_counts(X, y)
    n = float(c["n"])
    absent = c["n"] - c["doc_freq"]
    cells = ((c["n11"], c["doc_freq"], c["n_pos"]), (c["n10"], c["doc_freq"], c["n_neg"]),
             (c["n01"], absent, c["n_pos"]), (c["n00"], absent, c["n_neg"]))
    mi = np.zeros(len(c["doc_freq"]))
    with np.errstate(divide="ignore", invalid="ignore"):
        for joint, row_total, class_total in cells:
            joint = joint.astype(float)
            term = joint / n * np.log(n * joint / (row_total.astype(float) * class_total))
            mi += np.where(joint > 0, term, 0.0)
    return np.maximum(mi, 0.0) / np.log(base)  # clip floating-point noise just below zero


def rank_features(scores) -> np.ndarray:
    """Column indices from highest to lowest score.

    The sort is stable, so tied scores keep vocabulary (alphabetical) order and
    the ranking is identical on every machine.
    """
    return np.argsort(-np.asarray(scores), kind="stable")


def score_table(X_train, y_train, feature_names) -> pd.DataFrame:
    """One row per feature, sorted by MI rank: scores in nats and bits plus the 2x2 counts."""
    counts = presence_counts(X_train, y_train)
    mi = mutual_information(X_train, y_train)
    ranking = rank_features(mi)
    names = pd.Series(np.asarray(feature_names), dtype=str)
    table = pd.DataFrame({
        "column": np.arange(len(mi)),
        "feature": names,
        "ngram": np.where(names.str.contains(" "), "bigram", "unigram"),
        "mi": mi,
        "mi_bits": mi / np.log(2),
        "doc_freq": counts["doc_freq"],
        "docs_positive": counts["n11"],
        "docs_negative": counts["n10"],
    })
    table = table.iloc[ranking].reset_index(drop=True)
    table.insert(0, "rank", np.arange(1, len(table) + 1))
    return table


def matrix_profile(X) -> dict:
    """Size and sparsity of a feature matrix."""
    nnz_per_row = X.getnnz(axis=1)
    return {
        "features": int(X.shape[1]),
        "nonzeros_per_review": float(nnz_per_row.mean()),
        "density": float(X.nnz / np.prod(X.shape)),
        "reviews_without_features": int((nnz_per_row == 0).sum()),
        "memory_mb": float((X.data.nbytes + X.indices.nbytes + X.indptr.nbytes) / 1e6),
    }


def save_artifacts(X_train, X_test, scores: pd.DataFrame, root: Path, k_values=K_VALUES) -> dict:
    """Write the stage-3 files. Columns of every reduced matrix follow MI rank order."""
    root = Path(root)
    features_dir, outputs_dir = root / "data" / "features", root / "outputs"
    features_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    ranking = scores["column"].to_numpy(dtype=np.int64)
    scores.to_csv(features_dir / "feature_scores.csv", index=False)
    top = scores.head(max(k_values)).copy()
    for k in k_values:
        top[f"in_top_{k}"] = top["rank"] <= k
    top.to_csv(features_dir / "selected_features.csv", index=False)
    np.save(features_dir / "mi_ranking.npy", ranking)

    record = {"ranking": "data/features/mi_ranking.npy", "configurations": {}}
    for k in k_values:
        idx = ranking[:k]
        np.save(features_dir / f"selected_indices_k{k}.npy", idx)
        sparse.save_npz(features_dir / f"X_train_mi_k{k}.npz", X_train[:, idx].tocsr())
        sparse.save_npz(features_dir / f"X_test_mi_k{k}.npz", X_test[:, idx].tocsr())
        record["configurations"][str(k)] = {
            "indices": f"data/features/selected_indices_k{k}.npy",
            "X_train": f"data/features/X_train_mi_k{k}.npz",
            "X_test": f"data/features/X_test_mi_k{k}.npz",
        }
    record["configurations"]["all"] = {
        "indices": None,
        "X_train": "data/features/X_train_tfidf.npz",
        "X_test": "data/features/X_test_tfidf.npz",
    }
    record.update({
        "n_features_total": int(X_train.shape[1]),
        "score": "mutual information between term presence (TF-IDF > 0) and label, nats, training set only",
        "column_order": "MI rank order: column j of X_*_mi_k{k} is ranking[j]",
        "ties": "stable sort, ties keep vocabulary order",
    })
    (outputs_dir / "mi_selection.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


# ---------------------------------------------------------------------------
# Leakage check: selection inside vs outside cross-validation folds
# ---------------------------------------------------------------------------

def _probe():
    return LinearSVC(C=1.0, random_state=RANDOM_STATE)


def _fit_score(X_fit, y_fit, X_val, y_val) -> tuple[float, float]:
    start = time.perf_counter()
    model = _probe().fit(X_fit, y_fit)
    seconds = time.perf_counter() - start
    return accuracy_score(y_val, model.predict(X_val)), seconds


def _fold_run(texts, y, fit_idx, val_idx, fold, config, X_full, global_ranking, k_values, top_n):
    rows = []
    # Leakage-free: the vectorizer and the MI scores see only this fold's training part.
    vectorizer = tfidf.make_vectorizer(config)
    X_fit = vectorizer.fit_transform(texts[fit_idx])
    X_val = vectorizer.transform(texts[val_idx])
    fold_mi = mutual_information(X_fit, y[fit_idx])
    mi_rank = rank_features(fold_mi)
    freq_rank = rank_features(np.asarray((X_fit > 0).sum(axis=0)).ravel())
    n_features = X_fit.shape[1]
    # Leaky: global ranking and vectorizer were computed on all training rows, including this fold's validation part.
    X_full_fit, X_full_val = X_full[fit_idx], X_full[val_idx]

    for k in list(k_values) + ["all"]:
        variants = {}
        if k == "all":
            variants["all features (inside folds)"] = (X_fit, X_val)
        else:
            variants["MI inside folds"] = (X_fit[:, mi_rank[:k]], X_val[:, mi_rank[:k]])
            variants["frequency inside folds"] = (X_fit[:, freq_rank[:k]], X_val[:, freq_rank[:k]])
            variants["MI outside folds (leaky)"] = (X_full_fit[:, global_ranking[:k]], X_full_val[:, global_ranking[:k]])
        for name, (A, B) in variants.items():
            accuracy, seconds = _fit_score(A, y[fit_idx], B, y[val_idx])
            rows.append({"fold": fold, "k": n_features if k == "all" else k, "k_label": str(k),
                         "variant": name, "accuracy": accuracy, "fit_seconds": seconds})
    top_terms = vectorizer.get_feature_names_out()[mi_rank[:top_n]]
    return rows, list(top_terms)


def fold_experiment(train: pd.DataFrame, config: dict, X_full, global_ranking, k_values=CURVE_K, n_jobs=1):
    """Cross-validated accuracy of a fixed LinearSVC for MI and frequency selection.

    Returns (per-fold results, each fold's top-max(K_VALUES) MI terms for the stability check).
    """
    texts = train[config["text_column"]].to_numpy()
    y = train[tfidf.LABEL_COLUMN].to_numpy()
    splits = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE).split(texts, y)
    outputs = Parallel(n_jobs=n_jobs)(
        delayed(_fold_run)(texts, y, fit_idx, val_idx, fold, config, X_full, global_ranking, k_values, max(K_VALUES))
        for fold, (fit_idx, val_idx) in enumerate(splits)
    )
    rows = [row for fold_rows, _ in outputs for row in fold_rows]
    return pd.DataFrame(rows), [terms for _, terms in outputs]


def ranking_stability(fold_top_terms: list[list[str]], global_terms, k_values=K_VALUES) -> pd.DataFrame:
    """Average Jaccard overlap of the top-k term sets between folds, and with the full-training ranking."""
    rows = []
    for k in k_values:
        sets = [set(terms[:k]) for terms in fold_top_terms]
        pairs = [len(a & b) / len(a | b) for i, a in enumerate(sets) for b in sets[i + 1:]]
        full = set(global_terms[:k])
        rows.append({"k": k, "mean_jaccard_between_folds": float(np.mean(pairs)),
                     "min_jaccard_between_folds": float(np.min(pairs)),
                     "mean_overlap_with_full_ranking": float(np.mean([len(s & full) / k for s in sets])),
                     "in_every_fold": len(set.intersection(*sets))})
    return pd.DataFrame(rows)
