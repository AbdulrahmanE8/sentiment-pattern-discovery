"""DEV STUB: placeholder artifacts for wiring the app and notebook 06.

Quick TF-IDF + MI + LogisticRegression on a 10k training subsample. It writes
the same file names and formats as the real artifacts, but only into the
gitignored models/_dev/ and outputs/_dev/. Its numbers are never reported.

Run from the repo root:  python -m scripts.dev_stub_pipeline
"""

import os
import time

os.environ["ARTIFACTS"] = "dev"  # always write to _dev/, whatever the caller set

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

import config
from patterns import discover_patterns

SUBSAMPLE = 10_000
K_VALUES = [100, 500, 1_000, 5_000]
SCORES = {"accuracy": accuracy_score, "precision": precision_score, "recall": recall_score, "f1": f1_score}


def main():
    assert config.IS_DEV
    for d in (config.MODELS_DIR, config.OUTPUTS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # Training data only; the stub's "validation" split is carved from train.
    train = pd.read_csv(config.TRAIN_CSV, usecols=[config.TEXT_COLUMN, config.LABEL_COLUMN])
    sub = train.sample(n=SUBSAMPLE, random_state=config.RANDOM_STATE)
    fit, val = train_test_split(sub, test_size=0.2, stratify=sub[config.LABEL_COLUMN],
                                random_state=config.RANDOM_STATE)
    y_fit, y_val = fit[config.LABEL_COLUMN].to_numpy(), val[config.LABEL_COLUMN].to_numpy()

    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=20_000)
    X_fit = vec.fit_transform(fit[config.TEXT_COLUMN])
    X_val = vec.transform(val[config.TEXT_COLUMN])
    names = vec.get_feature_names_out()
    joblib.dump(vec, config.VECTORIZER)

    t = time.perf_counter()
    mi = mutual_info_classif(X_fit > 0, y_fit, discrete_features=True, random_state=config.RANDOM_STATE)
    print(f"MI on {X_fit.shape[1]:,} features: {time.perf_counter() - t:.1f}s")
    order = np.argsort(-mi, kind="stable")
    # Same columns the real feature_scores.csv uses here: rank, column, feature, mi.
    pd.DataFrame({"rank": np.arange(1, len(order) + 1), "column": order, "feature": names[order],
                  config.MI_COLUMN: mi[order]}).to_csv(config.FEATURE_SCORES, index=False)

    # Same columns as the real experiment_results.csv. The "cv" and "test" scores are both the
    # stub's validation split: wiring only.
    rows, models = [], {}
    for k in [*K_VALUES, None]:  # None = all features
        idx = order[:k] if k else None
        cols = X_fit if idx is None else X_fit[:, idx]
        t = time.perf_counter()
        model = LogisticRegression(max_iter=1000).fit(cols, y_fit)
        secs = time.perf_counter() - t
        pred = model.predict(X_val if idx is None else X_val[:, idx])
        feature_set = f"mi_k{k}" if k else "tfidf_full"
        row = {"model": "LogisticRegression", "feature_set": feature_set, "n_features": cols.shape[1],
               "params": "{'C': 1.0}"}
        for name, score in SCORES.items():
            row[f"cv_{name}_mean"] = row[f"test_{name}"] = score(y_val, pred)
            row[f"cv_{name}_std"] = 0.0
        rows.append({**row, "train_time_s": secs})
        models[feature_set] = (model, idx)
    results = pd.DataFrame(rows)
    best = results.cv_f1_mean.idxmax()
    results["is_best_by_cv"] = results.index == best
    results.to_csv(config.EXPERIMENT_RESULTS, index=False)

    row = results.loc[best]
    model, idx = models[row.feature_set]
    joblib.dump({"vectorizer": vec, "selected_indices": idx, "model": model, "label_names": ["negative", "positive"],
                 "config": {"model": row.model, "feature_set": row.feature_set, "n_features": int(row.n_features),
                            "params": {"C": 1.0}, "cv_f1_mean": row.cv_f1_mean,
                            "cv_accuracy_mean": row.cv_accuracy_mean, "stub": True}},
                config.BEST_MODEL)

    discover_patterns(X_fit, y_fit, names, mi).to_csv(config.PATTERNS, index=False)
    print(results[["feature_set", "n_features", "cv_f1_mean", "train_time_s"]].to_string(index=False))
    print(f"selected {row.feature_set}; wrote stubs to {config.MODELS_DIR} and {config.OUTPUTS_DIR}")


if __name__ == "__main__":
    main()
