"""DEV STUB: placeholder artifacts for wiring the app and notebook 06.

Quick TF-IDF + MI + LogisticRegression on a 10k training subsample. It writes
the same file names and formats as the real artifacts, but only into the
gitignored models/_dev/ and outputs/_dev/. Its numbers are never reported.

Run from the repo root:  python -m scripts.dev_stub_pipeline
"""

import json
import os
import time

os.environ["ARTIFACTS"] = "dev"  # always write to _dev/, whatever the caller set

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

import config
from patterns import discover_patterns

SUBSAMPLE = 10_000
K_VALUES = [100, 500, 1_000, 5_000]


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
    scores = pd.DataFrame({"feature": names[order], config.MI_COLUMN: mi[order]})

    rows, models = [], {}
    for k in K_VALUES:
        idx = order[:k]
        t = time.perf_counter()
        model = LogisticRegression(max_iter=1000).fit(X_fit[:, idx], y_fit)
        secs = time.perf_counter() - t
        pred = model.predict(X_val[:, idx])
        rows.append({"model": "LogisticRegression", "k": k, "accuracy": accuracy_score(y_val, pred),
                     "f1": f1_score(y_val, pred), "train_time_s": secs})
        models[k] = (model, idx, pred)
    # All-features baseline (no selection), k = "all".
    t = time.perf_counter()
    pred = LogisticRegression(max_iter=1000).fit(X_fit, y_fit).predict(X_val)
    rows.append({"model": "LogisticRegression", "k": "all", "accuracy": accuracy_score(y_val, pred),
                 "f1": f1_score(y_val, pred), "train_time_s": time.perf_counter() - t})
    results = pd.DataFrame(rows)
    results.to_csv(config.EXPERIMENT_RESULTS, index=False)

    selected = results[results.k != "all"]
    best_k = int(selected.loc[selected["f1"].idxmax(), "k"])
    model, idx, pred = models[best_k]
    joblib.dump(model, config.BEST_MODEL)
    joblib.dump(idx, config.SELECTED_INDICES)  # same file name as the real selector; the loader takes both
    # Same formats as PR #2: mi_scores.csv (feature, mi, selected), selected_features.csv (feature, MI order).
    scores.assign(selected=scores.feature.isin(names[idx])).to_csv(config.FEATURE_SCORES, index=False)
    pd.DataFrame({"feature": names[idx]}).to_csv(config.FEATURES_DIR / "selected_features.csv", index=False)
    config.BEST_CONFIG.write_text(json.dumps({
        "model": "LogisticRegression", "k": best_k,
        "indices_path": config.SELECTED_INDICES.relative_to(config.ROOT).as_posix(), "stub": True,
    }, indent=2), encoding="utf-8")
    config.CONFUSION_MATRIX.write_text(json.dumps({
        "labels": [0, 1], "matrix": confusion_matrix(y_val, pred, labels=[0, 1]).tolist(),
    }), encoding="utf-8")

    discover_patterns(X_fit, y_fit, names, mi).to_csv(config.PATTERNS, index=False)
    print(results.to_string(index=False))
    print(f"best k={best_k}; wrote stubs to {config.MODELS_DIR} and {config.OUTPUTS_DIR}")


if __name__ == "__main__":
    main()
