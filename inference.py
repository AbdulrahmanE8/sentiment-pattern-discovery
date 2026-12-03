"""Load the trained artifacts and run the inference contract.

raw review -> config.clean_text -> vectorizer.transform -> X[:, selected_idx] -> model

best_model.pkl may be a fitted sklearn Pipeline (vectorizer, optional selector,
estimator) or a bare estimator. In the bare case the vectorizer and selection
are loaded from their own files. Selection may be a .npy index array or a
pickled object: the team MISelector (idx_) or one with get_support().
"""

import json
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

import config

MAX_CHARS = 20_000  # longer reviews are truncated before cleaning


class MissingArtifact(FileNotFoundError):
    pass


def _need(path):
    if not path.exists():
        shown = path.relative_to(config.ROOT) if path.is_relative_to(config.ROOT) else path
        raise MissingArtifact(f"Missing artifact: {shown.as_posix()}")
    return path


def _as_indices(selection):
    if selection is None:
        return None
    if hasattr(selection, "idx_"):  # team MISelector: indices in MI order, which the model's columns follow
        return np.asarray(selection.idx_, dtype=int)
    if hasattr(selection, "get_support"):
        return selection.get_support(indices=True)
    return np.asarray(selection, dtype=int)


@dataclass
class Bundle:
    vectorizer: object
    indices: np.ndarray | None  # None = all vectorizer features
    model: object
    feature_names: np.ndarray  # names of the columns the model sees
    weights: np.ndarray | None  # per-feature contribution weight (positive class)
    best_config: dict


def _weights(model):
    if hasattr(model, "coef_"):
        return np.asarray(model.coef_).ravel()
    if hasattr(model, "feature_log_prob_"):
        return model.feature_log_prob_[1] - model.feature_log_prob_[0]
    return None


def load_bundle() -> Bundle:
    model = joblib.load(_need(config.BEST_MODEL))
    cfg = json.loads(config.BEST_CONFIG.read_text(encoding="utf-8")) if config.BEST_CONFIG.exists() else {}

    if isinstance(model, Pipeline):
        steps = [step for _, step in model.steps]
        if len(steps) > 3:
            raise ValueError(f"Expected vectorizer, optional selector, estimator; got {len(steps)} steps")
        vectorizer, estimator = steps[0], steps[-1]
        indices = _as_indices(steps[1] if len(steps) == 3 else None)
    else:
        vectorizer, estimator = joblib.load(_need(config.VECTORIZER)), model
        sel_path = config.resolve(cfg["indices_path"]) if "indices_path" in cfg else config.SELECTED_INDICES
        _need(sel_path)
        indices = _as_indices(np.load(sel_path) if sel_path.suffix == ".npy" else joblib.load(sel_path))

    if indices is not None and "k" in cfg and len(indices) != int(cfg["k"]):
        # Column order must match training exactly, so refuse to guess a slice.
        raise ValueError(f"best_config k={cfg['k']} but selection has {len(indices)} features")

    names = vectorizer.get_feature_names_out()
    return Bundle(vectorizer, indices, estimator, names if indices is None else names[indices],
                  _weights(estimator), cfg)


def transform(bundle: Bundle, cleaned: list[str]):
    X = bundle.vectorizer.transform(cleaned)
    return X if bundle.indices is None else X[:, bundle.indices]


def predict(bundle: Bundle, text: str) -> dict:
    """Return status, label, confidence and per-term contributions for one review.

    status is "ok", "empty" (nothing left after cleaning) or "unknown" (no
    known vocabulary; the model would only see its intercept).
    """
    truncated = len(text) > MAX_CHARS
    cleaned = config.clean_text(text[:MAX_CHARS])
    if not cleaned.strip():
        return {"status": "empty", "truncated": truncated}
    x = transform(bundle, [cleaned]).tocsr()
    if x.nnz == 0:
        return {"status": "unknown", "truncated": truncated, "cleaned": cleaned}

    label = int(bundle.model.predict(x)[0])
    if hasattr(bundle.model, "predict_proba"):
        score, score_kind = float(bundle.model.predict_proba(x)[0][label]), "probability"
    else:
        score, score_kind = float(bundle.model.decision_function(x)[0]), "decision score"

    contrib = None
    if bundle.weights is not None:
        cols, vals = x.indices, x.data
        contrib = pd.DataFrame({
            "term": bundle.feature_names[cols],
            "tfidf": vals,
            "weight": bundle.weights[cols],
            "contribution": vals * bundle.weights[cols],
        }).sort_values("contribution", key=np.abs, ascending=False, ignore_index=True)

    return {"status": "ok", "truncated": truncated, "cleaned": cleaned, "label": label,
            "score": score, "score_kind": score_kind, "n_terms": int(x.nnz), "contributions": contrib}
