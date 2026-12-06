"""Load the trained model bundle and run the inference contract.

raw review -> config.clean_text -> vectorizer.transform -> X[:, selected_indices] -> model

best_model.pkl (notebook 04) is a dict: {vectorizer, selected_indices, model,
label_names, config}. selected_indices is None when the model uses every
vectorizer feature, otherwise an index array in the column order the model
was trained on. config describes the configuration chosen by cross-validation.
"""

from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd

import config

MAX_CHARS = 20_000  # longer reviews are truncated before cleaning


class MissingArtifact(FileNotFoundError):
    pass


def _need(path):
    if not path.exists():
        shown = path.relative_to(config.ROOT) if path.is_relative_to(config.ROOT) else path
        raise MissingArtifact(f"Missing artifact: {shown.as_posix()}")
    return path


@dataclass
class Bundle:
    vectorizer: object
    indices: np.ndarray | None  # None = all vectorizer features
    model: object
    feature_names: np.ndarray  # names of the columns the model sees
    weights: np.ndarray | None  # per-feature contribution weight (positive class)
    best_config: dict  # the CV-selected configuration, as saved with the model


def _weights(model):
    if hasattr(model, "coef_"):
        return np.asarray(model.coef_).ravel()
    if hasattr(model, "feature_log_prob_"):
        return model.feature_log_prob_[1] - model.feature_log_prob_[0]
    return None


def load_bundle() -> Bundle:
    saved = joblib.load(_need(config.BEST_MODEL))
    vectorizer, model = saved["vectorizer"], saved["model"]
    indices = saved.get("selected_indices")
    indices = None if indices is None else np.asarray(indices, dtype=int)  # keep the stored column order

    names = vectorizer.get_feature_names_out()
    if indices is not None:
        names = names[indices]
    if getattr(model, "n_features_in_", len(names)) != len(names):
        # Column order must match training exactly, so refuse to guess.
        raise ValueError(f"Model expects {model.n_features_in_} features but the bundle gives {len(names)}")
    return Bundle(vectorizer, indices, model, names, _weights(model), dict(saved.get("config") or {}))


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
