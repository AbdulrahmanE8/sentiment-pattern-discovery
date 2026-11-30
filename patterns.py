"""Pattern direction from class occurrence rates. Training data only.

MI says how informative a term is, not which class it points to. Direction comes
from comparing how often the term appears in positive vs negative reviews.
"""

import numpy as np
import pandas as pd

from src.preprocess import STOP_WORDS

EPS = 1e-3  # smoothing for the rate ratio, so terms absent from one class stay finite


def discover_patterns(X_train, y_train, feature_names, mi_scores) -> pd.DataFrame:
    """One row per feature: MI, class rates, direction, n-gram type, support.

    X_train is the TF-IDF matrix of the training set (only presence is used),
    y_train holds 0/1 labels, mi_scores aligns with feature_names.
    """
    y = np.asarray(y_train)
    present = X_train > 0
    p_pos = np.asarray(present[y == 1].mean(axis=0)).ravel()
    p_neg = np.asarray(present[y == 0].mean(axis=0)).ravel()
    names = pd.Series(feature_names, dtype=str)
    return pd.DataFrame({
        "feature": names,
        "mi_score": np.asarray(mi_scores, dtype=float),
        "p_pos": p_pos,
        "p_neg": p_neg,
        "diff": p_pos - p_neg,
        "ratio": (p_pos + EPS) / (p_neg + EPS),
        "direction": np.where(p_pos > p_neg, "positive", "negative"),
        "ngram": np.where(names.str.contains(" "), "bigram", "unigram"),
        "support": np.asarray(present.mean(axis=0)).ravel(),
    }).sort_values("mi_score", ascending=False, ignore_index=True)


def is_filler(term: str) -> bool:
    """True for a unigram stop word or a bigram made only of stop words.

    Uses the repo's STOP_WORDS, which already keeps negation and sentiment
    words (not, no, very, but, ...), so "not" and "not good" are never filler.
    Display only: the features and the model are unchanged.
    """
    return all(token in STOP_WORDS for token in term.split())


def strength(p_pos, p_neg):
    """How many times more often a term appears in its own direction: max(p_pos/p_neg, p_neg/p_pos).

    Smoothed with EPS, so a term absent from one class stays finite instead of dividing by zero.
    """
    ratio = (np.asarray(p_pos, dtype=float) + EPS) / (np.asarray(p_neg, dtype=float) + EPS)
    return np.maximum(ratio, 1 / ratio)
