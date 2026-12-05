"""Scikit-learn transformer that keeps the top-k features by Mutual Information.

Use it inside a Pipeline after the TF-IDF vectorizer so that, during
cross-validation, the vectorizer and the MI ranking are refitted on each
training fold and never see the validation fold:

    from sklearn.svm import LinearSVC
    from src.mi_selector import make_pipeline

    pipe = make_pipeline(LinearSVC(random_state=42), k=1000)
    cross_validate(pipe, train["normalized_review"], train["sentiment"], cv=...)
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from src.mutual_info import mutual_information, rank_features


class MISelector(BaseEstimator, TransformerMixin):
    """Keep the k columns with the highest MI between term presence and the label.

    k=None keeps every column (in MI order). After fit:
      scores_  MI of every input column (nats)
      idx_     selected column indices in MI rank order; transform returns X[:, idx_]
    """

    def __init__(self, k: int | None = 1_000):
        self.k = k

    def fit(self, X, y):
        n_features = X.shape[1]
        if self.k is not None and not 1 <= self.k <= n_features:
            raise ValueError(f"k must be between 1 and {n_features} (or None for all), got {self.k}")
        self.scores_ = mutual_information(X, y)
        ranking = rank_features(self.scores_)
        self.idx_ = ranking if self.k is None else ranking[: self.k]
        self.n_features_in_ = n_features
        return self

    def transform(self, X):
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X.shape[1]} columns; the selector was fitted on {self.n_features_in_}")
        return X[:, self.idx_]

    def get_support(self, indices: bool = False):
        if indices:
            return np.asarray(self.idx_)
        mask = np.zeros(self.n_features_in_, dtype=bool)
        mask[self.idx_] = True
        return mask

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = np.array([f"x{i}" for i in range(self.n_features_in_)], dtype=object)
        return np.asarray(input_features, dtype=object)[self.idx_]


def make_pipeline(classifier, k: int | None, tfidf_config: dict | None = None) -> Pipeline:
    """Raw text -> TF-IDF (stage-2 settings) -> MI top-k -> classifier, all fitted together.

    Fit it on the text column (normalized_review). k=None is the all-features baseline.
    """
    from src import tfidf

    config = tfidf.full_config(tfidf_config or tfidf.saved_config())
    return Pipeline([("tfidf", tfidf.make_vectorizer(config)), ("mi", MISelector(k)), ("clf", classifier)])
