import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

class MISelector(BaseEstimator, TransformerMixin):
    def __init__(self, k=10000):
        self.k = k

    def fit(self, X, y):
        y = np.asarray(y)
        Xb = X.copy()
        Xb.data[:] = 1
        n = Xb.shape[0]
        n1 = y.sum()
        n0 = n - n1
        df = np.asarray(Xb.sum(axis=0)).ravel()
        a = np.asarray(Xb.T @ y).ravel()
        b = df - a
        c = n1 - a
        d = n0 - b
        eps = 1e-12

        def term(nxy, nx, ny):
            return (nxy / n) * np.log((n * nxy) / (nx * ny + eps) + eps)

        self.scores_ = term(a, df, n1) + term(b, df, n0) + term(c, n - df, n1) + term(d, n - df, n0)
        self.idx_ = np.argsort(self.scores_)[::-1][:self.k]
        return self

    def transform(self, X):
        return X[:, self.idx_]
