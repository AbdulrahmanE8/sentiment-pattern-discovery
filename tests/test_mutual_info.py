"""Tests for the Mutual Information stage: formula, ranking, selector, pipeline and artifacts."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_selection import mutual_info_classif
from sklearn.svm import LinearSVC

from src import mutual_info as mi
from src.mi_selector import MISelector, make_pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def random_tfidf(n_rows=400, n_cols=60, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n_rows)
    dense = rng.random((n_rows, n_cols)) * (rng.random((n_rows, n_cols)) < 0.2)
    dense[:, 0] = np.where(y == 1, 0.5, 0.0)          # perfectly predictive term
    dense[:, 1] = np.where(rng.random(n_rows) < 0.5, 0.3, 0.0)  # unrelated to y
    return sparse.csr_matrix(dense), y


class MutualInformationTests(unittest.TestCase):
    def test_matches_scikit_learn_discrete_estimate(self):
        X, y = random_tfidf()
        expected = mutual_info_classif((X > 0).astype(np.int8), y, discrete_features=True)
        np.testing.assert_allclose(mi.mutual_information(X, y), expected, atol=1e-12)

    def test_bounds_and_units(self):
        X, y = random_tfidf()
        h_y = mi.entropy(np.bincount(y) / len(y), base=2)
        scores_bits = mi.mutual_information(X, y, base=2)
        self.assertAlmostEqual(scores_bits[0], h_y, places=10)  # knowing the term removes all uncertainty
        self.assertLess(scores_bits[1], 0.01)                    # independent term: close to zero
        self.assertTrue((scores_bits >= 0).all() and (scores_bits <= h_y + 1e-12).all())

    def test_hand_calculation(self):
        # 8 reviews: term present in 3 negative and 1 positive review.
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        X = sparse.csr_matrix(np.array([[1, 1, 1, 0, 1, 0, 0, 0]], dtype=float).T)
        p_joint = np.array([[3, 1], [1, 3]]) / 8  # rows: present/absent, columns: neg/pos
        h_y = mi.entropy([0.5, 0.5])
        h_y_given_x = 0.5 * mi.entropy([0.75, 0.25]) + 0.5 * mi.entropy([0.25, 0.75])
        direct = sum(p_joint[i, j] * np.log(p_joint[i, j] / (p_joint[i].sum() * p_joint[:, j].sum()))
                     for i in range(2) for j in range(2))
        self.assertAlmostEqual(h_y - h_y_given_x, direct, places=12)
        self.assertAlmostEqual(mi.mutual_information(X, y)[0], direct, places=12)

    def test_ranking_is_stable_for_ties(self):
        np.testing.assert_array_equal(mi.rank_features([0.1, 0.3, 0.1, 0.3]), [1, 3, 0, 2])

    def test_selection_uses_presence_not_weight(self):
        X, y = random_tfidf()
        scaled = X.copy()
        scaled.data *= 7.0
        np.testing.assert_allclose(mi.mutual_information(X, y), mi.mutual_information(scaled, y))


class SelectorTests(unittest.TestCase):
    def test_selector_keeps_top_k_in_rank_order(self):
        X, y = random_tfidf()
        selector = MISelector(k=5).fit(X, y)
        self.assertEqual(selector.idx_[0], 0)
        self.assertEqual(selector.transform(X).shape, (X.shape[0], 5))
        np.testing.assert_array_equal(selector.idx_, mi.rank_features(selector.scores_)[:5])
        self.assertEqual(selector.get_support().sum(), 5)
        self.assertEqual(len(MISelector(k=None).fit(X, y).idx_), X.shape[1])
        with self.assertRaises(ValueError):
            MISelector(k=X.shape[1] + 1).fit(X, y)

    def test_pipeline_fits_vectorizer_and_selector_on_training_text_only(self):
        train = ["great film loved it"] * 6 + ["bad boring film"] * 6
        labels = [1] * 6 + [0] * 6
        pipe = make_pipeline(LinearSVC(random_state=42), k=3, tfidf_config={"min_df": 1})
        pipe.fit(train, labels)
        self.assertNotIn("zebra", pipe.named_steps["tfidf"].vocabulary_)
        self.assertEqual(list(pipe.predict(["loved it", "boring"])), [1, 0])
        self.assertEqual(pipe.named_steps["mi"].transform(pipe.named_steps["tfidf"].transform(["zebra"])).shape, (1, 3))


class ArtifactTests(unittest.TestCase):
    def test_save_artifacts_writes_consistent_files(self):
        X, y = random_tfidf()
        names = np.array([f"t{i}" for i in range(X.shape[1])])
        scores = mi.score_table(X, y, names)
        self.assertEqual(scores.loc[0, "feature"], "t0")
        self.assertTrue((scores.docs_positive + scores.docs_negative == scores.doc_freq).all())
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT) as directory:
            root = Path(directory)
            record = mi.save_artifacts(X, X[:7], scores, root, k_values=(5, 10))
            idx5 = np.load(root / record["configurations"]["5"]["indices"])
            idx10 = np.load(root / record["configurations"]["10"]["indices"])
            np.testing.assert_array_equal(idx10[:5], idx5)  # top-k sets are nested
            X5 = sparse.load_npz(root / record["configurations"]["5"]["X_train"])
            self.assertEqual(abs(X5 - X[:, idx5]).max(), 0)
            self.assertEqual(sparse.load_npz(root / record["configurations"]["10"]["X_test"]).shape, (7, 10))
            selected = pd.read_csv(root / "data" / "features" / "selected_features.csv")
            self.assertEqual(len(selected), 10)
            self.assertEqual(int(selected.in_top_5.sum()), 5)


if __name__ == "__main__":
    unittest.main()
