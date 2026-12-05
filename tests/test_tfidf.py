"""Tests for the TF-IDF stage: formula, tokenization, fold refitting and leakage."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src import tfidf

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def toy_split(n_per_class=10):
    """Small labeled reviews; the test half contains a word ("zebra") never seen in training."""
    rows = []
    for i in range(n_per_class):
        rows.append({"normalized_review": f"a great film i loved it truly great story{i}", "sentiment": 1})
        rows.append({"normalized_review": f"not a good film boring and bad plot{i}", "sentiment": 0})
    train = pd.DataFrame(rows)
    test = pd.DataFrame([
        {"normalized_review": "zebra great film", "sentiment": 1},
        {"normalized_review": "zebra bad plot", "sentiment": 0},
    ])
    return train.assign(clean_review=train.normalized_review), test.assign(clean_review=test.normalized_review)


class TfidfFormulaTests(unittest.TestCase):
    def test_manual_formula_matches_scikit_learn(self):
        docs = ["good good movie", "bad movie", "good plot"]
        config = tfidf.full_config({"ngram_range": (1, 1), "min_df": 1})
        vectorizer = tfidf.make_vectorizer(config)
        X = vectorizer.fit_transform(docs).toarray()
        vocab = vectorizer.get_feature_names_out()
        n = len(docs)
        counts = np.array([[doc.split().count(term) for term in vocab] for doc in docs], dtype=float)
        tf = np.where(counts > 0, 1 + np.log(np.where(counts > 0, counts, 1)), 0)  # sublinear tf
        df = (counts > 0).sum(axis=0)
        idf = np.log((1 + n) / (1 + df)) + 1  # smooth idf
        manual = tf * idf
        manual /= np.linalg.norm(manual, axis=1, keepdims=True)  # l2 normalization
        np.testing.assert_allclose(X, manual, rtol=1e-6)

    def test_token_patterns_and_negation_bigrams(self):
        text = ["not a good film i think"]
        default = tfidf.make_vectorizer(tfidf.full_config({"min_df": 1})).fit(text).vocabulary_
        keep_all = tfidf.make_vectorizer(tfidf.full_config({"min_df": 1, "token_pattern": tfidf.ALL_TOKENS})).fit(text).vocabulary_
        self.assertIn("not good", default)  # one-letter "a" dropped before bigrams are formed
        self.assertNotIn("a", default)
        self.assertIn("not a", keep_all)
        self.assertIn("a good", keep_all)
        self.assertNotIn("not good", keep_all)


class TfidfWorkflowTests(unittest.TestCase):
    def test_cross_validation_refits_vectorizer_inside_each_fold(self):
        train, _ = toy_split()
        config = tfidf.full_config({"min_df": 1})
        folds = tfidf.cross_validate_config(train, config)
        self.assertEqual(len(folds), tfidf.N_FOLDS * len(tfidf.probes()))
        full_vocab = len(tfidf.make_vectorizer(config).fit(train.normalized_review).vocabulary_)
        # Each fold drops the unique "story<i>"/"plot<i>" words of its validation reviews.
        self.assertTrue((folds.vocab_size < full_vocab).all())

    def test_selection_ignores_reference_configurations(self):
        summary = pd.DataFrame({
            "config": ["base", "ngram=(1,3)", "min_df=2"],
            "group": ["base", "ngram_range", "min_df"],
            "eligible": [True, False, True],
            "probe": tfidf.PRIMARY_PROBE,
            "accuracy_mean": [0.90, 0.95, 0.91],
            "accuracy_se": [0.001, 0.001, 0.001],
        })
        self.assertEqual(tfidf.select_config(summary), "min_df=2")
        self.assertEqual(tfidf.improving_overrides(summary), {"min_df": 2})

    def test_selection_keeps_base_when_gain_is_within_noise(self):
        summary = pd.DataFrame({
            "config": ["base", "min_df=2"],
            "group": ["base", "min_df"],
            "eligible": [True, True],
            "probe": tfidf.PRIMARY_PROBE,
            "accuracy_mean": [0.9134, 0.9139],
            "accuracy_se": [0.0015, 0.0016],
        })
        self.assertEqual(tfidf.best_by_mean(summary), "min_df=2")
        self.assertEqual(tfidf.select_config(summary), "base")
        self.assertEqual(tfidf.improving_overrides(summary), {})

    def test_fit_and_save_uses_training_vocabulary_only(self):
        train, test = toy_split()
        config = tfidf.full_config({"min_df": 1})
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT) as directory:
            root = Path(directory)
            result = tfidf.fit_and_save(train, test, config, root)
            self.assertNotIn("zebra", result["vectorizer"].vocabulary_)
            self.assertEqual(result["X_test"].shape, (2, result["X_train"].shape[1]))
            self.assertEqual(result["X_train"].dtype, np.float32)
            for path in result["record"]["artifacts"].values():
                self.assertTrue((root / path).exists(), path)
            saved = json.loads((root / "outputs" / "tfidf_config.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["fitted_on"], "training split only")
            self.assertEqual(tfidf.full_config(saved["config"]), config)


if __name__ == "__main__":
    unittest.main()
