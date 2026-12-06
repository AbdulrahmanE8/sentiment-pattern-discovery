"""Checks for the app's loader, inference contract and pattern direction."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

import config
import inference
from patterns import discover_patterns, is_filler, strength

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEXTS = ["great wonderful film", "loved it great", "wonderful acting loved",
         "awful boring film", "hated it awful", "boring plot hated"] * 3
Y = np.array([1, 1, 1, 0, 0, 0] * 3)


class AppCoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=PROJECT_ROOT)
        self.path = Path(self.tmp.name) / "best_model.pkl"
        self.patch = mock.patch.object(config, "BEST_MODEL", self.path)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def save(self, vec, estimator, idx, **cfg):
        """Same dict layout as notebook 04's best_model.pkl."""
        joblib.dump({"vectorizer": vec, "selected_indices": idx, "model": estimator,
                     "label_names": ["negative", "positive"], "config": cfg}, self.path)

    def test_all_features_bundle_contributions_match_decision(self):
        vec = TfidfVectorizer().fit(TEXTS)
        model = LinearSVC().fit(vec.transform(TEXTS), Y)
        self.save(vec, model, None, model="LinearSVM", feature_set="tfidf_full", n_features=len(vec.vocabulary_))

        bundle = inference.load_bundle()
        self.assertIsNone(bundle.indices)
        self.assertEqual(bundle.best_config["feature_set"], "tfidf_full")
        out = inference.predict(bundle, "A great, wonderful film!")
        x = vec.transform([config.clean_text("A great, wonderful film!")])
        self.assertEqual((out["status"], out["score_kind"]), ("ok", "decision score"))
        self.assertEqual(out["label"], model.predict(x)[0])
        self.assertAlmostEqual(out["contributions"]["contribution"].sum() + model.intercept_[0],
                               model.decision_function(x)[0])
        self.assertEqual(inference.predict(bundle, "<br/> 123 !!")["status"], "empty")
        self.assertEqual(inference.predict(bundle, "zebra quantum")["status"], "unknown")
        self.assertTrue(inference.predict(bundle, "great " * 10_000)["truncated"])

    def test_selected_indices_keep_stored_order(self):
        vec = TfidfVectorizer().fit(TEXTS)
        idx = np.array([5, 0, 3, 7])  # unsorted, like MI-rank order: column order must be kept
        model = LogisticRegression().fit(vec.transform(TEXTS)[:, idx], Y)
        self.save(vec, model, idx)

        bundle = inference.load_bundle()
        np.testing.assert_array_equal(bundle.indices, idx)
        np.testing.assert_array_equal(bundle.feature_names, vec.get_feature_names_out()[idx])
        x = vec.transform([config.clean_text("awful boring film")])[:, idx]
        self.assertAlmostEqual(inference.predict(bundle, "awful boring film")["score"],
                               model.predict_proba(x)[0].max())

    def test_feature_count_mismatch_is_refused(self):
        vec = TfidfVectorizer().fit(TEXTS)
        model = LogisticRegression().fit(vec.transform(TEXTS)[:, [5, 0, 3, 7]], Y)
        self.save(vec, model, np.array([5, 0, 3]))
        with self.assertRaises(ValueError):
            inference.load_bundle()

    def test_missing_artifact_is_reported(self):
        with self.assertRaises(inference.MissingArtifact):
            inference.load_bundle()

    def test_pattern_direction_from_training_rates(self):
        vec = TfidfVectorizer(ngram_range=(1, 2)).fit(TEXTS)
        names = vec.get_feature_names_out()
        df = discover_patterns(vec.transform(TEXTS), Y, names, np.ones(len(names))).set_index("feature")
        self.assertEqual(df.loc["great", "direction"], "positive")
        self.assertEqual(df.loc["awful", "direction"], "negative")
        self.assertEqual(df.loc["great wonderful", "ngram"], "bigram")
        self.assertAlmostEqual(df.loc["great", "p_neg"], 0.0)

    def test_filler_terms_keep_negation_and_sentiment_words(self):
        self.assertTrue(is_filler("the"))
        self.assertTrue(is_filler("and the"))
        self.assertFalse(is_filler("not"))
        self.assertFalse(is_filler("very"))
        self.assertFalse(is_filler("not a"))
        self.assertFalse(is_filler("the worst"))

    def test_results_split_and_labels(self):
        df = pd.DataFrame({"model": ["LinearSVM"] * 3, "feature_set": ["mi_k100", "mi_k5000", "tfidf_full"],
                           "n_features": [100, 5000, 20_000]})
        selected, full = config.split_results(df, n_vocab=20_000)
        self.assertEqual(selected.n_features.tolist(), [100, 5000])
        self.assertEqual(full.feature_set.tolist(), ["tfidf_full"])
        self.assertEqual(config.model_name("LinearSVM"), "Linear SVM")
        self.assertEqual(config.model_name("Some Custom"), "Some Custom")
        self.assertEqual(config.metric_label("test_f1"), "Test F1")
        self.assertEqual(config.metric_label("cv_accuracy_mean"), "CV accuracy")
        self.assertEqual(config.metric_label("cv_f1_std"), "CV F1 std")

    def test_strength_is_symmetric_and_zero_safe(self):
        self.assertAlmostEqual(strength(0.3, 0.1)[()], strength(0.1, 0.3)[()])
        self.assertGreater(strength(0.3, 0.1)[()], 2.9)
        self.assertTrue(np.isfinite(strength([0.2, 0.0], [0.0, 0.0])).all())
        self.assertAlmostEqual(strength(0.0, 0.0)[()], 1.0)


if __name__ == "__main__":
    unittest.main()
