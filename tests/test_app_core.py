"""Checks for the app's loader, inference contract and pattern direction."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

import config
import inference
from patterns import discover_patterns, is_filler, strength

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEXTS = ["great wonderful film", "loved it great", "wonderful acting loved",
         "awful boring film", "hated it awful", "boring plot hated"] * 3
Y = np.array([1, 1, 1, 0, 0, 0] * 3)


class IdxSelector:
    """Stand-in for the team's MISelector: fitted idx_, no get_support."""

    def __init__(self, idx):
        self.idx_ = idx

    def transform(self, X):
        return X[:, self.idx_]


class AppCoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=PROJECT_ROOT)
        root = Path(self.tmp.name)
        self.paths = {"BEST_MODEL": root / "m.pkl", "BEST_CONFIG": root / "c.json",
                      "VECTORIZER": root / "v.pkl", "SELECTED_INDICES": root / "idx.npy"}
        self.patch = mock.patch.multiple(config, **self.paths)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def test_separate_artifacts_contributions_match_decision(self):
        vec = TfidfVectorizer().fit(TEXTS)
        X = vec.transform(TEXTS)
        idx = np.array([5, 0, 3, 7])  # deliberately unsorted: column order must be kept
        model = LogisticRegression().fit(X[:, idx], Y)
        joblib.dump(vec, self.paths["VECTORIZER"])
        joblib.dump(model, self.paths["BEST_MODEL"])
        np.save(self.paths["SELECTED_INDICES"], idx)
        self.paths["BEST_CONFIG"].write_text(json.dumps({"k": 4}))

        bundle = inference.load_bundle()
        out = inference.predict(bundle, "A great, wonderful film!")
        self.assertEqual(out["status"], "ok")
        x = vec.transform([config.clean_text("A great, wonderful film!")])[:, idx]
        self.assertEqual(out["label"], model.predict(x)[0])
        self.assertAlmostEqual(out["contributions"]["contribution"].sum() + model.intercept_[0],
                               model.decision_function(x)[0])
        self.assertEqual(inference.predict(bundle, "<br/> 123 !!")["status"], "empty")
        self.assertEqual(inference.predict(bundle, "zebra quantum")["status"], "unknown")
        self.assertTrue(inference.predict(bundle, "great " * 10_000)["truncated"])

        self.paths["BEST_CONFIG"].write_text(json.dumps({"k": 3}))
        with self.assertRaises(ValueError):
            inference.load_bundle()

    def test_selector_with_idx_keeps_mi_order(self):
        vec = TfidfVectorizer().fit(TEXTS)
        sel = IdxSelector(np.array([5, 0, 3, 7]))  # like src.mi_selector.MISelector: idx_ in MI order
        model = LogisticRegression().fit(sel.transform(vec.transform(TEXTS)), Y)
        sel_path = self.paths["SELECTED_INDICES"].with_suffix(".joblib")
        joblib.dump(vec, self.paths["VECTORIZER"])
        joblib.dump(model, self.paths["BEST_MODEL"])
        joblib.dump(sel, sel_path)
        self.paths["BEST_CONFIG"].write_text(json.dumps({"k": 4, "indices_path": str(sel_path)}))

        bundle = inference.load_bundle()
        np.testing.assert_array_equal(bundle.indices, sel.idx_)
        x = sel.transform(vec.transform([config.clean_text("awful boring film")]))
        self.assertAlmostEqual(inference.predict(bundle, "awful boring film")["score"],
                               model.predict_proba(x)[0].max())

    def test_pipeline_without_proba_uses_decision_score(self):
        pipe = make_pipeline(TfidfVectorizer(), SelectKBest(chi2, k=4), LinearSVC()).fit(TEXTS, Y)
        joblib.dump(pipe, self.paths["BEST_MODEL"])
        out = inference.predict(inference.load_bundle(), "awful boring")
        self.assertEqual((out["label"], out["score_kind"]), (0, "decision score"))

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

    def test_results_split_and_model_names(self):
        import pandas as pd
        df = pd.DataFrame({"model": ["LogisticRegression", "LinearSVC", "LogisticRegression", "LogisticRegression"],
                           "k": ["100", "500", "all", "20000"]})
        by_k, base = config.split_results(df, n_features=20_000)
        self.assertEqual(by_k.k.tolist(), [100, 500])
        self.assertEqual(len(base), 2)
        self.assertEqual(config.model_name("LinearSVC"), "Linear SVM")
        self.assertEqual(config.model_name("Some Custom"), "Some Custom")

    def test_strength_is_symmetric_and_zero_safe(self):
        self.assertAlmostEqual(strength(0.3, 0.1)[()], strength(0.1, 0.3)[()])
        self.assertGreater(strength(0.3, 0.1)[()], 2.9)
        self.assertTrue(np.isfinite(strength([0.2, 0.0], [0.0, 0.0])).all())
        self.assertAlmostEqual(strength(0.0, 0.0)[()], 1.0)


if __name__ == "__main__":
    unittest.main()
