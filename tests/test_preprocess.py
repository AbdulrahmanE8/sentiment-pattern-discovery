"""Smoke tests for the IMDb preprocessing workflow."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.preprocess import clean_review, encode_labels, normalize_review

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class PreprocessWorkflowTests(unittest.TestCase):
    def test_label_validation_and_negation_contractions(self):
        self.assertEqual(encode_labels(pd.Series(['pos', 'negative', '1', '0'])).tolist(), [1, 0, 1, 0])
        with self.assertRaises(ValueError):
            encode_labels(pd.Series(['neutral']))
        self.assertEqual(normalize_review("I won't, can't, shouldn't, and cannot"),
                         'i will not can not should not and can not')

    def test_negations_and_phrase_representation(self):
        text = "<br>It isn't good and can't work, but never terrible! https://example.com"
        normalized = normalize_review(text)
        self.assertIn('is not good', normalized)
        self.assertIn('can not work', normalized)
        self.assertIn('not good', clean_review(text))
        self.assertIn('never', clean_review(text))
        self.assertNotIn('example', normalized)
        self.assertIn('good and', normalized)

    def test_accents_apostrophes_and_apostropheless_negations(self):
        self.assertEqual(normalize_review('Amélie at the café'), 'amelie at the cafe')
        self.assertIn('not', normalize_review('I dont like it').split())
        self.assertIn('not', clean_review('I cant recommend it').split())
        self.assertIn('aint', clean_review("It ain't good").split())
        self.assertNotIn("'", normalize_review("I've seen the movie's ending"))
        self.assertIn('very', clean_review('not very good').split())
        self.assertNotIn('http', normalize_review('website http video google com').split())

    def test_csv_workflow_preserves_negation_and_creates_stratified_outputs(self):
        reviews = []
        for index in range(10):
            suffix = chr(ord('a') + index)
            reviews.append({"review": f"<br />I do not hate this excellent film title{suffix}", "sentiment": "positive"})
            reviews.append({"review": f"Never watch this terrible movie title{suffix}; https://example.com", "sentiment": "negative"})
        reviews.append(reviews[0].copy())
        reviews.append({"review": "I do not hate this excellent film titlea!", "sentiment": "positive"})
        reviews.append({"review": None, "sentiment": "negative"})
        # Keep temporary artifacts under the repository so restricted CI sandboxes
        # that disallow the system temp directory can still run this test.
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT) as directory:
            root = Path(directory)
            source = root / "reviews.csv"
            pd.DataFrame(reviews).to_csv(source, index=False)
            command = [
                sys.executable, "src/preprocess.py", "--input", str(source),
                "--processed-dir", str(root / "processed"), "--output-dir", str(root / "outputs"),
            ]
            subprocess.run(command, cwd=PROJECT_ROOT, check=True, capture_output=True, text=True)
            train = pd.read_csv(root / "processed" / "train.csv")
            test = pd.read_csv(root / "processed" / "test.csv")
            compressed_train = pd.read_csv(root / "processed" / "train.csv.gz")
            compressed_test = pd.read_csv(root / "processed" / "test.csv.gz")
            pd.testing.assert_frame_equal(train, compressed_train)
            pd.testing.assert_frame_equal(test, compressed_test)
            summary = json.loads((root / "outputs" / "eda_summary.json").read_text(encoding="utf-8"))

            self.assertEqual((len(train), len(test)), (16, 4))
            self.assertEqual(set(train["sentiment"]), {0, 1})
            self.assertTrue(train["clean_review"].str.contains("not|never", regex=True).any())
            self.assertEqual(summary["random_state"], 42)
            self.assertEqual(summary['missing_rows'], 1)
            self.assertEqual(summary['duplicates_removed'], 1)
            self.assertEqual(summary['normalized_duplicates_removed'], 1)
            self.assertTrue((root / "outputs" / "sentiment_distribution.png").exists())
            self.assertTrue((root / "outputs" / "preprocessing_report.md").exists())
            self.assertTrue(set(train['review']).isdisjoint(set(test['review'])))
            self.assertTrue(set(train['normalized_review']).isdisjoint(set(test['normalized_review'])))
            self.assertEqual(test['sentiment'].value_counts().to_dict(), {0: 2, 1: 2})
            self.assertIn('normalized_review', train.columns)


if __name__ == "__main__":
    unittest.main()
