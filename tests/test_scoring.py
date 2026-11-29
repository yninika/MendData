"""Unit tests for QualityScorer."""

import unittest
from types import MappingProxyType

import numpy as np
import pandas as pd

from MendData.scoring import QualityScorer


class TestQualityScorer(unittest.TestCase):

    def setUp(self):
        self.scorer = QualityScorer()

    def test_default_weights(self):
        self.assertEqual(
            self.scorer.weights,
            {
                "completeness": 0.40,
                "uniqueness": 0.30,
                "validity": 0.30
            }
        )

    def test_weights_returns_copy(self):
        weights = self.scorer.weights
        weights["completeness"] = 0.99
        self.assertEqual(self.scorer.weights["completeness"], 0.40)

    def test_custom_weights(self):
        scorer = QualityScorer({
            "completeness": 0.50,
            "uniqueness": 0.30,
            "validity": 0.20
        })
        self.assertEqual(scorer.weights["completeness"], 0.50)

    def test_numpy_weights(self):
        scorer = QualityScorer({
            "completeness": np.float64(0.40),
            "uniqueness": np.float64(0.30),
            "validity": np.float64(0.30)
        })
        self.assertEqual(scorer.weights["validity"], 0.30)

    def test_mapping_weights(self):
        weights = MappingProxyType({
            "completeness": 0.40,
            "uniqueness": 0.30,
            "validity": 0.30
        })
        scorer = QualityScorer(weights)
        self.assertIsInstance(scorer.weights, dict)

    def test_weights_must_sum_to_one(self):
        with self.assertRaises(ValueError):
            QualityScorer({
                "completeness": 0.50,
                "uniqueness": 0.30,
                "validity": 0.30
            })

    def test_invalid_weight_keys(self):
        with self.assertRaises(ValueError):
            QualityScorer({
                "completeness": 0.50,
                "uniqueness": 0.50
            })

    def test_negative_weights(self):
        with self.assertRaises(ValueError):
            QualityScorer({
                "completeness": 0.50,
                "uniqueness": 0.60,
                "validity": -0.10
            })

    def test_boolean_weight_rejected(self):
        with self.assertRaises(TypeError):
            QualityScorer({
                "completeness": True,
                "uniqueness": 0.30,
                "validity": 0.30
            })

    def test_non_mapping_weights(self):
        with self.assertRaises(TypeError):
            QualityScorer([0.40, 0.30, 0.30])

    def test_perfect_dataset(self):
        data = pd.DataFrame({
            "Name": ["Althea", "Kent", "Ralph"],
            "Age": [18, 20, 22]
        })
        self.assertEqual(self.scorer.score(data), 100.0)

    def test_empty_dataframe(self):
        data = pd.DataFrame()
        self.assertEqual(self.scorer.score(data), 0.0)

    def test_missing_values(self):
        data = pd.DataFrame({
            "Name": ["Althea", None],
            "Age": [18, 20]
        })
        result = self.scorer.breakdown(data)
        self.assertLess(result["completeness"], 100.0)

    def test_duplicate_rows(self):
        data = pd.DataFrame({
            "Name": ["Althea", "Althea"],
            "Age": [18, 18]
        })
        result = self.scorer.breakdown(data)
        self.assertLess(result["uniqueness"], 100.0)

    def test_boolean_columns_excluded(self):
        data = pd.DataFrame({
            "Active": [True, False, True]
        })
        result = self.scorer.breakdown(data)
        self.assertEqual(result["validity"], 100.0)

    def test_zero_iqr(self):
        data = pd.DataFrame({
            "Age": [10, 10, 10, 100]
        })
        result = self.scorer.breakdown(data)
        self.assertEqual(result["validity"], 100.0)

    def test_no_numeric_columns(self):
        data = pd.DataFrame({
            "Name": ["Althea", "Kent", "Ralph"]
        })
        result = self.scorer.breakdown(data)
        self.assertEqual(result["validity"], 100.0)

    def test_invalid_input(self):
        with self.assertRaises(TypeError):
            self.scorer.score([1, 2, 3])

    def test_score_rounding(self):
        data = pd.DataFrame({
            "Name": ["Althea", "Kent", None],
            "Age": [18, 20, 22]
        })
        result = self.scorer.score(data)
        self.assertEqual(result, round(result, 1))

    def test_compare(self):
        before = pd.DataFrame({
            "Name": ["Althea", None],
            "Age": [18, 20]
        })
        after = pd.DataFrame({
            "Name": ["Althea", "Kent"],
            "Age": [18, 20]
        })
        result = self.scorer.compare(before, after)
        self.assertEqual(set(result.keys()), {"before", "after", "change"})
        self.assertGreater(result["change"], 0)

    def test_repr(self):
        self.assertIn("QualityScorer", repr(self.scorer))


if __name__ == "__main__":
    unittest.main()
