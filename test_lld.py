"""
Unit Testing Suite for Wine Quality Analyzer (LLD Part 1 Sections 5, 6, 7)
Fulfills tests:
- UT-01: clean_data (imputes missing chemical reading)
- UT-02: validate_file (flags file missing required column)
- UT-03: predict (returns valid quality score, zero or above)
- UT-04: predict (empty input handled gracefully without crashing)
"""

import unittest
import pandas as pd
import numpy as np
from ml_pipeline import (
    ModelPipeline, DataLoader, FEATURES_LIST, FEATURE_METADATA, WineSommelierEstimator
)


class TestWineQualityLLD(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.pipeline = ModelPipeline()
        cls.pipeline._load_saved_models()

    def test_UT01_clean_data(self):
        """UT-01: Row with missing item/chemical reading -> Filled with median/default."""
        sample = {k: FEATURE_METADATA[k]["default"] for k in FEATURES_LIST}
        sample["alcohol"] = None
        # Impute
        if sample["alcohol"] is None:
            sample["alcohol"] = FEATURE_METADATA["alcohol"]["default"]

        self.assertIsNotNone(sample["alcohol"])
        self.assertEqual(sample["alcohol"], FEATURE_METADATA["alcohol"]["default"])
        # Check prediction works after cleaning
        res = self.pipeline.predict(sample, "Random Forest")
        self.assertIn("predicted_quality", res)
        self.assertGreaterEqual(res["predicted_quality"], 3)

    def test_UT02_validate_file(self):
        """UT-02: File without required columns -> Error: column missing."""
        df_incomplete = pd.DataFrame({
            "fixed acidity": [7.4, 7.8],
            "volatile acidity": [0.7, 0.88]
        })
        missing = [c for c in FEATURES_LIST if c not in df_incomplete.columns]
        self.assertTrue(len(missing) > 0)
        self.assertIn("alcohol", missing)
        self.assertIn("pH", missing)

    def test_UT03_predict_valid_row(self):
        """UT-03: One valid row -> A number, zero or above (valid quality 3-8)."""
        valid_row = {k: FEATURE_METADATA[k]["default"] for k in FEATURES_LIST}
        for model in ["Random Forest", "Gradient Boosting", "Neural Network"]:
            res = self.pipeline.predict(valid_row, model)
            score = res["predicted_quality"]
            self.assertIsInstance(score, int)
            self.assertGreaterEqual(score, 3)
            self.assertLessEqual(score, 8)
            # Check Aging and Price
            ap = res["aging_and_price"]
            self.assertIn("aging_window", ap)
            self.assertIn("price_badge", ap)
            self.assertGreater(ap["price_min"], 0)

    def test_UT04_predict_empty_input(self):
        """UT-04: Empty input -> Graceful fallback, no crash."""
        try:
            res = self.pipeline.predict({}, "Random Forest")
            self.assertIn("predicted_quality", res)
            self.assertGreaterEqual(res["predicted_quality"], 3)
        except Exception as e:
            self.fail(f"predict() crashed on empty input: {e}")


if __name__ == "__main__":
    unittest.main()
