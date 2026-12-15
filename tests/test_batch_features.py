import unittest
from io import StringIO

import pandas as pd

from src.batch_features import batch_features
from src.config import FEATURES


class BatchFeaturesTest(unittest.TestCase):
    def test_rows_with_nonfinite_missing_or_invalid_values_are_flagged(self):
        measurements = ["0.5", "inf", "-Infinity", "not a number", "", "2.5"]
        rows = [",".join([measurement, *(["1"] * (len(FEATURES) - 1))])
                for measurement in measurements]
        frame = pd.read_csv(StringIO("\n".join([",".join(FEATURES), *rows])))

        features, invalid = batch_features(frame)

        self.assertEqual(invalid.tolist(), [False, True, True, True, True, False])
        self.assertEqual(features.loc[~invalid].index.tolist(), [0, 5])
        self.assertEqual(features.loc[~invalid, FEATURES[0]].tolist(), [0.5, 2.5])

    def test_features_are_in_model_order_and_extra_columns_are_ignored(self):
        frame = pd.DataFrame({feature: [i] for i, feature in enumerate(FEATURES)})
        shuffled = frame.loc[:, list(reversed(FEATURES))].assign(source="extra")

        features, invalid = batch_features(shuffled)

        self.assertEqual(features.columns.tolist(), FEATURES)
        self.assertEqual(features.iloc[0].tolist(), list(range(len(FEATURES))))
        self.assertFalse(invalid.any())

    def test_header_only_csv_produces_no_predictable_rows(self):
        features, invalid = batch_features(pd.DataFrame(columns=FEATURES))

        self.assertTrue(features.loc[~invalid].empty)
        self.assertTrue(invalid.empty)
