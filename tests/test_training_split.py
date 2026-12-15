import unittest

import numpy as np
import pandas as pd

from src.config import FEATURES, TARGET
from src.split_scale import fit_scaler, oversample, split_dataset, transform


class TrainingSplitTest(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame({name: np.arange(100) + i for i, name in enumerate(FEATURES)})
        self.data[TARGET] = [0] * 75 + [1] * 25

    def test_stratified_partitions_are_disjoint_and_reproducible(self):
        partitions = split_dataset(self.data)
        replay = split_dataset(self.data)
        self.assertEqual([len(part) for part in partitions], [60, 20, 20])
        indices = [set(part.index) for part in partitions]
        self.assertEqual(set.union(*indices), set(self.data.index))
        for left, right in ((0, 1), (0, 2), (1, 2)):
            self.assertFalse(indices[left] & indices[right])
        for partition, duplicate in zip(partitions, replay):
            self.assertAlmostEqual(partition[TARGET].mean(), 0.25)
            self.assertTrue(partition.index.equals(duplicate.index))

    def test_scaler_and_oversampling_do_not_refit_on_held_out_rows(self):
        train, validation, test = split_dataset(self.data)
        scaler = fit_scaler(train)
        expected_mean = train[FEATURES].mean().to_numpy()
        np.testing.assert_allclose(scaler.mean_, expected_mean)
        x_train, y_train = transform(train, scaler)
        x_balanced, y_balanced = oversample(x_train, y_train)
        self.assertEqual(len(x_balanced), 90)
        np.testing.assert_array_equal(np.bincount(y_balanced), [45, 45])
        for held_out in (validation, test):
            x, y = transform(held_out, scaler)
            self.assertEqual(x.shape, (20, len(FEATURES)))
            np.testing.assert_array_equal(y, held_out[TARGET].to_numpy())
            np.testing.assert_allclose(x, (held_out[FEATURES].to_numpy() - expected_mean) / scaler.scale_)
        np.testing.assert_allclose(scaler.mean_, expected_mean)
