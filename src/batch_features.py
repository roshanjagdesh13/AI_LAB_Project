"""Validate uploaded batch features before calling the scaler or model."""
import numpy as np
import pandas as pd

from src.config import FEATURES


def batch_features(frame):
    """Return numeric features in model order and a mask of invalid rows."""
    features = frame.loc[:, FEATURES].apply(pd.to_numeric, errors="coerce")
    finite = np.isfinite(features.to_numpy(dtype=float, na_value=np.nan))
    invalid = pd.Series(~finite.all(axis=1), index=frame.index)
    return features, invalid
