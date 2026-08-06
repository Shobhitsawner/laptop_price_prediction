"""
Minimal smoke tests for the Laptop Price Predictor.

Run with: pytest test_pipeline.py -v
(or just: python test_pipeline.py)

These aren't exhaustive, but they catch the two failure modes that bit
the original project: (1) pickles that don't load with the installed
library versions, and (2) a train/serve feature mismatch that would
make pipe.predict() blow up or return nonsense.
"""

import pickle

import numpy as np
import pandas as pd

from preprocessing import FEATURE_COLUMNS, build_features, compute_ppi


def test_pickles_load():
    with open("pipe.pkl", "rb") as f:
        pipe = pickle.load(f)
    with open("df.pkl", "rb") as f:
        df = pickle.load(f)
    assert hasattr(pipe, "predict")
    assert isinstance(df, pd.DataFrame)
    assert set(FEATURE_COLUMNS).issubset(df.columns)


def test_build_features_shape():
    raw = pd.read_csv("laptop_data.csv")
    engineered = build_features(raw)
    assert set(FEATURE_COLUMNS + ["Price"]) == set(engineered.columns)
    assert len(engineered) > 1000  # sanity: didn't drop almost everything
    assert engineered.isnull().sum().sum() == 0


def test_compute_ppi():
    ppi = compute_ppi("1920x1080", 15.6)
    assert 130 < ppi < 145  # known-good range for a 15.6" 1080p panel


def test_prediction_is_reasonable():
    with open("pipe.pkl", "rb") as f:
        pipe = pickle.load(f)

    ppi = compute_ppi("1920x1080", 15.6)
    query = np.array([[
        "Dell", "Notebook", 8, 2.1, 0, 0, ppi, "Intel Core i5", 0, 256, "Intel", "Windows",
    ]])
    predicted_price = np.exp(pipe.predict(query)[0])

    # A mid-range Dell notebook should land somewhere in a sane price band,
    # not e.g. negative, zero, or in the millions.
    assert 10_000 < predicted_price < 200_000


if __name__ == "__main__":
    test_pickles_load()
    test_build_features_shape()
    test_compute_ppi()
    test_prediction_is_reasonable()
    print("All smoke tests passed.")
