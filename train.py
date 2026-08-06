"""
Train the Laptop Price Predictor model and export the artifacts
(`pipe.pkl`, `df.pkl`) that `app.py` loads at serving time.

Run this once (or whenever laptop_data.csv changes) with:

    python train.py

It regenerates pipe.pkl / df.pkl using whatever scikit-learn / pandas
versions are installed in your current environment, which avoids the
cross-version pickle incompatibility that the original shipped pickles
had (they were created with scikit-learn ~0.24 and an old pandas, and
fail to load on modern scikit-learn/pandas installs).

The winning model config (RandomForestRegressor) mirrors the best-performing
run from the exploratory notebook (laptop-price-predictor.ipynb).
"""

import pickle

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from preprocessing import FEATURE_COLUMNS, build_features

DATA_PATH = "laptop_data.csv"
DF_OUT_PATH = "df.pkl"
PIPE_OUT_PATH = "pipe.pkl"
RANDOM_STATE = 2

# Indices (within FEATURE_COLUMNS) of the categorical columns to one-hot
# encode: Company, TypeName, Cpu brand, Gpu brand, os.
CATEGORICAL_IDX = [
    FEATURE_COLUMNS.index("Company"),
    FEATURE_COLUMNS.index("TypeName"),
    FEATURE_COLUMNS.index("Cpu brand"),
    FEATURE_COLUMNS.index("Gpu brand"),
    FEATURE_COLUMNS.index("os"),
]


def main() -> None:
    raw_df = pd.read_csv(DATA_PATH)
    engineered_df = build_features(raw_df)

    X = engineered_df[FEATURE_COLUMNS]
    y = np.log(engineered_df["Price"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=RANDOM_STATE
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("col_tnf", OneHotEncoder(sparse_output=False, drop="first", handle_unknown="ignore"), CATEGORICAL_IDX),
        ],
        remainder="passthrough",
    )

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=3,
        max_samples=0.5,
        max_features=0.75,
        max_depth=15,
    )

    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])

    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    print(f"R2 score : {r2_score(y_test, y_pred):.4f}")
    print(f"MAE      : {mean_absolute_error(y_test, y_pred):.4f}  (log-price scale)")

    with open(DF_OUT_PATH, "wb") as f:
        pickle.dump(engineered_df, f)
    with open(PIPE_OUT_PATH, "wb") as f:
        pickle.dump(pipe, f)

    print(f"Saved {DF_OUT_PATH} and {PIPE_OUT_PATH}")


if __name__ == "__main__":
    main()
