# Laptop Price Predictor

Predicts a laptop's price from its specs (brand, RAM, CPU, GPU, storage,
screen, etc.) using a scikit-learn regression pipeline served through a
Streamlit UI.

## What changed from the original version

The original repo shipped `pipe.pkl` / `df.pkl` pickled with scikit-learn
~0.24 and an old pandas. Loading them with any current scikit-learn/pandas
fails outright:

```
ValueError: node array from the pickle has an incompatible dtype...
ModuleNotFoundError: No module named 'pandas.core.indexes.numeric'
```

This version fixes that and a few other issues:

- **`requirements.txt`** now lists real, installable, pinned packages
  (`scikit-learn` instead of the deprecated `sklearn` PyPI shim; added
  missing `pandas`/`numpy`).
- **`preprocessing.py`** is a new module holding the feature-engineering
  logic that used to live only inside notebook cells. `train.py` and
  `app.py` both import it, so training and serving can't drift apart.
- **Fixed a real bug** in the memory-parsing step: `df["second"].fillna("0",
  inplace=True)` on a derived Series is a silent no-op under pandas'
  Copy-on-Write semantics (pandas 2.x+) and used to crash downstream with
  `TypeError: argument of type 'float' is not iterable`. Replaced with an
  explicit reassignment.
- **`train.py`** is a standalone script that regenerates `pipe.pkl` /
  `df.pkl` from `laptop_data.csv` using whatever library versions you have
  installed, instead of shipping possibly-stale binary pickles.
- **`app.py`**: renamed the `type` variable (was shadowing the Python
  builtin), added error handling around loading the pickles and around
  prediction, sorted dropdown options, added min/max bounds to the weight
  input, and documented that the model predicts `log(price)` so the app
  must `exp()` the result.
- **`test_pipeline.py`**: a few smoke tests so a future change that breaks
  training/serving compatibility fails loudly instead of silently.
- Dropped the Heroku `Procfile`/`setup.sh` — Heroku's free tier that this
  targeted no longer exists. See "Deploying" below for current options.

## Project layout

```
.
├── laptop_data.csv              # raw dataset (1303 laptops)
├── preprocessing.py             # shared feature engineering (train + serve)
├── train.py                     # regenerates pipe.pkl / df.pkl
├── app.py                       # Streamlit UI
├── test_pipeline.py             # smoke tests
├── laptop-price-predictor.ipynb # original exploratory notebook (unchanged,
│                                 # kept for reference/model-selection history)
└── requirements.txt
```

## Setup & run

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt

# Train the model and generate pipe.pkl / df.pkl (do this once, or
# whenever laptop_data.csv or preprocessing.py changes)
python train.py

# (Optional) run the smoke tests
python test_pipeline.py

# Launch the app
streamlit run app.py
```

This opens the app at `http://localhost:8501`. Pick a configuration and
click **Predict price**.

## Note on the model

- Target variable is `log(Price)`; `app.py` applies `np.exp()` to convert
  predictions back to currency units.
- The pipeline is a `ColumnTransformer` (one-hot encoding brand/type/CPU
  brand/GPU brand/OS) feeding a `RandomForestRegressor` — this was the
  best-performing model explored in the notebook (R² ≈ 0.887 on a held-out
  15% test split; also tried Linear/Ridge/Lasso, KNN, Decision Tree, SVR,
  ExtraTrees, AdaBoost, GradientBoosting, XGBoost, and Voting/Stacking
  ensembles — see the notebook for the comparison).
- If you change `preprocessing.py`'s feature engineering, re-run
  `train.py` before running the app, or predictions will silently use
  stale features.

## Deploying

The original Heroku-based deploy flow (`Procfile` + `setup.sh`) targeted
a free tier that Heroku no longer offers. Simpler current options:

- **Streamlit Community Cloud**: point it at this repo; it auto-detects
  `requirements.txt` and runs `app.py`. Just make sure `pipe.pkl`/`df.pkl`
  are committed (or run `train.py` as a build step).
- **Render / Railway / Fly.io**: any of these can run
  `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
  directly, no Procfile needed.
