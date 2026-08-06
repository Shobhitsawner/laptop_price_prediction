"""
Shared feature-engineering logic for the Laptop Price Predictor.

This module is the SINGLE SOURCE OF TRUTH for turning the raw
`laptop_data.csv` into the feature set the model is trained and served on.
It exists so that `train.py` (offline training) and `app.py` (online
serving) can never silently drift apart, which was a risk in the original
project where this logic only lived inside notebook cells.

Fixes applied vs. the original notebook:
- `df["second"].fillna("0", inplace=True)` on a sliced/derived Series is a
  no-op on modern pandas (Copy-on-Write semantics) and would previously
  crash downstream with `TypeError: argument of type 'float' is not
  iterable`. Replaced with `df["second"] = df["second"].fillna("0")`.
- Empty-string numeric columns are coerced safely before casting to int.
"""

import numpy as np
import pandas as pd

REQUIRED_RAW_COLUMNS = [
    "Company", "TypeName", "Inches", "ScreenResolution", "Cpu",
    "Ram", "Memory", "Gpu", "OpSys", "Weight", "Price",
]

# Final feature column order the model pipeline expects (matches the
# ColumnTransformer indices used in train.py / the original notebook).
FEATURE_COLUMNS = [
    "Company", "TypeName", "Ram", "Weight", "Touchscreen", "Ips",
    "ppi", "Cpu brand", "HDD", "SSD", "Gpu brand", "os",
]


def _fetch_processor(text: str) -> str:
    if text in ("Intel Core i7", "Intel Core i5", "Intel Core i3"):
        return text
    if text.split()[0] == "Intel":
        return "Other Intel Processor"
    return "AMD Processor"


def _cat_os(inp: str) -> str:
    if inp in ("Windows 10", "Windows 7", "Windows 10 S"):
        return "Windows"
    if inp in ("macOS", "Mac OS X"):
        return "Mac"
    return "Others/No OS/Linux"


def build_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Turn the raw laptop_data.csv layout into the trained feature set.

    Returns a DataFrame containing FEATURE_COLUMNS + ['Price'].
    """
    missing = [c for c in REQUIRED_RAW_COLUMNS if c not in raw_df.columns]
    if missing:
        raise ValueError(f"Input data is missing expected columns: {missing}")

    df = raw_df.copy()
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    # RAM / Weight -> numeric
    df["Ram"] = df["Ram"].astype(str).str.replace("GB", "", regex=False).astype("int32")
    df["Weight"] = df["Weight"].astype(str).str.replace("kg", "", regex=False).astype("float32")

    # Touchscreen / IPS flags
    df["Touchscreen"] = df["ScreenResolution"].apply(lambda x: 1 if "Touchscreen" in x else 0)
    df["Ips"] = df["ScreenResolution"].apply(lambda x: 1 if "IPS" in x else 0)

    # Pixel density (PPI)
    res = df["ScreenResolution"].str.split("x", n=1, expand=True)
    x_res = res[0].str.replace(",", "", regex=False).str.findall(r"(\d+\.?\d+)").apply(lambda x: x[0]).astype(int)
    y_res = res[1].astype(int)
    df["ppi"] = (((x_res ** 2) + (y_res ** 2)) ** 0.5 / df["Inches"]).astype(float)
    df = df.drop(columns=["ScreenResolution", "Inches"])

    # CPU brand
    cpu_name = df["Cpu"].apply(lambda x: " ".join(x.split()[0:3]))
    df["Cpu brand"] = cpu_name.apply(_fetch_processor)
    df = df.drop(columns=["Cpu"])

    # Memory -> HDD / SSD (in GB)
    mem = df["Memory"].astype(str).str.replace(r"\.0", "", regex=True)
    mem = mem.str.replace("GB", "", regex=False).str.replace("TB", "000", regex=False)
    parts = mem.str.split("+", n=1, expand=True)
    first = parts[0].str.strip()
    second = parts[1].fillna("0") if 1 in parts.columns else pd.Series(["0"] * len(df), index=df.index)

    layer1_hdd = first.str.contains("HDD").astype(int)
    layer1_ssd = first.str.contains("SSD").astype(int)
    layer2_hdd = second.str.contains("HDD").astype(int)
    layer2_ssd = second.str.contains("SSD").astype(int)

    first_num = first.str.replace(r"\D", "", regex=True).replace("", "0").astype(int)
    second_num = second.str.replace(r"\D", "", regex=True).replace("", "0").astype(int)

    df["HDD"] = first_num * layer1_hdd + second_num * layer2_hdd
    df["SSD"] = first_num * layer1_ssd + second_num * layer2_ssd
    df = df.drop(columns=["Memory"])

    # GPU brand (drop the handful of ARM-based GPUs as in the original analysis)
    df["Gpu brand"] = df["Gpu"].apply(lambda x: x.split()[0])
    df = df[df["Gpu brand"] != "ARM"]
    df = df.drop(columns=["Gpu"])

    # OS bucketing
    df["os"] = df["OpSys"].apply(_cat_os)
    df = df.drop(columns=["OpSys"])

    return df[FEATURE_COLUMNS + ["Price"]].reset_index(drop=True)


def compute_ppi(resolution: str, screen_size_inches: float) -> float:
    """Compute pixel density for a single 'WIDTHxHEIGHT' resolution string.

    Used by app.py at inference time so the exact same formula as training
    is applied to user input.
    """
    x_res, y_res = (int(v) for v in resolution.split("x"))
    return ((x_res ** 2 + y_res ** 2) ** 0.5) / screen_size_inches
