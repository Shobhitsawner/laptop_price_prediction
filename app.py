import pickle

import numpy as np
import streamlit as st

from preprocessing import compute_ppi

PIPE_PATH = "pipe.pkl"
DF_PATH = "df.pkl"


@st.cache_resource
def load_artifacts():
    """Load the trained pipeline and the reference dataframe.

    Cached so Streamlit doesn't re-read these from disk on every
    interaction. Raises a clear, actionable error if the pickles are
    missing or were trained with an incompatible library version,
    instead of letting a raw traceback reach the user.
    """
    try:
        with open(PIPE_PATH, "rb") as f:
            pipe = pickle.load(f)
        with open(DF_PATH, "rb") as f:
            df = pickle.load(f)
    except FileNotFoundError as e:
        raise FileNotFoundError(
            f"{e.filename} not found. Run `python train.py` first to "
            "generate pipe.pkl and df.pkl."
        ) from e
    except Exception as e:
        raise RuntimeError(
            "Could not load the model artifacts. If you copied pipe.pkl/"
            "df.pkl from elsewhere, they may have been trained with a "
            "different scikit-learn/pandas version. Re-run `python "
            f"train.py` to regenerate them locally. Original error: {e}"
        ) from e
    return pipe, df


st.title("Laptop Price Predictor")

try:
    pipe, df = load_artifacts()
except (FileNotFoundError, RuntimeError) as e:
    st.error(str(e))
    st.stop()

company = st.selectbox("Brand", sorted(df["Company"].unique()))
laptop_type = st.selectbox("Type", sorted(df["TypeName"].unique()))
ram = st.selectbox("RAM (in GB)", [2, 4, 6, 8, 12, 16, 24, 32, 64])
weight = st.number_input("Weight of the laptop (kg)", min_value=0.5, max_value=5.0, value=1.5, step=0.1)
touchscreen = st.selectbox("Touchscreen", ["No", "Yes"])
ips = st.selectbox("IPS panel", ["No", "Yes"])
screen_size = st.slider("Screen size (inches)", 10.0, 18.0, 13.0)
resolution = st.selectbox(
    "Screen resolution",
    ["1920x1080", "1366x768", "1600x900", "3840x2160", "3200x1800",
     "2880x1800", "2560x1600", "2560x1440", "2304x1440"],
)
cpu = st.selectbox("CPU", sorted(df["Cpu brand"].unique()))
hdd = st.selectbox("HDD (in GB)", [0, 128, 256, 512, 1024, 2048])
ssd = st.selectbox("SSD (in GB)", [0, 8, 128, 256, 512, 1024])
gpu = st.selectbox("GPU", sorted(df["Gpu brand"].unique()))
os_choice = st.selectbox("Operating system", sorted(df["os"].unique()))

if st.button("Predict price"):
    touchscreen_flag = 1 if touchscreen == "Yes" else 0
    ips_flag = 1 if ips == "Yes" else 0
    ppi = compute_ppi(resolution, screen_size)

    # Column order MUST match FEATURE_COLUMNS in preprocessing.py / train.py:
    # Company, TypeName, Ram, Weight, Touchscreen, Ips, ppi, Cpu brand, HDD, SSD, Gpu brand, os
    query = np.array([[
        company, laptop_type, ram, weight, touchscreen_flag, ips_flag,
        ppi, cpu, hdd, ssd, gpu, os_choice,
    ]])

    try:
        # Model was trained on log(Price), so exponentiate the prediction
        # back to actual currency units.
        log_price = pipe.predict(query)[0]
        predicted_price = int(np.exp(log_price))
    except Exception as e:
        st.error(f"Prediction failed: {e}")
    else:
        st.title(f"The predicted price of this configuration is {predicted_price:,}")
