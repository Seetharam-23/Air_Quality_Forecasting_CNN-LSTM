"""Streamlit interface for seven-day, multi-horizon AQI forecasting."""

from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.preprocessing import (
    POLLUTANT_COLUMNS,
    calculate_cpcb_aqi,
    get_aqi_category,
    transform_input_sequence,
)

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "cnn_lstm.keras"
PREPROCESSOR_PATH = ROOT / "models" / "preprocessing.joblib"

st.set_page_config(page_title="Air Quality Forecast", layout="wide")
st.title("Air Quality Forecast")
st.write(
    "Enter pollutant readings for seven consecutive days to forecast AQI for Day 8, Day 10 and Day 14."
)


@st.cache_resource
def load_forecast_assets(model_path, preprocessor_path):
    from tensorflow.keras.models import load_model

    model = load_model(model_path, compile=False)
    preprocessor = joblib.load(preprocessor_path)
    return model, preprocessor


def make_preset(name, last_date):
    presets = {
        "Clean": {
            "PM2.5": 12.0, "PM10": 25.0, "NO": 5.0, "NO2": 10.0,
            "NOx": 12.0, "NH3": 20.0, "CO": 0.5, "SO2": 5.0,
            "O3": 30.0, "Benzene": 0.5, "Toluene": 1.0, "Xylene": 0.2,
        },
        "Worsening Smog": {
            "PM2.5": 90.0, "PM10": 150.0, "NO": 25.0, "NO2": 50.0,
            "NOx": 55.0, "NH3": 40.0, "CO": 2.5, "SO2": 35.0,
            "O3": 90.0, "Benzene": 5.0, "Toluene": 12.0, "Xylene": 2.0,
        },
        "Severe": {
            "PM2.5": 260.0, "PM10": 450.0, "NO": 80.0, "NO2": 420.0,
            "NOx": 135.0, "NH3": 1900.0, "CO": 40.0, "SO2": 1800.0,
            "O3": 800.0, "Benzene": 20.0, "Toluene": 45.0, "Xylene": 10.0,
        },
    }

    dates = pd.date_range(end=pd.Timestamp(last_date), periods=7, freq="D")
    rows = []
    for day_number, day in enumerate(dates):
        if name == "Worsening Smog":
            factor = 0.78 + (0.22 * day_number / 6)
        elif name == "Severe":
            factor = 0.90 + (0.10 * day_number / 6)
        else:
            factor = 1.0

        row = {column: round(presets[name][column] * factor, 2) for column in POLLUTANT_COLUMNS}
        row["Date"] = day
        rows.append(row)

    return pd.DataFrame(rows)[["Date"] + POLLUTANT_COLUMNS]


def read_uploaded_file(uploaded_file, last_date):
    uploaded = pd.read_csv(uploaded_file)
    if len(uploaded) != 7:
        raise ValueError("The uploaded CSV must contain exactly seven daily rows.")

    if "Date" not in uploaded.columns:
        uploaded["Date"] = pd.date_range(end=pd.Timestamp(last_date), periods=7, freq="D")
    else:
        uploaded["Date"] = pd.to_datetime(uploaded["Date"], errors="coerce")

    for column in POLLUTANT_COLUMNS:
        if column not in uploaded.columns:
            uploaded[column] = np.nan
        uploaded[column] = pd.to_numeric(uploaded[column], errors="coerce")

    return uploaded[["Date"] + POLLUTANT_COLUMNS].sort_values("Date").reset_index(drop=True)


def show_category(category):
    message = f"CPCB category: {category}"
    if category == "Good":
        st.success(message)
    elif category == "Satisfactory":
        st.info(message)
    elif category in ("Moderate", "Poor"):
        st.warning(message)
    else:
        st.error(message)


if not MODEL_PATH.exists() or not PREPROCESSOR_PATH.exists():
    st.warning("The CNN-LSTM model has not been trained yet.")
    st.write("From the project folder, run:")
    st.code("python src/train.py", language="bash")
    st.stop()

try:
    model, preprocessor = load_forecast_assets(str(MODEL_PATH), str(PREPROCESSOR_PATH))
except ImportError:
    st.error("TensorFlow is missing. Install the packages from requirements.txt and try again.")
    st.stop()
except Exception as error:
    st.error(f"Could not load the saved model files: {error}")
    st.stop()

preset_column, date_column = st.columns(2)
with preset_column:
    selected_preset = st.selectbox("Quick preset", ["Clean", "Worsening Smog", "Severe"])
with date_column:
    last_day = st.date_input("Date of Day 7", value=date.today())

uploaded_file = st.file_uploader(
    "Upload a CSV with seven days of pollutant readings", type=["csv"]
)

try:
    if uploaded_file is not None:
        starting_table = read_uploaded_file(uploaded_file, last_day)
        editor_key = f"uploaded_{uploaded_file.name}"
        st.caption("The uploaded CSV is being used instead of the selected preset.")
    else:
        starting_table = make_preset(selected_preset, last_day)
        editor_key = f"preset_{selected_preset}_{last_day.isoformat()}"

    st.subheader("Seven-day pollutant readings")
    edited_table = st.data_editor(
        starting_table,
        hide_index=True,
        width="stretch",
        num_rows="fixed",
        disabled=["Date"],
        key=editor_key,
    )
    st.caption("Edit pollutant concentrations using the same units as the source dataset.")

    if st.button("Forecast AQI", type="primary"):
        sequence, ordered_input = transform_input_sequence(edited_table, preprocessor)
        prediction = model.predict(sequence, verbose=0).reshape(-1)
        prediction = np.clip(prediction, 0, 500)

        forecast_labels = ["Day 8 (t+1)", "Day 10 (t+3)", "Day 14 (t+7)"]
        st.subheader("AQI forecast")
        forecast_columns = st.columns(3)
        for column, label, value in zip(forecast_columns, forecast_labels, prediction):
            category = get_aqi_category(value)
            with column:
                st.metric(label, f"{value:.1f}")
                show_category(category)

        history = ordered_input[["Date"] + POLLUTANT_COLUMNS].copy()
        history["AQI"] = history.apply(calculate_cpcb_aqi, axis=1)
        history = history.set_index("Date")[["AQI"]]

        st.subheader("AQI over the last seven days")
        if history["AQI"].notna().any():
            st.line_chart(history, y="AQI", width="stretch")
        else:
            st.info("There is not enough pollutant data to calculate CPCB AQI for these days.")

        st.caption(
            "The historical line is calculated from the entered pollutant readings. "
            "Future values are model predictions, not official CPCB measurements."
        )
except ValueError as error:
    st.error(str(error))
except Exception as error:
    st.error(f"Forecasting failed: {error}")
