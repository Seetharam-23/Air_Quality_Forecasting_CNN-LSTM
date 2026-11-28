"""Data preparation for the multi-horizon air quality forecasting project."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler

POLLUTANT_COLUMNS = [
    "PM2.5",
    "PM10",
    "NO",
    "NO2",
    "NOx",
    "NH3",
    "CO",
    "SO2",
    "O3",
    "Benzene",
    "Toluene",
    "Xylene",
]

# CPCB pollutants available in city_day.csv. Lead is part of the wider CPCB
# framework, but it is not present in this dataset.
CPCB_POLLUTANTS = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "NH3"]
HORIZONS = (1, 3, 7)
SEQUENCE_LENGTH = 7
MONTH_FEATURES = ["month_sin", "month_cos"]
FEATURE_COLUMNS = POLLUTANT_COLUMNS + MONTH_FEATURES

# (concentration_low, concentration_high, index_low, index_high)
# The last concentration range is open-ended and uses the slope of the
# preceding band, capped at the CPCB index maximum of 500.
CPCB_BREAKPOINTS = {
    "PM2.5": [
        (0, 30, 0, 50),
        (30, 60, 50, 100),
        (60, 90, 100, 200),
        (90, 120, 200, 300),
        (120, 250, 300, 400),
        (250, None, 400, 500),
    ],
    "PM10": [
        (0, 50, 0, 50),
        (50, 100, 50, 100),
        (100, 250, 100, 200),
        (250, 350, 200, 300),
        (350, 430, 300, 400),
        (430, None, 400, 500),
    ],
    "NO2": [
        (0, 40, 0, 50),
        (40, 80, 50, 100),
        (80, 180, 100, 200),
        (180, 280, 200, 300),
        (280, 400, 300, 400),
        (400, None, 400, 500),
    ],
    "SO2": [
        (0, 40, 0, 50),
        (40, 80, 50, 100),
        (80, 380, 100, 200),
        (380, 800, 200, 300),
        (800, 1600, 300, 400),
        (1600, None, 400, 500),
    ],
    "CO": [
        (0, 1, 0, 50),
        (1, 2, 50, 100),
        (2, 10, 100, 200),
        (10, 17, 200, 300),
        (17, 34, 300, 400),
        (34, None, 400, 500),
    ],
    "O3": [
        (0, 50, 0, 50),
        (50, 100, 50, 100),
        (100, 168, 100, 200),
        (168, 208, 200, 300),
        (208, 748, 300, 400),
        (748, None, 400, 500),
    ],
    "NH3": [
        (0, 200, 0, 50),
        (200, 400, 50, 100),
        (400, 800, 100, 200),
        (800, 1200, 200, 300),
        (1200, 1800, 300, 400),
        (1800, None, 400, 500),
    ],
}


def calculate_sub_index(concentration, pollutant):
    """Convert one pollutant concentration to its CPCB sub-index."""
    if pollutant not in CPCB_BREAKPOINTS:
        raise ValueError(f"No CPCB breakpoint table is defined for {pollutant!r}.")

    if pd.isna(concentration):
        return np.nan

    value = float(concentration)
    if not np.isfinite(value) or value < 0:
        return np.nan

    bands = CPCB_BREAKPOINTS[pollutant]
    for low, high, index_low, index_high in bands:
        if high is None:
            # For the open-ended severe band, continue the previous band's slope.
            previous_low, previous_high, previous_index_low, previous_index_high = bands[-2]
            slope = (previous_index_high - previous_index_low) / (previous_high - previous_low)
            return min(500.0, index_low + (value - low) * slope)

        if value <= high:
            slope = (index_high - index_low) / (high - low)
            return index_low + (value - low) * slope

    return np.nan


def calculate_cpcb_aqi(row):
    """Calculate AQI from raw pollutant values when enough data is available."""
    sub_indices = []
    has_particulate_data = False

    for pollutant in CPCB_POLLUTANTS:
        sub_index = calculate_sub_index(row.get(pollutant, np.nan), pollutant)
        if pd.notna(sub_index):
            sub_indices.append(sub_index)
            if pollutant in ("PM2.5", "PM10"):
                has_particulate_data = True

    # CPCB's daily calculation needs at least three pollutants, including PM2.5 or PM10.
    if len(sub_indices) < 3 or not has_particulate_data:
        return np.nan

    # CPCB AQI is reported as an integer; use conventional half-up rounding.
    return float(min(500, np.floor(max(sub_indices) + 0.5)))


def get_aqi_category(aqi):
    """Return one of the six CPCB AQI category names."""
    if pd.isna(aqi):
        return "Unknown"
    if aqi <= 50:
        return "Good"
    if aqi <= 100:
        return "Satisfactory"
    if aqi <= 200:
        return "Moderate"
    if aqi <= 300:
        return "Poor"
    if aqi <= 400:
        return "Very Poor"
    return "Severe"


def load_city_data(file_path):
    """Load city-wise daily readings and derive missing AQI before imputation."""
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    df = pd.read_csv(file_path)
    required = {"City", "Date"}
    missing_columns = required.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["City", "Date"]).copy()

    for column in POLLUTANT_COLUMNS:
        if column not in df.columns:
            df[column] = np.nan
        df[column] = pd.to_numeric(df[column], errors="coerce")
        df.loc[df[column] < 0, column] = np.nan

    if "AQI" not in df.columns:
        df["AQI"] = np.nan
    df["AQI"] = pd.to_numeric(df["AQI"], errors="coerce")

    # Calculate missing labels from observed concentrations, not imputed values.
    missing_aqi = df["AQI"].isna()
    if missing_aqi.any():
        df.loc[missing_aqi, "AQI"] = df.loc[missing_aqi].apply(calculate_cpcb_aqi, axis=1)

    df = df.drop_duplicates(subset=["City", "Date"], keep="last")
    return df.sort_values(["City", "Date"]).reset_index(drop=True)


def add_calendar_features(df):
    """Add month features that wrap smoothly from December to January."""
    result = df.copy()
    month = pd.to_datetime(result["Date"]).dt.month
    result["month_sin"] = np.sin(2 * np.pi * month / 12)
    result["month_cos"] = np.cos(2 * np.pi * month / 12)
    return result


def _make_city_panels(df):
    """Reindex every city to daily dates and calculate its 80/20 split."""
    panels = []
    training_rows = []

    for city, city_df in df.groupby("City", sort=True):
        city_df = city_df.sort_values("Date").drop_duplicates("Date").copy()
        dates = pd.date_range(city_df["Date"].min(), city_df["Date"].max(), freq="D")
        panel = city_df.set_index("Date").reindex(dates)
        panel.index.name = "Date"
        panel["City"] = city
        panel = add_calendar_features(panel.reset_index())

        if len(panel) < SEQUENCE_LENGTH + max(HORIZONS) + 1:
            continue

        split_position = int(len(panel) * 0.8)
        split_position = min(max(split_position, 1), len(panel) - 1)
        panels.append((city, panel, split_position))
        training_rows.append(panel.iloc[:split_position][POLLUTANT_COLUMNS])

    if not panels:
        raise ValueError("No city has enough daily history to build 7-day sequences.")

    return panels, pd.concat(training_rows, ignore_index=True)


def prepare_training_data(df):
    """Fit preprocessing on train rows and build city-safe 7-day samples."""
    panels, training_pollutants = _make_city_panels(df)

    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    imputer.fit(training_pollutants)

    imputed_training_pollutants = imputer.transform(training_pollutants)
    training_month_features = np.vstack(
        [panel.iloc[:split][MONTH_FEATURES].to_numpy() for _, panel, split in panels]
    )

    scaler = MinMaxScaler()
    scaler.fit(np.column_stack([imputed_training_pollutants, training_month_features]))

    preprocessor = {
        "imputer": imputer,
        "scaler": scaler,
        "pollutant_columns": POLLUTANT_COLUMNS,
        "feature_columns": FEATURE_COLUMNS,
        "sequence_length": SEQUENCE_LENGTH,
        "horizons": HORIZONS,
    }

    samples = {"train": [], "test": []}

    for city, panel, split_position in panels:
        pollutant_values = imputer.transform(panel[POLLUTANT_COLUMNS])
        feature_values = np.column_stack(
            [pollutant_values, panel[MONTH_FEATURES].to_numpy()]
        )
        feature_values = scaler.transform(feature_values)
        aqi_values = pd.to_numeric(panel["AQI"], errors="coerce").to_numpy(dtype=float)
        dates = panel["Date"].to_numpy()

        # Each sequence is seven calendar days; the target dates are 1, 3 and 7
        # days after the final input day.
        for end_position in range(SEQUENCE_LENGTH - 1, len(panel) - max(HORIZONS)):
            target_positions = [end_position + horizon for horizon in HORIZONS]
            target_values = aqi_values[target_positions]
            current_aqi = aqi_values[end_position]

            # Missing target labels are excluded. Feature gaps are imputed from
            # training-period medians, but target values are never imputed.
            if not np.isfinite(target_values).all() or not np.isfinite(current_aqi):
                continue

            if target_positions[-1] < split_position:
                split_name = "train"
            elif target_positions[0] >= split_position:
                split_name = "test"
            else:
                # Do not let one set of targets straddle the train/test boundary.
                continue

            samples[split_name].append(
                {
                    "X": feature_values[end_position - SEQUENCE_LENGTH + 1 : end_position + 1],
                    "y": target_values,
                    "baseline": current_aqi,
                    "city": city,
                    "input_end_date": dates[end_position],
                    "target_dates": [dates[position] for position in target_positions],
                }
            )

    datasets = {}
    for split_name in ("train", "test"):
        split_samples = sorted(
            samples[split_name], key=lambda item: (item["city"], item["input_end_date"])
        )
        if not split_samples:
            raise ValueError(
                f"No {split_name} sequences were created. Check target coverage and date ranges."
            )

        datasets[f"X_{split_name}"] = np.stack([item["X"] for item in split_samples])
        datasets[f"y_{split_name}"] = np.stack([item["y"] for item in split_samples])
        datasets[f"baseline_{split_name}"] = np.array(
            [item["baseline"] for item in split_samples], dtype=float
        )
        datasets[f"metadata_{split_name}"] = pd.DataFrame(
            [
                {
                    "City": item["city"],
                    "Input_End_Date": item["input_end_date"],
                    "Target_Day_8": item["target_dates"][0],
                    "Target_Day_10": item["target_dates"][1],
                    "Target_Day_14": item["target_dates"][2],
                }
                for item in split_samples
            ]
        )

    datasets["preprocessor"] = preprocessor
    return datasets


def transform_input_sequence(input_df, preprocessor):
    """Transform exactly seven consecutive days for a model prediction."""
    if len(input_df) != SEQUENCE_LENGTH:
        raise ValueError(f"Exactly {SEQUENCE_LENGTH} daily rows are required.")
    if "Date" not in input_df.columns:
        raise ValueError("Input data must include a Date column.")

    result = input_df.copy()
    result["Date"] = pd.to_datetime(result["Date"], errors="coerce")
    result = result.sort_values("Date").reset_index(drop=True)
    if result["Date"].isna().any():
        raise ValueError("Every input row must have a valid date.")

    day_gaps = result["Date"].diff().dropna().dt.days
    if not day_gaps.eq(1).all():
        raise ValueError("The seven input dates must be consecutive calendar days.")

    for column in POLLUTANT_COLUMNS:
        if column not in result.columns:
            result[column] = np.nan
        result[column] = pd.to_numeric(result[column], errors="coerce")
        if (result[column] < 0).any():
            raise ValueError(f"{column} concentrations cannot be negative.")

    month = result["Date"].dt.month
    result["month_sin"] = np.sin(2 * np.pi * month / 12)
    result["month_cos"] = np.cos(2 * np.pi * month / 12)

    imputed = preprocessor["imputer"].transform(result[POLLUTANT_COLUMNS])
    values = np.column_stack([imputed, result[MONTH_FEATURES].to_numpy()])
    scaled = preprocessor["scaler"].transform(values)
    sequence = scaled.reshape(1, SEQUENCE_LENGTH, len(FEATURE_COLUMNS))
    return sequence, result
