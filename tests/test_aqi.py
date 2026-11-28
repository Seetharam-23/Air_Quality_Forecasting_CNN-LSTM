import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    FEATURE_COLUMNS,
    POLLUTANT_COLUMNS,
    calculate_cpcb_aqi,
    calculate_sub_index,
    get_aqi_category,
    load_city_data,
    prepare_training_data,
    transform_input_sequence,
)


def test_co_subindex_uses_decimal_concentrations():
    assert calculate_sub_index(1.5, "CO") == pytest.approx(75.0)
    assert calculate_sub_index(2.0, "CO") == pytest.approx(100.0)


def test_o3_severe_band_starts_at_748():
    assert calculate_sub_index(748, "O3") == pytest.approx(400.0)
    expected = 400 + (800 - 748) * 100 / 540
    assert calculate_sub_index(800, "O3") == pytest.approx(expected)
    assert calculate_sub_index(10000, "O3") == 500.0


def test_pm25_subindex_interpolates_inside_breakpoint_band():
    assert calculate_sub_index(45, "PM2.5") == pytest.approx(75.0)


def test_all_six_cpcb_categories_are_returned():
    values = [25, 75, 150, 250, 350, 450]
    categories = [get_aqi_category(value) for value in values]
    assert categories == [
        "Good",
        "Satisfactory",
        "Moderate",
        "Poor",
        "Very Poor",
        "Severe",
    ]


def test_cpcb_aqi_uses_raw_pollutants_and_requires_three_readings():
    complete_row = pd.Series({"PM2.5": 45.0, "NO2": 40.0, "CO": 1.5})
    incomplete_row = pd.Series({"PM2.5": 45.0, "NO2": 40.0})

    assert calculate_cpcb_aqi(complete_row) == 75.0
    assert np.isnan(calculate_cpcb_aqi(incomplete_row))


def test_missing_aqi_is_derived_before_feature_imputation(tmp_path):
    data = pd.DataFrame(
        {
            "City": ["Test City", "Test City"],
            "Date": ["2020-01-01", "2020-01-02"],
            "PM2.5": [45.0, 45.0],
            "NO2": [40.0, np.nan],
            "CO": [1.5, np.nan],
            "AQI": [np.nan, np.nan],
        }
    )
    path = tmp_path / "city_day.csv"
    data.to_csv(path, index=False)

    loaded = load_city_data(path)
    assert loaded.loc[0, "AQI"] == 75.0
    assert pd.isna(loaded.loc[1, "AQI"])


def make_city_data(days=120):
    dates = pd.date_range("2020-01-01", periods=days, freq="D")
    rows = []
    for city_number, city in enumerate(["City A", "City B"]):
        for day_number, day in enumerate(dates):
            row = {
                "City": city,
                "Date": day,
                "AQI": 60 + day_number + city_number * 5,
            }
            for column_number, column in enumerate(POLLUTANT_COLUMNS):
                row[column] = 5.0 + day_number + city_number * 100 + column_number
            rows.append(row)
    return pd.DataFrame(rows)


def test_sequences_have_seven_days_and_three_targets():
    prepared = prepare_training_data(make_city_data())

    assert prepared["X_train"].shape[1:] == (7, len(FEATURE_COLUMNS))
    assert prepared["X_test"].shape[1:] == (7, len(FEATURE_COLUMNS))
    assert prepared["y_train"].shape[1] == 3
    assert prepared["y_test"].shape[1] == 3
    assert set(prepared["metadata_train"]["City"]) == {"City A", "City B"}
    assert set(prepared["metadata_test"]["City"]) == {"City A", "City B"}


def test_test_targets_are_after_each_city_chronological_split():
    data = make_city_data()
    prepared = prepare_training_data(data)
    test_metadata = prepared["metadata_test"]

    for city, city_rows in test_metadata.groupby("City"):
        city_dates = data.loc[data["City"] == city, "Date"].sort_values().reset_index(drop=True)
        split_date = city_dates.iloc[int(len(city_dates) * 0.8)]
        assert (pd.to_datetime(city_rows["Target_Day_8"]) >= split_date).all()
        assert (pd.to_datetime(city_rows["Target_Day_10"]) >= split_date).all()
        assert (pd.to_datetime(city_rows["Target_Day_14"]) >= split_date).all()


def test_scaler_is_fit_only_on_each_city_training_period():
    data = make_city_data(days=120)
    data = data[data["City"] == "City A"].copy()
    data["PM2.5"] = np.arange(len(data), dtype=float)

    prepared = prepare_training_data(data)
    scaler = prepared["preprocessor"]["scaler"]

    assert scaler.data_max_[0] == pytest.approx(95.0)
    assert scaler.data_max_[0] < data["PM2.5"].max()


def test_input_sequence_requires_seven_consecutive_dates():
    prepared = prepare_training_data(make_city_data())
    preprocessor = prepared["preprocessor"]
    input_rows = make_city_data(days=7).query("City == 'City A'").copy()

    transformed, ordered = transform_input_sequence(input_rows, preprocessor)
    assert transformed.shape == (1, 7, len(FEATURE_COLUMNS))
    assert ordered["Date"].diff().dropna().dt.days.eq(1).all()

    input_rows.loc[input_rows.index[3], "Date"] += pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="consecutive"):
        transform_input_sequence(input_rows, preprocessor)
