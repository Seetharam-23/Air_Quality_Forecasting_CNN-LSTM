import numpy as np
import pandas as pd

from src.preprocessing import POLLUTANT_COLUMNS, load_city_data, prepare_training_data
from src.train import run_training, split_train_validation
from tests.test_aqi import make_city_data


def test_validation_split_is_purged_and_after_fit_data():
    prepared = prepare_training_data(make_city_data(days=200))
    meta = prepared["metadata_train"]
    fit_idx, val_idx = split_train_validation(meta)

    assert len(fit_idx) > 0 and len(val_idx) > 0
    assert not set(fit_idx) & set(val_idx)
    for city in meta["City"].unique():
        fit = meta.loc[[i for i in fit_idx if meta.loc[i, "City"] == city]]
        val = meta.loc[[i for i in val_idx if meta.loc[i, "City"] == city]]
        assert pd.to_datetime(fit["Target_Day_14"]).max() < pd.to_datetime(val["Target_Day_8"]).min()


def test_classical_training_writes_outputs(tmp_path):
    csv_path = tmp_path / "city_day.csv"
    make_city_data(days=200).to_csv(csv_path, index=False)
    out = tmp_path / "models"

    metrics = run_training(csv_path, out, skip_neural=True)

    assert (out / "metrics.csv").exists()
    assert (out / "preprocessing.joblib").exists()
    assert set(metrics["Model"]) == {
        "Persistence Baseline", "Linear Regression", "Random Forest", "XGBoost",
    }
    assert np.isfinite(metrics["RMSE"]).all()
