"""Train and compare the multi-horizon AQI forecasting models."""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.multioutput import MultiOutputRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import FEATURE_COLUMNS, HORIZONS, load_city_data, prepare_training_data


def calculate_metrics(model_name, actual, predicted):
    """Create one test-metric row for each forecast horizon."""
    rows = []
    for index, horizon in enumerate(HORIZONS):
        rows.append(
            {
                "Model": model_name,
                "Horizon": f"t+{horizon}",
                "RMSE": float(np.sqrt(mean_squared_error(actual[:, index], predicted[:, index]))),
                "MAE": float(mean_absolute_error(actual[:, index], predicted[:, index])),
                "R2": float(r2_score(actual[:, index], predicted[:, index])),
                "Samples": int(len(actual)),
            }
        )
    return rows


def flatten_sequences(sequences):
    return sequences.reshape(sequences.shape[0], -1)


def split_train_validation(metadata, validation_fraction=0.1):
    """Reserve each city's latest training sequences for early stopping.

    A small purge keeps training targets from reaching into the validation
    target period because the three forecast horizons overlap in time.
    """
    validation_indices = []
    fit_indices = []

    for _, city_rows in metadata.groupby("City", sort=False):
        ordered = city_rows.sort_values("Input_End_Date")
        ordered_indices = ordered.index.to_numpy()
        validation_count = max(1, int(np.ceil(len(ordered_indices) * validation_fraction)))
        city_validation = ordered_indices[-validation_count:]
        validation_start = pd.to_datetime(
            metadata.loc[city_validation, "Target_Day_8"]
        ).min()

        earlier_rows = metadata.loc[ordered_indices[:-validation_count]]
        safe_fit = earlier_rows.loc[
            pd.to_datetime(earlier_rows["Target_Day_14"]) < validation_start
        ]
        fit_indices.extend(safe_fit.index.to_list())
        validation_indices.extend(city_validation.tolist())

    return np.array(sorted(fit_indices), dtype=int), np.array(
        sorted(validation_indices), dtype=int
    )


def build_cnn_lstm(input_shape):
    """Build the 7-day CNN-LSTM network."""
    try:
        import tensorflow as tf
        from tensorflow.keras import Sequential
        from tensorflow.keras.callbacks import EarlyStopping
        from tensorflow.keras.layers import Conv1D, Dense, LSTM, MaxPooling1D
    except ImportError as error:
        raise RuntimeError(
            "TensorFlow is required for the CNN-LSTM. Install it in your local environment."
        ) from error

    tf.keras.utils.set_random_seed(42)
    model = Sequential(
        [
            tf.keras.Input(shape=input_shape),
            Conv1D(filters=32, kernel_size=3, activation="relu"),
            MaxPooling1D(pool_size=2),
            LSTM(64),
            Dense(32, activation="relu"),
            Dense(len(HORIZONS)),
        ]
    )
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True,
    )
    return model, early_stopping


def run_training(data_path, output_dir="models", epochs=60, skip_neural=False):
    """Fit every model and save test metrics and model files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(42)

    data = load_city_data(data_path)
    datasets = prepare_training_data(data)
    X_train = datasets["X_train"]
    y_train = datasets["y_train"]
    X_test = datasets["X_test"]
    y_test = datasets["y_test"]

    if len(X_train) < 20 or len(X_test) < 5:
        raise ValueError(
            f"Not enough sequences for training (train={len(X_train)}, test={len(X_test)})."
        )

    fit_indices, validation_indices = split_train_validation(datasets["metadata_train"])
    if len(fit_indices) < 2:
        raise ValueError("Not enough training samples after reserving validation data.")

    X_fit = X_train[fit_indices]
    y_fit = y_train[fit_indices]
    X_validation = X_train[validation_indices]
    y_validation = y_train[validation_indices]

    X_fit_flat = flatten_sequences(X_fit)
    X_test_flat = flatten_sequences(X_test)

    joblib.dump(datasets["preprocessor"], output_dir / "preprocessing.joblib")
    all_metric_rows = []

    # Persistence keeps the last known AQI unchanged for each forecast horizon.
    persistence_predictions = np.repeat(
        datasets["baseline_test"].reshape(-1, 1), len(HORIZONS), axis=1
    )
    all_metric_rows.extend(calculate_metrics("Persistence Baseline", y_test, persistence_predictions))

    print("Training Linear Regression...", flush=True)
    linear_model = LinearRegression()
    linear_model.fit(X_fit_flat, y_fit)
    linear_predictions = np.clip(linear_model.predict(X_test_flat), 0, 500)
    joblib.dump(linear_model, output_dir / "linear_regression.joblib")
    all_metric_rows.extend(calculate_metrics("Linear Regression", y_test, linear_predictions))

    print("Training Random Forest...", flush=True)
    forest_model = MultiOutputRegressor(
        RandomForestRegressor(
            n_estimators=40,
            max_depth=10,
            min_samples_leaf=8,
            max_features=0.6,
            max_samples=0.7,
            random_state=42,
            n_jobs=-1,
        )
    )
    forest_model.fit(X_fit_flat, y_fit)
    forest_predictions = np.clip(forest_model.predict(X_test_flat), 0, 500)
    joblib.dump(forest_model, output_dir / "random_forest.joblib")
    all_metric_rows.extend(calculate_metrics("Random Forest", y_test, forest_predictions))

    try:
        from xgboost import XGBRegressor
    except ImportError as error:
        raise RuntimeError("XGBoost is required. Install it from requirements.txt.") from error

    print("Training XGBoost...", flush=True)
    xgb_model = MultiOutputRegressor(
        XGBRegressor(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            max_bin=64,
            objective="reg:squarederror",
            tree_method="hist",
            random_state=42,
            n_jobs=1,
            verbosity=0,
        )
    )
    xgb_model.fit(X_fit_flat, y_fit)
    xgb_predictions = np.clip(xgb_model.predict(X_test_flat), 0, 500)
    joblib.dump(xgb_model, output_dir / "xgboost.joblib")
    all_metric_rows.extend(calculate_metrics("XGBoost", y_test, xgb_predictions))

    if not skip_neural:
        print("Training 7-Day CNN-LSTM...", flush=True)
        cnn_model, early_stopping = build_cnn_lstm(X_train.shape[1:])
        history = cnn_model.fit(
            X_fit,
            y_fit,
            validation_data=(X_validation, y_validation),
            epochs=epochs,
            batch_size=32,
            shuffle=False,
            callbacks=[early_stopping],
            verbose=1,
        )
        cnn_predictions = np.clip(cnn_model.predict(X_test, verbose=0), 0, 500)
        cnn_model.save(output_dir / "cnn_lstm.keras")
        all_metric_rows.extend(calculate_metrics("7-Day CNN-LSTM", y_test, cnn_predictions))
        pd.DataFrame(history.history).to_csv(output_dir / "cnn_lstm_history.csv", index=False)

    metrics = pd.DataFrame(all_metric_rows)
    metrics.to_csv(output_dir / "metrics.csv", index=False)

    metadata = {
        "sequence_length": 7,
        "forecast_horizons": list(HORIZONS),
        "feature_columns": FEATURE_COLUMNS,
        "train_sequences": int(len(X_train)),
        "test_sequences": int(len(X_test)),
        "fit_sequences": int(len(X_fit)),
        "validation_sequences": int(len(X_validation)),
        "city_count": int(data["City"].nunique()),
        "target_policy": (
            "Existing AQI labels are retained. Missing AQI labels are calculated from raw "
            "CPCB pollutant concentrations when the minimum data rule is met. Sequences "
            "with any missing forecast target are excluded; target labels are not imputed."
        ),
        "split_policy": (
            "Each city is split chronologically 80/20. The feature imputer and scaler are "
            "fit only on the training portion. The latest 10% of each city's training "
            "sequences is reserved for CNN-LSTM validation."
        ),
        "persistence_policy": "Use AQI(t) unchanged as the prediction for t+1, t+3 and t+7.",
        "neural_model_trained": not skip_neural,
    }
    with open(output_dir / "training_metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    print(f"Training sequences: {len(X_train)}")
    print(f"Test sequences: {len(X_test)}")
    print(f"Metrics saved to: {output_dir / 'metrics.csv'}")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Train multi-horizon air quality forecasting models."
    )
    parser.add_argument("--data", default="data/city_day.csv", help="Path to city_day.csv")
    parser.add_argument("--output-dir", default="models", help="Directory for saved model files")
    parser.add_argument("--epochs", type=int, default=60, help="Maximum CNN-LSTM epochs")
    parser.add_argument(
        "--skip-neural",
        action="store_true",
        help="Train the four classical comparisons without the CNN-LSTM.",
    )
    args = parser.parse_args()
    run_training(args.data, args.output_dir, args.epochs, args.skip_neural)


if __name__ == "__main__":
    main()
