# Multi-Horizon Air Quality (AQI) Forecasting

This project uses seven consecutive days of pollutant readings to forecast AQI at three points: Day 8 (t+1), Day 10 (t+3), and Day 14 (t+7). It compares a persistence baseline, Linear Regression, Random Forest, XGBoost, and a 7-day CNN-LSTM using the same chronological test samples.

## Project structure

```text
air_quality_forecasting/
├── app.py
├── air_quality_prediction.ipynb
├── data/
│   └── city_day.csv
├── models/
│   └── .gitkeep
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   └── train.py
├── tests/
│   └── test_aqi.py
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Run locally

Developed for **Python 3.10**. TensorFlow does not yet support newer interpreters such as 3.14, so use 3.10-3.12.

```bash
python -m venv .venv
```

Activate the environment and install the packages:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

Train and evaluate all five models from the project root:

```bash
python src/train.py
```

The command saves the models, preprocessing objects, training metadata, and test metrics in `models/`. To run only the four classical comparisons, use:

```bash
python src/train.py --skip-neural
```

Model files (`*.joblib`, `*.keras`) are not stored in Git. **After cloning you must run `python src/train.py` once** to create them; the Streamlit app needs `models/cnn_lstm.keras` and `models/preprocessing.joblib`. Then start the app:

```bash
streamlit run app.py
```

Run the unit tests:

```bash
pytest -q
```

Open `air_quality_prediction.ipynb` in Jupyter for exploratory analysis, pollutant correlation, monthly patterns, model comparison charts, and SHAP feature importance. Run the training script first to create the model and metrics files used by the notebook.

## Dataset and AQI calculation

The supplied dataset contains 29,531 daily records from 26 cities, dated from 2015-01-01 to 2020-07-01. Pollutant measurements and cyclical month features are used as model inputs.

Existing AQI labels are kept. Missing AQI is calculated from the raw pollutant measurements before any feature imputation. The calculation uses the CPCB breakpoint tables for PM2.5, PM10, NO2, SO2, CO, O3, and NH3. Lead (Pb) is part of the wider CPCB framework but is not a column in this dataset. AQI is calculated only when at least three valid pollutant readings are available, including PM2.5 or PM10; otherwise the label remains missing.

The sub-index calculation keeps decimal concentrations (including CO) and linearly interpolates within each breakpoint range. For an open-ended severe band, the last defined band's slope is continued and the result is capped at 500. In the O3 severe band this calculation starts at 748, rather than applying the offset to the wrong concentration value.

## Splitting and sequence creation

Each city is sorted by date and reindexed to calendar days before windows are created. Each sample contains seven consecutive calendar days and has three targets: AQI one, three, and seven days after the final input day. Windows never cross city boundaries.

Every city is split chronologically: the first 80% of its calendar-day panel is training data and the final 20% is test data. The median imputer and MinMaxScaler are fitted only on training-period pollutant readings. Missing target AQI values are not imputed, and sequences are kept only when the current AQI (needed by the persistence baseline) and all three future target AQIs are present. Samples whose target dates cross the split boundary are left out. All models are evaluated on the same test sequences.

## Results

Chronological per-city 80/20 test split, 5,610 test sequences. RMSE in AQI points (lower is better); the full RMSE/MAE/R-squared table is in [`models/metrics.csv`](models/metrics.csv).

| Model | RMSE t+1 | RMSE t+3 | RMSE t+7 |
|---|---:|---:|---:|
| Persistence Baseline | 56.91 | 78.64 | 87.29 |
| Linear Regression | 54.19 | 69.65 | 73.97 |
| Random Forest | **51.53** | 67.86 | 72.33 |
| XGBoost | 52.07 | **67.78** | **71.60** |
| 7-Day CNN-LSTM | 67.49 | 69.85 | 74.37 |

Random Forest is best at t+1; XGBoost is best at t+3 and t+7. The CNN-LSTM does **not** beat the tree models here, and at t+1 it is worse than the persistence baseline (67.49 vs 56.91 RMSE). With about 19k training windows of daily data, the tree models and even linear regression are hard to beat; the CNN-LSTM is included as a comparison, not as the best model. Results vary slightly with library versions and hardware.

## Model outline

The CNN-LSTM receives an input shaped `(7, 14)`: seven days and twelve pollutant columns plus two cyclical month features. A `Conv1D` layer with a kernel size of 3 extracts short patterns, `MaxPooling1D` reduces the time dimension, and an `LSTM(64)` layer summarizes the sequence. A dense output layer predicts all three horizons. Early stopping monitors validation loss and restores the best weights.

## License and data

Code is MIT-licensed (see `LICENSE`). `data/city_day.csv` is a public Indian air-quality dataset (CPCB data as distributed on Kaggle) and keeps its original terms.

## AQI reference

The pollutant breakpoint ranges and six AQI categories are based on the Central Pollution Control Board's [National Air Quality Index guidance](https://airquality.cpcb.gov.in/ccr_docs/About_AQI.pdf). The dataset has daily values, so these calculated labels are an approximation from the provided data rather than a replacement for station-level CPCB reporting.
