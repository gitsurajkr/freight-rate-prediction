"""Paths, constants and model settings shared across the project."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"

TRAIN_PATH = DATA_DIR / "train_test.csv"
VALIDATION_PATH = DATA_DIR / "validation.csv"
TEMPLATE_PATH = DATA_DIR / "validation_predictions_template.csv"
DECEMBER_PATH = DATA_DIR / "december_chart_inputs.csv"
PREDICTIONS_PATH = ROOT / "validation_predictions.csv"

TARGET = "posted_rate"

# Day zero for the linear time trend.
REFERENCE_DATE = pd.Timestamp("2025-01-01")

# Fixed category order so train and predict encode equipment identically.
EQUIPMENT_TYPES = ["Dry Van", "Flatbed", "Reefer"]

# quote_signal is deliberately excluded: in some months it equals the target
# rate per mile, and in Aug/Nov/Dec it is noise (see freight_rate/eda.py).
FEATURES = [
    "log_distance",
    "equipment",
    "weight",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "market_index",
    "daily_market_index",
]

# Training rows whose log rate is further than this from a first-pass fit are
# treated as label errors. 0.4 in log space is roughly a 1.5x mismatch.
OUTLIER_LOG_THRESHOLD = 0.4

LGBM_PARAMS = {
    "objective": "regression",
    "learning_rate": 0.03,
    "n_estimators": 1500,
    "num_leaves": 31,
    "min_child_samples": 40,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.9,
    "random_state": 42,
    "verbose": -1,
}

# Smaller models used only for outlier screening and trend estimation.
SCREEN_ESTIMATORS = 400
TREND_ESTIMATORS = 600
TREND_FOLDS = 5
TREND_ITERATIONS = 2
