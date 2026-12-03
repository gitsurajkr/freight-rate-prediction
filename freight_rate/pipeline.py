"""End-to-end run: validate, train on all labeled data, write predictions.

Run with: python -m freight_rate.pipeline [--skip-validation]
"""

import argparse
import json

import pandas as pd

from freight_rate import config
from freight_rate.data import attach_coordinates, city_coordinates, clean_loads, load_loads
from freight_rate.features import daily_market_index
from freight_rate.model import FreightRateModel
from freight_rate.validation import time_backtest, unseen_city_check

BACKTEST_MONTHS = [8, 9, 10]


def run_validation(train: pd.DataFrame, daily_index: pd.Series) -> dict:
    """Run every validation scheme, save tables, and return a summary."""
    backtests = pd.concat(
        [time_backtest(train, daily_index, BACKTEST_MONTHS, gap_months=gap) for gap in (0, 1)],
        ignore_index=True,
    )
    cities = unseen_city_check(train, daily_index)
    backtests.to_csv(config.REPORTS_DIR / "time_backtest.csv", index=False)
    cities.to_csv(config.REPORTS_DIR / "unseen_city_check.csv", index=False)

    metric_cols = ["MAE", "RMSE", "MAPE", "MedAPE"]
    print("\nTime backtest (expanding window):")
    print(backtests.round(2).to_string(index=False))
    print("\nUnseen-city check:")
    print(cities.drop(columns="held_out_cities").round(2).to_string(index=False))
    return {
        "time_backtest_mean": backtests.groupby(["gap_months", "model"])[metric_cols]
        .mean()
        .round(2)
        .reset_index()
        .to_dict(orient="records"),
        "unseen_city_mean": cities[metric_cols].mean().round(2).to_dict(),
    }


def write_validation_predictions(model: FreightRateModel, validation: pd.DataFrame) -> None:
    """Fill the template in its original load_id order and save it."""
    template = pd.read_csv(config.TEMPLATE_PATH)
    predicted = pd.Series(model.predict(validation), index=validation["load_id"])
    template["predicted_rate"] = template["load_id"].map(predicted).round(2)
    if template["predicted_rate"].isna().any():
        raise ValueError("Some template load_ids have no prediction")
    template.to_csv(config.PREDICTIONS_PATH, index=False)
    print(f"Wrote {len(template):,} predictions to {config.PREDICTIONS_PATH.name}")


def write_december_predictions(model: FreightRateModel, coordinates: pd.DataFrame) -> None:
    """Fill predicted_rate in the December chart file, keeping its columns."""
    december = pd.read_csv(config.DECEMBER_PATH)
    loads = attach_coordinates(december.assign(date=pd.to_datetime(december["date"])), coordinates)
    december["predicted_rate"] = model.predict(clean_loads(loads)).round(2)
    december.to_csv(config.DECEMBER_PATH, index=False)
    print(f"Filled December chart inputs: {config.DECEMBER_PATH.relative_to(config.ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-validation", action="store_true", help="only train and predict")
    args = parser.parse_args()
    config.REPORTS_DIR.mkdir(exist_ok=True)

    train = clean_loads(load_loads(config.TRAIN_PATH))
    validation = clean_loads(load_loads(config.VALIDATION_PATH))
    # Daily market level comes from features only, so unlabeled
    # validation rows also supply Nov-Dec values for the forecast dates.
    daily_index = daily_market_index([train, validation])
    coordinates = city_coordinates([train, validation])

    # Start from the saved summary so --skip-validation keeps earlier validation results.
    metrics_path = config.REPORTS_DIR / "metrics.json"
    summary = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    if not args.skip_validation:
        summary["validation"] = run_validation(train, daily_index)

    model = FreightRateModel(daily_index).fit(train)
    summary["final_model"] = {
        "training_rows": len(train),
        "outliers_removed": model.n_outliers_removed,
        "trend_pct_per_30_days": round(model.trend_per_day * 30 * 100, 3),
        "features": config.FEATURES,
    }
    print(f"\nFinal model: {json.dumps(summary['final_model'])}")

    write_validation_predictions(model, validation)
    write_december_predictions(model, coordinates)
    metrics_path.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
