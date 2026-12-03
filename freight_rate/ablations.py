"""Backtest the design alternatives the final model rejects.

Run with: python -m freight_rate.ablations   (about 8 minutes)

Each variant changes one thing versus the final model, and all use the
same expanding-window backtest as the pipeline (Aug-Oct, gap 0 and 1).
"""

from functools import partial

import pandas as pd

from freight_rate import config
from freight_rate.data import clean_loads, load_loads
from freight_rate.features import daily_market_index
from freight_rate.model import FreightRateModel
from freight_rate.pipeline import BACKTEST_MONTHS
from freight_rate.validation import time_backtest

VARIANTS = {
    "final (detrended, no quote_signal)": partial(FreightRateModel),
    "+ quote_signal": partial(FreightRateModel, features=config.FEATURES + ["quote_signal"]),
    "no trend": partial(FreightRateModel, detrend=False),
    "day_number feature instead of trend": partial(
        FreightRateModel, features=config.FEATURES + ["day_number"], detrend=False
    ),
}

METRICS = ["MAE", "RMSE", "MAPE", "MedAPE"]


def main() -> None:
    config.REPORTS_DIR.mkdir(exist_ok=True)
    train = clean_loads(load_loads(config.TRAIN_PATH))
    validation = clean_loads(load_loads(config.VALIDATION_PATH))
    daily_index = daily_market_index([train, validation])

    results = []
    for name, make_model in VARIANTS.items():
        for gap in (0, 1):
            print(f"Backtesting: {name}, gap {gap}")
            backtest = time_backtest(train, daily_index, BACKTEST_MONTHS, gap, make_model)
            # Baseline rows are the same for every variant; keep model rows only.
            results.append(backtest[backtest["model"] == "lightgbm"].assign(variant=name))

    per_month = pd.concat(results, ignore_index=True)
    per_month.to_csv(config.REPORTS_DIR / "ablations.csv", index=False)

    summary = per_month.groupby(["gap_months", "variant"], sort=False)[METRICS].mean().round(2)
    print("\nMean over test months:")
    print(summary.to_string())
    print("\nAugust only (the month whose quote_signal behaves like Nov-Dec):")
    august = per_month[per_month["test_month"] == 8].set_index(["gap_months", "variant"])
    print(august[METRICS].round(2).to_string())


if __name__ == "__main__":
    main()
