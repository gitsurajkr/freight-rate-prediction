"""Out-of-time and unseen-city validation of the rate model."""

from collections.abc import Callable

import numpy as np
import pandas as pd

from freight_rate import config
from freight_rate.model import FreightRateModel


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """MAE, RMSE, MAPE and median APE (percent) for rate predictions."""
    error = predicted - actual
    pct_error = np.abs(error) / actual * 100
    return {
        "MAE": float(np.mean(np.abs(error))),
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "MAPE": float(np.mean(pct_error)),
        "MedAPE": float(np.median(pct_error)),
    }


def baseline_predict(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Naive benchmark: median rate per mile for the equipment type x distance."""
    rate_per_mile = (train[config.TARGET] / train["distance"]).groupby(train["equipment"]).median()
    return test["equipment"].map(rate_per_mile).to_numpy() * test["distance"].to_numpy()


def time_backtest(
    loads: pd.DataFrame,
    daily_index: pd.Series,
    test_months: list[int],
    gap_months: int = 0,
    make_model: Callable[[pd.Series], FreightRateModel] = FreightRateModel,
) -> pd.DataFrame:
    """Expanding-window backtest: train on months before the test month.

    gap_months leaves months out between train and test. With gap 1 the
    model forecasts ~1-2 months ahead, like the Nov-Dec validation set
    after an October training cut-off. make_model builds the model from the
    daily index; ablations pass variants of FreightRateModel here.
    """
    month = loads["date"].dt.month
    rows = []
    for test_month in test_months:
        train = loads[month < test_month - gap_months]
        test = loads[month == test_month]
        model = make_model(daily_index).fit(train)
        actual = test[config.TARGET].to_numpy()
        rows.append(
            {
                "test_month": test_month,
                "gap_months": gap_months,
                "train_rows": len(train),
                "test_rows": len(test),
                "model": "lightgbm",
                **regression_metrics(actual, model.predict(test)),
            }
        )
        rows.append(
            {
                "test_month": test_month,
                "gap_months": gap_months,
                "train_rows": len(train),
                "test_rows": len(test),
                "model": "baseline",
                **regression_metrics(actual, baseline_predict(train, test)),
            }
        )
    return pd.DataFrame(rows)


def unseen_city_check(
    loads: pd.DataFrame,
    daily_index: pd.Series,
    n_cities: int = 8,
    seeds: tuple[int, ...] = (0, 1, 2),
) -> pd.DataFrame:
    """Hold out whole cities to mimic the 8 validation cities never seen in training.

    Test rows touch a held-out city at pickup or delivery; training rows
    touch none of them.
    """
    cities = np.array(sorted(set(loads["pickup"]) | set(loads["delivery"])))
    rows = []
    for seed in seeds:
        held_out = np.random.default_rng(seed).choice(cities, size=n_cities, replace=False)
        touches = loads["pickup"].isin(held_out) | loads["delivery"].isin(held_out)
        train, test = loads[~touches], loads[touches]
        model = FreightRateModel(daily_index).fit(train)
        rows.append(
            {
                "seed": seed,
                "held_out_cities": ", ".join(held_out),
                "train_rows": len(train),
                "test_rows": len(test),
                **regression_metrics(test[config.TARGET].to_numpy(), model.predict(test)),
            }
        )
    return pd.DataFrame(rows)
