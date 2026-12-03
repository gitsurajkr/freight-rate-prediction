"""Unit tests on small synthetic data, so they run in seconds."""

import numpy as np
import pandas as pd
import pytest

from freight_rate.config import FEATURES
from freight_rate.data import attach_coordinates, city_coordinates, clean_loads
from freight_rate.features import build_features, daily_market_index
from freight_rate.model import FreightRateModel
from freight_rate.validation import regression_metrics

CITIES = {"A": (30.0, -90.0), "B": (35.0, -85.0), "C": (40.0, -80.0)}


def make_loads(n: int = 600, seed: int = 0) -> pd.DataFrame:
    """Synthetic loads whose rate grows with distance, market level and time."""
    rng = np.random.default_rng(seed)
    pickup = rng.choice(list(CITIES), n)
    delivery = np.array([rng.choice([c for c in CITIES if c != p]) for p in pickup])
    dates = pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 120, n), unit="D")
    distance = rng.uniform(100, 2000, n)
    market = rng.uniform(0.8, 1.2, n)
    days = (dates - pd.Timestamp("2025-01-01")).days.to_numpy()
    rate = 2.0 * distance * market * np.exp(0.0005 * days) * rng.lognormal(0, 0.02, n)
    return pd.DataFrame(
        {
            "load_id": [f"L{i}" for i in range(n)],
            "pickup": pickup,
            "delivery": delivery,
            "pickup_lat": [CITIES[c][0] for c in pickup],
            "pickup_lon": [CITIES[c][1] for c in pickup],
            "delivery_lat": [CITIES[c][0] for c in delivery],
            "delivery_lon": [CITIES[c][1] for c in delivery],
            "distance": distance,
            "equipment": rng.choice(["Dry Van", "Flatbed", "Reefer"], n),
            "weight": rng.uniform(10_000, 45_000, n),
            "date": dates,
            "market_index": market,
            "quote_signal": rng.uniform(1, 3, n),
            "posted_rate": rate,
        }
    )


def test_clean_loads_fixes_negative_weight_only():
    loads = pd.DataFrame({"weight": [-30_000.0, 20_000.0, np.nan]})
    cleaned = clean_loads(loads)
    assert cleaned["weight"].iloc[0] == 30_000
    assert cleaned["weight"].iloc[1] == 20_000
    assert np.isnan(cleaned["weight"].iloc[2])
    assert loads["weight"].iloc[0] == -30_000  # input not mutated


def test_missing_market_index_uses_daily_mean():
    loads = make_loads(50)
    loads.loc[loads.index[0], "market_index"] = np.nan
    daily = daily_market_index([loads])
    features = build_features(loads, daily)
    assert features["market_index"].iloc[0] == pytest.approx(daily[loads["date"].iloc[0]])
    assert "quote_signal" not in features.columns


def test_build_features_works_without_market_index_column():
    loads = make_loads(20)
    daily = daily_market_index([loads])
    features = build_features(loads.drop(columns="market_index"), daily)
    assert features["market_index"].equals(features["daily_market_index"])


def test_build_features_rejects_unknown_date():
    loads = make_loads(20)
    daily = daily_market_index([loads.iloc[:5]])
    with pytest.raises(ValueError, match="No daily market index"):
        build_features(loads.iloc[5:].assign(date=pd.Timestamp("2030-01-01")), daily)


def test_attach_coordinates_round_trip():
    loads = make_loads(30)
    coords = city_coordinates([loads])
    rebuilt = attach_coordinates(loads[["pickup", "delivery"]], coords)
    assert np.allclose(rebuilt["pickup_lat"], loads["pickup_lat"])
    with pytest.raises(ValueError, match="No coordinates"):
        attach_coordinates(pd.DataFrame({"pickup": ["Z"], "delivery": ["A"]}), coords)


def test_model_removes_outliers_and_learns_trend():
    loads = make_loads(800)
    loads.loc[loads.index[:8], "posted_rate"] *= 5  # injected label errors
    model = FreightRateModel(daily_market_index([loads]), params={"n_estimators": 300}).fit(loads)

    assert model.n_outliers_removed >= 8
    assert model.trend_per_day == pytest.approx(0.0005, abs=0.0002)

    clean = loads.iloc[8:]
    metrics = regression_metrics(clean["posted_rate"].to_numpy(), model.predict(clean))
    assert metrics["MedAPE"] < 5


def test_regression_metrics_values():
    metrics = regression_metrics(np.array([100.0, 200.0]), np.array([110.0, 180.0]))
    assert metrics["MAE"] == pytest.approx(15)
    assert metrics["MAPE"] == pytest.approx(10)


def test_ablation_features_are_opt_in():
    loads = make_loads(20)
    daily = daily_market_index([loads])
    extra = build_features(loads, daily, FEATURES + ["quote_signal", "day_number"])
    assert extra["quote_signal"].equals(loads["quote_signal"])
    assert extra["day_number"].min() >= 0


def test_model_without_detrend_has_zero_trend():
    loads = make_loads(300)
    model = FreightRateModel(daily_market_index([loads]), params={"n_estimators": 50}, detrend=False).fit(loads)
    assert model.trend_per_day == 0.0
