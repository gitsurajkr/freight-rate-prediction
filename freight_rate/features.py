"""Feature construction for the rate model."""

import numpy as np
import pandas as pd

from freight_rate.config import EQUIPMENT_TYPES, FEATURES, REFERENCE_DATE


def daily_market_index(frames: list[pd.DataFrame]) -> pd.Series:
    """Average market_index per date across all supplied loads.

    Rates follow the day's market level much more than each load's own
    index value, so this daily mean is the main market signal. It uses
    input features only (no target), so unlabeled validation rows can
    contribute their dates too.
    """
    loads = pd.concat([frame[["date", "market_index"]] for frame in frames])
    return loads.groupby("date")["market_index"].mean()


def days_since_reference(dates: pd.Series) -> np.ndarray:
    """Whole days between each date and REFERENCE_DATE."""
    return (dates - REFERENCE_DATE).dt.days.to_numpy()


def build_features(
    loads: pd.DataFrame,
    daily_index: pd.Series,
    feature_names: list[str] = FEATURES,
) -> pd.DataFrame:
    """Return the model feature matrix for cleaned loads.

    feature_names may also include "quote_signal" or "day_number", which
    the final model excludes; scripts/ablations.py uses them to show why.
    """
    day_level = loads["date"].map(daily_index)
    if day_level.isna().any():
        missing = loads.loc[day_level.isna(), "date"].dt.date.unique()
        raise ValueError(f"No daily market index for dates: {missing[:5]}")

    # Rows without their own market_index (or the December chart rows,
    # which lack the column) use the day's average.
    own_index = loads["market_index"] if "market_index" in loads else np.nan
    features = pd.DataFrame(
        {
            "log_distance": np.log(loads["distance"]),
            "equipment": pd.Categorical(loads["equipment"], categories=EQUIPMENT_TYPES),
            "weight": loads["weight"],
            "pickup_lat": loads["pickup_lat"],
            "pickup_lon": loads["pickup_lon"],
            "delivery_lat": loads["delivery_lat"],
            "delivery_lon": loads["delivery_lon"],
            "market_index": pd.Series(own_index, index=loads.index).fillna(day_level),
            "daily_market_index": day_level,
        },
        index=loads.index,
    )
    if features["equipment"].isna().any():
        raise ValueError("Unknown equipment type in input")
    if "quote_signal" in feature_names:
        features["quote_signal"] = loads["quote_signal"]
    if "day_number" in feature_names:
        features["day_number"] = days_since_reference(loads["date"])
    return features[feature_names]
