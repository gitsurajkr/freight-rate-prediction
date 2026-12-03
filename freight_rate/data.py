"""Loading and cleaning of the raw load files."""

from pathlib import Path

import pandas as pd


def load_loads(path: Path) -> pd.DataFrame:
    """Read a loads CSV and parse its date column."""
    return pd.read_csv(path, parse_dates=["date"])


def clean_loads(loads: pd.DataFrame) -> pd.DataFrame:
    """Fix input data-quality issues that do not depend on the target.

    - Negative weights are sign errors, so take the absolute value.
    - Missing weight and market_index stay NaN: LightGBM handles missing
      values, and market_index is filled later from the daily average.
    """
    cleaned = loads.copy()
    cleaned["weight"] = cleaned["weight"].abs()
    return cleaned


def city_coordinates(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Build a city -> (lat, lon) table from pickup and delivery columns."""
    parts = []
    for frame in frames:
        for side in ("pickup", "delivery"):
            part = frame[[side, f"{side}_lat", f"{side}_lon"]]
            parts.append(part.set_axis(["city", "lat", "lon"], axis=1))
    return pd.concat(parts).drop_duplicates("city").set_index("city")


def attach_coordinates(loads: pd.DataFrame, coordinates: pd.DataFrame) -> pd.DataFrame:
    """Add pickup/delivery lat-lon columns to rows that only have city names."""
    result = loads.copy()
    for side in ("pickup", "delivery"):
        missing = set(result[side]) - set(coordinates.index)
        if missing:
            raise ValueError(f"No coordinates for {side} cities: {sorted(missing)}")
        result[f"{side}_lat"] = result[side].map(coordinates["lat"])
        result[f"{side}_lon"] = result[side].map(coordinates["lon"])
    return result
