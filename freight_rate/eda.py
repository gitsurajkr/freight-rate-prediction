"""Reproduce the key data findings and save them for the report.

Run with: python -m freight_rate.eda
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from freight_rate import config
from freight_rate.data import load_loads


def data_quality_summary(train: pd.DataFrame, validation: pd.DataFrame) -> dict:
    """Counts of the data-quality issues found in the raw files."""
    rate_per_mile = train[config.TARGET] / train["distance"]
    train_cities = set(train["pickup"]) | set(train["delivery"])
    validation_cities = set(validation["pickup"]) | set(validation["delivery"])
    unseen = sorted(validation_cities - train_cities)
    touches_unseen = validation["pickup"].isin(unseen) | validation["delivery"].isin(unseen)
    return {
        "train_rows": len(train),
        "validation_rows": len(validation),
        "train_dates": [str(train["date"].min().date()), str(train["date"].max().date())],
        "validation_dates": [str(validation["date"].min().date()), str(validation["date"].max().date())],
        "missing_weight": {
            "train": int(train["weight"].isna().sum()),
            "validation": int(validation["weight"].isna().sum()),
        },
        "negative_weight": {
            "train": int((train["weight"] < 0).sum()),
            "validation": int((validation["weight"] < 0).sum()),
        },
        "weight_at_47500_cap": int((train["weight"].abs() == 47_500).sum()),
        "missing_market_index": {
            "train": int(train["market_index"].isna().sum()),
            "validation": int(validation["market_index"].isna().sum()),
        },
        "distance_at_70_floor": int((train["distance"] == 70).sum()),
        "rate_per_mile_below_1": int((rate_per_mile < 1).sum()),
        "rate_per_mile_above_5": int((rate_per_mile > 5).sum()),
        "unseen_validation_cities": unseen,
        "validation_rows_touching_unseen_city": int(touches_unseen.sum()),
    }


def quote_signal_by_month(train: pd.DataFrame, validation: pd.DataFrame) -> pd.DataFrame:
    """How quote_signal relates to the target and to distance, month by month.

    share_matches_rate: fraction of loads where quote_signal is within 2% of
    the actual rate per mile (training months only).
    corr_with_log_distance: true rate per mile falls with distance
    (corr ~ -0.6), so a quote that tracks the rate is strongly negative.
    """
    rows = []
    # Validation rows have no target, so their share_matches_rate is NaN.
    loads = pd.concat([train, validation], ignore_index=True)
    for month, group in loads.groupby(loads["date"].dt.month):
        has_target = group[config.TARGET].notna().all()
        ratio = group["quote_signal"] / (group[config.TARGET] / group["distance"])
        rows.append(
            {
                "month": month,
                "share_matches_rate": float(((ratio - 1).abs() < 0.02).mean()) if has_target else np.nan,
                "corr_with_log_distance": float(np.corrcoef(group["quote_signal"], np.log(group["distance"]))[0, 1]),
            }
        )
    return pd.DataFrame(rows)


def plot_quote_signal(table: pd.DataFrame, path) -> None:
    figure, axis = plt.subplots(figsize=(8, 3.6), dpi=150)
    colors = ["#2E7D6B" if m <= 10 else "#C0504D" for m in table["month"]]
    axis.bar(table["month"], table["corr_with_log_distance"], color=colors)
    axis.axhline(0, color="#666", linewidth=0.8)
    axis.set_xticks(table["month"])
    axis.set_xlabel("Month of 2025 (red = validation months)")
    axis.set_ylabel("corr(quote_signal, log distance)")
    axis.set_title("quote_signal changes meaning month to month", loc="left", fontweight="bold")
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def plot_market_level(train: pd.DataFrame, path) -> None:
    """Daily median rate per mile next to the daily mean market_index."""
    daily = train.assign(rate_per_mile=train[config.TARGET] / train["distance"]).groupby("date")
    figure, left = plt.subplots(figsize=(8, 3.6), dpi=150)
    left.plot(daily["rate_per_mile"].median(), color="#064A56", linewidth=1.2, label="median rate / mile")
    left.set_ylabel("Median rate per mile ($)")
    right = left.twinx()
    right.plot(daily["market_index"].mean(), color="#D98C2B", linewidth=1.0, alpha=0.8, label="mean market_index")
    right.set_ylabel("Mean market_index")
    left.set_title("Daily rate level tracks the daily market index", loc="left", fontweight="bold")
    figure.legend(loc="upper left", bbox_to_anchor=(0.08, 0.88), fontsize=8, frameon=False)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def main() -> None:
    config.REPORTS_DIR.mkdir(exist_ok=True)
    train = load_loads(config.TRAIN_PATH)
    validation = load_loads(config.VALIDATION_PATH)

    summary = data_quality_summary(train, validation)
    quote_table = quote_signal_by_month(train, validation)
    # Round-trip through to_json so NaN becomes null (NaN is not valid JSON).
    summary["quote_signal_by_month"] = json.loads(quote_table.round(3).to_json(orient="records"))

    (config.REPORTS_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2))
    plot_quote_signal(quote_table, config.REPORTS_DIR / "quote_signal_by_month.png")
    plot_market_level(train, config.REPORTS_DIR / "market_level.png")

    print(json.dumps({k: v for k, v in summary.items() if k != "quote_signal_by_month"}, indent=2))
    print(quote_table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
