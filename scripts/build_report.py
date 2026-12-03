"""Build reports/report.docx from saved metrics, figures and the scorer chart.

Run after the pipeline and score.py:
    python -m freight_rate.eda
    python -m freight_rate.pipeline
    python -m freight_rate.ablations
    python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
    python scripts/build_report.py
"""

import json
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
CHART = ROOT / "scorer_results" / "candidate_december.png"


def add_table(document: Document, frame: pd.DataFrame) -> None:
    table = document.add_table(rows=1, cols=len(frame.columns))
    table.style = "Light Grid Accent 1"
    for cell, name in zip(table.rows[0].cells, frame.columns, strict=True):
        cell.text = str(name)
    for _, row in frame.iterrows():
        for cell, value in zip(table.add_row().cells, row, strict=True):
            cell.text = f"{value:,.2f}" if isinstance(value, float) else str(value)
    for row in table.rows:
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                for run in paragraph.runs:
                    run.font.size = Pt(9)


def bullets(document: Document, items: list[str]) -> None:
    for item in items:
        document.add_paragraph(item, style="List Bullet")


def add_ablation_section(doc: Document, ablations: pd.DataFrame) -> None:
    """Compare the final model with the alternatives it rejects (freight_rate/ablations.py)."""
    metrics = ["MAE", "MAPE", "MedAPE"]
    ahead = ablations[ablations["gap_months"] == 1]
    mean_ahead = ahead.groupby("variant", sort=False)[metrics].mean().reset_index()
    august = ahead[ahead["test_month"] == 8][["variant", *metrics]]

    doc.add_heading("Alternatives tested", level=2)
    doc.add_paragraph(
        "Each variant changes one thing versus the final model and uses the same 1-2 months ahead "
        "backtest. Mean over Aug-Oct:"
    )
    add_table(doc, mean_ahead)
    doc.add_paragraph("")
    doc.add_paragraph("August only, the one training month where quote_signal behaves like Nov-Dec:")
    add_table(doc, august)
    doc.add_paragraph("")
    bullets(
        doc,
        [
            "quote_signal looks slightly helpful on average only because September is a leak month. "
            "In August, where it behaves as it does in validation, it makes predictions clearly worse, "
            "so it is excluded.",
            "Without the trend term, errors rise sharply: trees alone keep predicting the average past level.",
            "A day-number feature is competitive one month ahead but degrades two months ahead, "
            "because trees carry the last training level forward unchanged.",
        ],
    )


def main() -> None:
    required = [REPORTS / "metrics.json", REPORTS / "eda_summary.json", REPORTS / "ablations.csv", CHART]
    for path in required:
        if not path.exists():
            sys.exit(f"Missing {path.relative_to(ROOT)}: run the steps in this script's docstring first.")

    metrics = json.loads((REPORTS / "metrics.json").read_text())
    eda = json.loads((REPORTS / "eda_summary.json").read_text())
    backtest = pd.read_csv(REPORTS / "time_backtest.csv")
    cities = pd.read_csv(REPORTS / "unseen_city_check.csv")
    ablations = pd.read_csv(REPORTS / "ablations.csv")
    final = metrics["final_model"]

    model_rows = backtest[backtest["model"] == "lightgbm"]
    gap1 = model_rows[model_rows["gap_months"] == 1]
    base_gap1 = backtest[(backtest["model"] == "baseline") & (backtest["gap_months"] == 1)]

    doc = Document()
    doc.add_heading("Freight Rate Prediction: Approach and Validation", level=0)

    doc.add_heading("Summary", level=1)
    doc.add_paragraph(
        "The model predicts posted_rate for each load with LightGBM on the log rate, "
        "using distance, equipment, weight, pickup/delivery coordinates and a daily market index. "
        "A linear time trend is estimated separately so predictions can extend past the last "
        "training date. quote_signal is excluded because it leaks the target in some training "
        "months and carries no signal in the validation months."
    )
    doc.add_paragraph(
        f"In the backtest that matches the submission setup (1-2 months ahead), the model's "
        f"median absolute percentage error is {gap1['MedAPE'].mean():.2f}% and its MAE is "
        f"${gap1['MAE'].mean():,.0f}. The rate-per-mile baseline scores {base_gap1['MedAPE'].mean():.2f}% "
        f"and ${base_gap1['MAE'].mean():,.0f}."
    )

    doc.add_heading("Data exploration and quality issues", level=1)
    doc.add_paragraph(
        f"Training data: {eda['train_rows']:,} labeled loads from {eda['train_dates'][0]} to "
        f"{eda['train_dates'][1]}. Validation: {eda['validation_rows']:,} loads from "
        f"{eda['validation_dates'][0]} to {eda['validation_dates'][1]}. The validation set is the "
        "two months after training, so this is a forecasting problem and the split must respect time."
    )
    issues = pd.DataFrame(
        [
            [
                "Negative weight",
                f"{eda['negative_weight']['train']} train / {eda['negative_weight']['validation']} val",
                "Sign error: take absolute value",
            ],
            [
                "Missing weight",
                f"{eda['missing_weight']['train']} / {eda['missing_weight']['validation']}",
                "Left missing; LightGBM routes NaN natively",
            ],
            [
                "Weight capped at 47,500 lb",
                f"{eda['weight_at_47500_cap']} train",
                "Kept; weight has little effect on rate",
            ],
            [
                "Missing market_index",
                f"{eda['missing_market_index']['train']} / {eda['missing_market_index']['validation']}",
                "Filled with that day's average index",
            ],
            [
                "Distance floored at 70 mi",
                f"{eda['distance_at_70_floor']} train",
                "Kept; rates match the stated distance",
            ],
            [
                "Rate per mile < $1 or > $5",
                f"{eda['rate_per_mile_below_1'] + eda['rate_per_mile_above_5']} train",
                f"Label errors: {final['outliers_removed']} rows dropped by a first-pass model",
            ],
            [
                "Cities not in training",
                f"{len(eda['unseen_validation_cities'])} cities, "
                f"{eda['validation_rows_touching_unseen_city']:,} val rows",
                "Use coordinates, not city names, as features",
            ],
            ["quote_signal leakage", "5 of 10 training months", "Feature dropped (see below)"],
        ],
        columns=["Issue", "Count", "Handling"],
    )
    add_table(doc, issues)

    doc.add_heading("quote_signal leaks the target", level=2)
    doc.add_paragraph(
        "In January, February, March, June and September, quote_signal is within 2% of the actual "
        "rate per mile for about 93% of loads. In April, May, July and October it moves the opposite "
        "way, rising with distance. In August, November and December it is unrelated to distance. "
        "A model trained with it learns the leak and fails when the leak is absent. "
        "The validation months match August, so the feature was dropped."
    )
    doc.add_picture(str(REPORTS / "quote_signal_by_month.png"), width=Inches(6))

    doc.add_heading("Market level drives rates", level=2)
    doc.add_paragraph(
        "The daily average market_index correlates about 0.7 with the daily rate level, while each "
        "load's deviation from that day's average adds little. The model therefore uses the daily "
        "average as a feature. It is computed from the unlabeled validation rows as well, which "
        "gives real market values for every November and December date. After accounting for the "
        "market index, rates still drift upward through the year, which the trend term captures."
    )
    doc.add_picture(str(REPORTS / "market_level.png"), width=Inches(6))

    doc.add_heading("Model", level=1)
    bullets(
        doc,
        [
            "Target: log(posted_rate). Errors scale with load size, and the log target makes them proportional.",
            "Features: " + ", ".join(final["features"]) + ".",
            "Step 1, outlier screen: a quick first-pass model drops training rows more than ~1.5x away from its fit.",
            "Step 2, trend: the slope of out-of-fold residuals against date, "
            f"{final['trend_pct_per_30_days']:+.2f}% per 30 days on the full data.",
            "Step 3, LightGBM on the detrended log rate. The prediction adds the trend back and converts with exp().",
            "Why LightGBM: it captures nonlinear distance, equipment and regional effects, handles missing values "
            "natively, and trains in seconds on 48k rows. Trees cannot extrapolate in time, which is why the "
            "trend is modelled separately.",
        ],
    )
    add_ablation_section(doc, ablations)

    doc.add_heading("Validation and data split", level=1)
    bullets(
        doc,
        [
            "Random K-fold would mix future and past loads and hide drift, so it was not used to evaluate the model.",
            "Expanding-window backtest: for each test month (Aug, Sep, Oct), train on all earlier months.",
            "Gap 0 tests the month right after training. Gap 1 skips a month, so predictions are 1-2 months ahead, "
            "matching the Nov-Dec validation after an October cut-off.",
            "Unseen-city check: hold out 8 random cities entirely (3 repeats), since 8 validation cities are new.",
            "Test months are scored on all rows, including suspected label errors, "
            "so RMSE is dominated by those few rows. MAE and median APE are the more informative metrics.",
            "The final model is trained on all January to October data.",
        ],
    )
    table = backtest[["gap_months", "test_month", "model", "MAE", "RMSE", "MAPE", "MedAPE"]]
    add_table(doc, table)
    doc.add_paragraph("")
    doc.add_paragraph("Unseen-city check (all rows touching a held-out city):")
    add_table(doc, cities[["seed", "test_rows", "MAE", "RMSE", "MAPE", "MedAPE"]])

    doc.add_heading("December 2025 prediction chart", level=1)
    doc.add_paragraph(
        "Fixed load: Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb; only the date changes. "
        "Day-to-day movement comes from the daily market index observed in the validation file for each "
        "December date, plus the small upward trend."
    )
    doc.add_picture(str(CHART), width=Inches(6.3))

    doc.add_heading("Limitations", level=1)
    bullets(
        doc,
        [
            "The trend is linear and fitted on 10 months. It is reasonable over a 2-month horizon "
            "but should not be extrapolated far.",
            "There is no December in training, so any seasonal holiday effect is not modelled.",
            "City coordinates are inconsistent for a few lanes (e.g., New Orleans to Shreveport is 7 miles "
            "by coordinates), so the stated distance is trusted over coordinate-derived distance.",
        ],
    )

    output = REPORTS / "report.docx"
    doc.save(output)
    print(f"Wrote {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
