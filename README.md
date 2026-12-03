# Freight Rate Prediction

Predicts `posted_rate` for freight loads. Assessment instructions are in
`Freight_Rate_ML_Assessment.pdf`.

## Quick start

Requires Python 3.10+ (tested on 3.12).

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt

python -m freight_rate.eda          # data findings -> reports/eda_summary.json + figures
python -m freight_rate.pipeline     # backtests, final model, both prediction files
python -m freight_rate.ablations    # rejected alternatives -> reports/ablations.csv (~8 min)
python score.py --predictions validation_predictions.csv \
                --december-predictions data/december_chart_inputs.csv
python scripts/build_report.py      # reports/report.docx
python -m pytest -q                 # unit tests
ruff check . && ruff format --check .
```

`python -m freight_rate.pipeline --skip-validation` only trains and predicts (about 1 minute).

CI (`.github/workflows/ci.yml`) runs lint, the unit tests, and the pipeline plus scorer on every push.

## Outputs

| File | What |
|---|---|
| `validation_predictions.csv` | `load_id,predicted_rate` for all 12,000 validation loads |
| `data/december_chart_inputs.csv` | `predicted_rate` filled for the 31 fixed December loads |
| `scorer_results/candidate_december.png` | Chart made by `score.py` |
| `reports/report.docx` | Approach, data split, validation results, December chart |
| `reports/time_backtest.csv`, `reports/unseen_city_check.csv`, `reports/metrics.json` | Validation results |
| `reports/ablations.csv` | Backtests of the rejected alternatives |

## Project layout

```
freight_rate/
  config.py      paths, feature list, model settings
  data.py        loading, input cleaning, city coordinates
  features.py    daily market index and the feature matrix
  model.py       FreightRateModel: outlier screen -> trend -> LightGBM
  validation.py  time backtests, unseen-city check, metrics
  eda.py         reproducible data findings and figures
  pipeline.py    end-to-end run
  ablations.py   backtests of rejected design choices
scripts/build_report.py
tests/
```

## Approach

**Key findings from the data**

- Training covers Jan-Oct 2025 and validation covers Nov-Dec 2025, so this is a forecast.
  Validation therefore uses time-ordered splits, not random K-fold.
- `quote_signal` leaks the target. In 5 training months it equals the rate per mile for ~93% of
  loads. In 4 other months it rises with distance instead, and in Aug/Nov/Dec it carries no signal.
  Validation looks like August, so the feature is **dropped**.
- The **daily average** `market_index` tracks the daily rate level closely (corr ~0.7). It is computed
  across train and validation rows (features only, no target), which also gives real
  market values for every December chart date.
- After accounting for the market index, rates drift upward ~0.5% per month.
- 8 validation cities never appear in training, so cities enter the model via lat/lon.

**Data-quality handling**

| Issue | Handling |
|---|---|
| Negative weights | Sign error: absolute value |
| Missing weight | Left as NaN (LightGBM handles it) |
| Missing market_index | That day's average index |
| ~1% rates 2-7x off for their lane | Dropped by a first-pass model (log error > 0.4) |

**Model** (`freight_rate/model.py`)

1. Screen out label outliers with a quick LightGBM fit.
2. Estimate a linear trend in log rate from out-of-fold residuals. Trees cannot
   extrapolate past October, so the trend carries the drift into Nov-Dec.
3. LightGBM on the detrended log rate. Prediction = `exp(trees + trend * days)`.

**Validation** (`freight_rate/validation.py`)

- Expanding-window backtest on Aug, Sep and Oct, each trained on all earlier months.
- Gap 1 skips a month between train and test, so predictions are 1-2 months ahead, like the submission.
- An unseen-city check holds out 8 whole cities, repeated 3 times.
- Compared against a baseline: median rate per mile by equipment x distance.

## Results

Backtest mean over Aug-Oct (from `reports/time_backtest.csv`):

| Setup | Model | MAE ($) | MAPE (%) | Median APE (%) |
|---|---|---|---|---|
| Next month (gap 0) | LightGBM | 104 | 4.6 | 1.9 |
| Next month (gap 0) | Baseline | 233 | 10.5 | 6.9 |
| 1-2 months ahead (gap 1) | LightGBM | 114 | 5.0 | 2.3 |
| 1-2 months ahead (gap 1) | Baseline | 232 | 10.5 | 6.9 |
| Unseen cities | LightGBM | 102 | 4.3 | 1.7 |

RMSE stays around $620 for every model because test months are scored on all rows,
including the ~1% of loads with likely-wrong labels. The final model trains on all
Jan-Oct data, drops 677 outlier rows and uses a trend of +0.53% per 30 days.

**Rejected alternatives** (`reports/ablations.csv`, 1-2 months ahead):

| Variant | MAE, Aug-Oct mean ($) | MAE, August ($) |
|---|---|---|
| Final model | 114 | 92 |
| + `quote_signal` | 110 | 130 |
| No trend term | 153 | 116 |
| Day-number feature instead of trend | 130 | 159 |

`quote_signal` only helps on average because September is a leak month. In August, the
month where it behaves as it does in Nov-Dec, it makes errors 41% worse.
