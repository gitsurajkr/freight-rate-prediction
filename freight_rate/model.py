"""Freight rate model: gradient-boosted trees on a detrended log rate."""

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from freight_rate import config
from freight_rate.features import build_features, days_since_reference


class FreightRateModel:
    """Predicts posted_rate in three steps.

    1. Screen out label outliers with a quick first-pass model.
    2. Estimate a linear time trend in log rate from out-of-fold residuals.
       Trees cannot extrapolate past the last training date, so the trend
       carries the market drift into future months.
    3. Fit LightGBM on log rate with that trend removed.

    Prediction = exp(tree output + trend * days since REFERENCE_DATE).
    """

    def __init__(
        self,
        daily_index: pd.Series,
        params: dict | None = None,
        features: list[str] = config.FEATURES,
        detrend: bool = True,
    ):
        # features and detrend exist for ablations; defaults are the final model.
        self.daily_index = daily_index
        self.params = {**config.LGBM_PARAMS, **(params or {})}
        self.features = features
        self.detrend = detrend
        self.trend_per_day = 0.0
        self.n_outliers_removed = 0
        self._booster: lgb.LGBMRegressor | None = None

    def fit(self, loads: pd.DataFrame) -> "FreightRateModel":
        loads = self._drop_outliers(loads)
        features = build_features(loads, self.daily_index, self.features)
        log_rate = np.log(loads[config.TARGET].to_numpy())
        days = days_since_reference(loads["date"])

        if self.detrend:
            self.trend_per_day = self._estimate_trend(features, log_rate, days)
        self._booster = self._regressor().fit(features, log_rate - self.trend_per_day * days)
        return self

    def predict(self, loads: pd.DataFrame) -> np.ndarray:
        if self._booster is None:
            raise RuntimeError("Call fit() before predict()")
        features = build_features(loads, self.daily_index, self.features)
        days = days_since_reference(loads["date"])
        return np.exp(self._booster.predict(features) + self.trend_per_day * days)

    def _regressor(self, n_estimators: int | None = None) -> lgb.LGBMRegressor:
        params = dict(self.params)
        if n_estimators is not None:
            params["n_estimators"] = n_estimators
        return lgb.LGBMRegressor(**params)

    def _drop_outliers(self, loads: pd.DataFrame) -> pd.DataFrame:
        """Remove rows whose rate is far from what similar loads paid.

        About 1% of rates are 2-7x too high or low for their lane, which
        looks like data-entry error. A first-pass fit flags them.
        """
        features = build_features(loads, self.daily_index, self.features)
        log_rate = np.log(loads[config.TARGET].to_numpy())
        screen = self._regressor(config.SCREEN_ESTIMATORS).fit(features, log_rate)
        keep = np.abs(log_rate - screen.predict(features)) < config.OUTLIER_LOG_THRESHOLD
        self.n_outliers_removed = int((~keep).sum())
        return loads[keep]

    def _estimate_trend(self, features: pd.DataFrame, log_rate: np.ndarray, days: np.ndarray) -> float:
        """Slope of log rate per day that the tree features do not explain.

        Uses out-of-fold residuals so the trees cannot soak up the trend by
        memorising dates. Refits a couple of times because the residuals
        depend on the slope that was removed.
        """
        slope = 0.0
        folds = KFold(config.TREND_FOLDS, shuffle=True, random_state=self.params["random_state"])
        for _ in range(config.TREND_ITERATIONS):
            detrended = log_rate - slope * days
            residual = np.empty_like(log_rate)
            for train_idx, test_idx in folds.split(features):
                fold_model = self._regressor(config.TREND_ESTIMATORS)
                fold_model.fit(features.iloc[train_idx], detrended[train_idx])
                residual[test_idx] = detrended[test_idx] - fold_model.predict(features.iloc[test_idx])
            # Add the removed slope back, then refit it on the full residual.
            slope = np.polyfit(days, residual + slope * days, deg=1)[0]
        return float(slope)
