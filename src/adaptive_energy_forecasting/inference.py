import logging
from datetime import date
from pathlib import Path

import pandas as pd

from adaptive_energy_forecasting.features import DemandFeatureBuilder
from adaptive_energy_forecasting.models.baseline import weekly_naive_forecast
from adaptive_energy_forecasting.models.gradient_boosting import XGBoostForecaster
from adaptive_energy_forecasting.models.lstm import LSTMForecaster

logger = logging.getLogger(__name__)


class DayAheadForecaster:
    """Generate day-ahead electricity demand forecasts."""

    def __init__(
        self,
        model_path: str | Path,
        issue_hour: int = 18,
        publication_delay_minutes: int = 45,
        lstm_model_path: str | Path | None = None,
        lstm_scaler_path: str | Path | None = None,
    ):
        self.feature_builder = DemandFeatureBuilder(
            issue_hour=issue_hour,
            publication_delay_minutes=publication_delay_minutes,
        )

        self.xgboost = XGBoostForecaster(model_path)

        self.lstm = None

        # LSTM requires both the checkpoint and scaler
        if (lstm_model_path is None) != (lstm_scaler_path is None):
            raise ValueError(
                "Both LSTM model and scaler paths are required"
            )

        if lstm_model_path is not None:
            self.lstm = LSTMForecaster(
                model_path=lstm_model_path,
                scaler_path=lstm_scaler_path,
            )

    def forecast(
        self,
        demand: pd.Series,
        forecast_day: str | date,
        model: str = "xgboost",
    ) -> pd.Series:
        """Forecast demand for one UK settlement day."""

        if model not in ("xgboost", "weekly_naive", "lstm"):
            raise ValueError(
                f"Unsupported forecasting model: {model}"
            )

        # Generate calendar and lag features
        features = self.feature_builder.build_features(
            demand=demand,
            forecast_day=forecast_day,
        )

        if model == "xgboost":
            predictions = self.xgboost.predict(features)

        elif model == "weekly_naive":
            predictions = weekly_naive_forecast(features)

        else:
            if self.lstm is None:
                raise ValueError(
                    "LSTM model and scaler are not configured"
                )

            # Determine the latest observable demand timestamp
            cutoff = self.feature_builder.get_latest_available_time(
                forecast_day
            )

            # Select the latest 336 available half-hourly observations
            history = (
                demand.loc[demand.index <= cutoff]
                .sort_index()
                .tail(336)
            )

            predictions = self.lstm.predict(
                history=history,
                target_times=features.index,
            )

        logger.info(
            "Forecast completed | Model: %s | Day: %s | Periods: %d",
            model,
            forecast_day,
            len(predictions),
        )

        return predictions