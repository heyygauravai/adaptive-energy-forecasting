import logging
from datetime import date

import numpy as np
import pandas as pd

from adaptive_energy_forecasting.utils.exceptions import (
    DataValidationError,
)

logger = logging.getLogger(__name__)


class DemandFeatureBuilder:
    """Build availability-aware features for electricity forecasting."""

    # Exact feature order used by our trained XGBoost model
    FEATURE_COLUMNS = (
        "hour",
        "minute",
        "day_of_week",
        "month",
        "is_weekend",
        "lag_recent_same_time",
        "lag_periods",
        "lag_336",
    )

    def __init__(
        self,
        issue_hour: int = 18,
        publication_delay_minutes: int = 45,
    ):
        if not 0 <= issue_hour <= 23:
            raise ValueError(
                "issue_hour must be between 0 and 23"
            )

        if publication_delay_minutes < 0:
            raise ValueError(
                "Publication delay cannot be negative"
            )

        self.issue_hour = issue_hour

        self.publication_delay = pd.Timedelta(
            minutes=publication_delay_minutes
        )

    def get_issue_time(
        self,
        forecast_day: str | date,
    ) -> pd.Timestamp:
        """Return forecast issuance time in UK local time."""

        try:
            day = pd.Timestamp(forecast_day)

        except (TypeError, ValueError) as exc:
            raise DataValidationError(
                f"Invalid forecast day: {forecast_day}"
            ) from exc

        if (
            pd.isna(day)
            or day.tzinfo is not None
            or day != day.normalize()
        ):
            raise DataValidationError(
                "Forecast day must be a valid timezone-naive date"
            )

        previous_day = day - pd.DateOffset(days=1)

        issue_time = (
            previous_day + pd.Timedelta(
                hours=self.issue_hour
            )
        ).tz_localize("Europe/London")

        return issue_time

    def get_latest_available_time(
        self,
        forecast_day: str | date,
    ) -> pd.Timestamp:
        """Return latest eligible observation timestamp in UTC."""

        issue_time = self.get_issue_time(forecast_day)

        latest_time = (
            issue_time.tz_convert("UTC")
            - self.publication_delay
        ).floor("30min")

        logger.debug(
            "Forecast day: %s | Latest available: %s",
            forecast_day,
            latest_time,
        )

        return latest_time

    @staticmethod
    def build_calendar_features(
        timestamps: pd.DatetimeIndex,
    ) -> pd.DataFrame:
        """Generate UK-local calendar features."""

        if (
            not isinstance(timestamps, pd.DatetimeIndex)
            or timestamps.tz is None
        ):
            raise DataValidationError(
                "Expected a timezone-aware DatetimeIndex"
            )

        local_times = timestamps.tz_convert(
            "Europe/London"
        )

        features = pd.DataFrame(
            {
                "hour": local_times.hour,
                "minute": local_times.minute,
                "day_of_week": local_times.dayofweek,
                "month": local_times.month,
                "is_weekend": (
                    local_times.dayofweek >= 5
                ).astype(int),
            },
            index=timestamps,
        )

        return features

    def build_lag_features(
        self,
        demand: pd.Series,
        forecast_day: str | date,
    ) -> pd.DataFrame:
        """Build availability-safe historical demand features."""

        # Validate demand index
        if (
            not isinstance(demand, pd.Series)
            or not isinstance(demand.index, pd.DatetimeIndex)
            or demand.index.tz is None
            or demand.index.has_duplicates
        ):
            raise DataValidationError(
                "Demand must have a unique, "
                "timezone-aware DatetimeIndex"
            )

        # Validate demand values
        if not pd.api.types.is_numeric_dtype(demand):
            raise DataValidationError(
                "Demand values must be numeric"
            )

        if not np.isfinite(
            demand.to_numpy(dtype="float64")
        ).all():
            raise DataValidationError(
                "Demand contains missing or non-finite values"
            )

        # Validate forecast date
        self.get_issue_time(forecast_day)

        day = pd.Timestamp(forecast_day)

        # UK settlement-day boundaries
        start = day.tz_localize("Europe/London")

        end = (
            day + pd.DateOffset(days=1)
        ).tz_localize("Europe/London")

        # Complete target day in UTC
        target_times = pd.date_range(
            start=start.tz_convert("UTC"),
            end=end.tz_convert("UTC"),
            freq="30min",
            inclusive="left",
        )

        latest_available = self.get_latest_available_time(
            forecast_day
        )

        records = []

        for target_time in target_times:

            # First try the 48-period historical lag
            recent_source = (
                target_time - pd.Timedelta(hours=24)
            )

            if recent_source <= latest_available:
                lag_periods = 48
            else:
                lag_periods = 96

            # Determine actual selected source
            recent_source = (
                target_time
                - pd.Timedelta(minutes=lag_periods * 30)
            )

            # One-week historical lag
            weekly_source = (
                target_time
                - pd.Timedelta(minutes=336 * 30)
            )

            # Prevent future-data leakage
            if (
                recent_source > latest_available
                or weekly_source > latest_available
            ):
                raise DataValidationError(
                    "Historical feature exceeds data availability"
                )

            # Verify required historical values exist
            if (
                recent_source not in demand.index
                or weekly_source not in demand.index
            ):
                raise DataValidationError(
                    f"Missing historical demand for {target_time}"
                )

            records.append(
                {
                    "lag_recent_same_time": demand.loc[
                        recent_source
                    ],
                    "lag_periods": lag_periods,
                    "lag_336": demand.loc[weekly_source],
                }
            )

        lag_features = pd.DataFrame(
            records,
            index=target_times,
        )

        logger.debug(
            "Generated %d historical lag rows for %s",
            len(lag_features),
            forecast_day,
        )

        return lag_features

    def build_features(
        self,
        demand: pd.Series,
        forecast_day: str | date,
    ) -> pd.DataFrame:
        """Build the complete eight-feature XGBoost input."""

        # 1. Generate historical demand features
        lag_features = self.build_lag_features(
            demand=demand,
            forecast_day=forecast_day,
        )

        # 2. Generate calendar features
        calendar_features = self.build_calendar_features(
            lag_features.index
        )

        # 3. Combine using their UTC timestamp indices
        features = pd.concat(
            [calendar_features, lag_features],
            axis=1,
        )

        # 4. Preserve the model's expected feature order
        features = features.loc[
            :, list(self.FEATURE_COLUMNS)
        ]

        # 5. Final input validation
        if (
            features.isna().any().any()
            or not np.isfinite(
                features.to_numpy(dtype="float64")
            ).all()
        ):
            raise DataValidationError(
                "Generated features contain invalid values"
            )

        logger.info(
            "Generated %d rows and %d features for %s",
            len(features),
            len(features.columns),
            forecast_day,
        )

        return features