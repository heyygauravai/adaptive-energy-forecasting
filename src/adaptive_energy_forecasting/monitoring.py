import logging

import numpy as np
import pandas as pd

from adaptive_energy_forecasting.evaluation import evaluate_forecast
from adaptive_energy_forecasting.utils.exceptions import DataValidationError

logger = logging.getLogger(__name__)


def check_forecast_performance(
    actual: pd.Series,
    predicted: pd.Series,
    reference_mape: float,
    threshold: float = 0.30,
) -> dict:
    """Detect significant deterioration in forecast accuracy."""

    # Validate monitoring configuration
    if not np.isfinite(reference_mape) or reference_mape <= 0:
        raise DataValidationError(
            "Reference MAPE must be a positive finite number"
        )

    if not np.isfinite(threshold) or threshold < 0:
        raise DataValidationError(
            "Threshold must be a non-negative finite number"
        )

    # Reuse our evaluation module
    metrics = evaluate_forecast(actual, predicted)

    current_mape = metrics["mape"]

    # Maximum acceptable MAPE
    mape_limit = reference_mape * (1 + threshold)

    # Check for performance deterioration
    is_degraded = current_mape > mape_limit

    result = {
        "mae": metrics["mae"],
        "rmse": metrics["rmse"],
        "mape": current_mape,
        "reference_mape": reference_mape,
        "mape_limit": mape_limit,
        "is_degraded": is_degraded,
    }

    if is_degraded:
        logger.warning(
            "Forecast performance degraded: "
            "MAPE %.2f%% exceeds limit %.2f%%",
            current_mape,
            mape_limit,
        )
    else:
        logger.info(
            "Forecast performance acceptable: MAPE %.2f%%",
            current_mape,
        )

    return result

def check_rolling_performance(
    daily_mape: pd.Series,
    reference_mape: float,
    window_days: int = 7,
    threshold: float = 0.30,
) -> pd.DataFrame:
    """Monitor average daily MAPE over consecutive days."""

    if not isinstance(daily_mape, pd.Series) or daily_mape.empty:
        raise DataValidationError(
            "Daily MAPE must be a non-empty Series"
        )

    if (
        not isinstance(daily_mape.index, pd.DatetimeIndex)
        or daily_mape.index.tz is not None
        or not daily_mape.index.is_normalized
    ):
        raise DataValidationError(
            "Daily MAPE index must contain timezone-naive dates"
        )

    expected_dates = pd.date_range(
        start=daily_mape.index[0],
        periods=len(daily_mape),
        freq="D",
    )

    if not daily_mape.index.equals(expected_dates):
        raise DataValidationError(
            "Daily MAPE dates must be continuous and ordered"
        )

    if (
        not pd.api.types.is_numeric_dtype(daily_mape)
        or not np.isfinite(daily_mape.to_numpy(dtype=float)).all()
        or (daily_mape < 0).any()
    ):
        raise DataValidationError(
            "Daily MAPE values must be finite and non-negative"
        )

    if not isinstance(window_days, int) or isinstance(window_days, bool) or window_days < 2:
        raise ValueError("Window must contain at least 2 days")

    if not np.isfinite(reference_mape) or reference_mape <= 0:
        raise DataValidationError("Reference MAPE must be positive")

    if not np.isfinite(threshold) or threshold < 0:
        raise DataValidationError("Threshold must be non-negative")

    rolling_mape = daily_mape.rolling(
        window=window_days,
        min_periods=window_days,
    ).mean()

    mape_limit = reference_mape * (1 + threshold)

    result = pd.DataFrame({
        "daily_mape": daily_mape,
        "rolling_mape": rolling_mape,
    })

    # Only evaluate complete rolling windows
    result = result.dropna(subset=["rolling_mape"])

    result["mape_limit"] = mape_limit
    result["is_degraded"] = result["rolling_mape"] > mape_limit

    logger.info(
        "Evaluated %d complete rolling windows",
        len(result),
    )

    return result