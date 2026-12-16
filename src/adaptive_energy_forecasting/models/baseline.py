import logging

import numpy as np
import pandas as pd

from adaptive_energy_forecasting.utils.exceptions import DataValidationError

logger = logging.getLogger(__name__)


def weekly_naive_forecast(features: pd.DataFrame) -> pd.Series:
    """Forecast demand using the value from 336 periods earlier."""

    if not isinstance(features, pd.DataFrame) or features.empty:
        raise DataValidationError(
            "Features must be a non-empty DataFrame"
        )

    if "lag_336" not in features.columns:
        raise DataValidationError(
            "Required feature 'lag_336' is missing"
        )

    weekly_lag = features["lag_336"]

    if not pd.api.types.is_numeric_dtype(weekly_lag):
        raise DataValidationError(
            "Weekly lag values must be numeric"
        )

    if not np.isfinite(weekly_lag.to_numpy(dtype=float)).all():
        raise DataValidationError(
            "Weekly lag contains missing or infinite values"
        )

    predictions = weekly_lag.copy()
    predictions.name = "predicted_nd_mw"

    logger.info(
        "Generated %d weekly naive predictions",
        len(predictions),
    )

    return predictions