import logging

import numpy as np
import pandas as pd

from adaptive_energy_forecasting.utils.exceptions import DataValidationError

logger = logging.getLogger(__name__)


def evaluate_forecast(
    actual: pd.Series,
    predicted: pd.Series,
) -> dict[str, float]:
    """Evaluate electricity demand forecasts using MAE, RMSE and MAPE."""

    if not isinstance(actual, pd.Series) or not isinstance(predicted, pd.Series):
        raise DataValidationError("Actual and predicted values must be Series")

    if actual.empty or predicted.empty:
        raise DataValidationError("Evaluation data cannot be empty")

    if not actual.index.equals(predicted.index):
        raise DataValidationError(
            "Actual and predicted timestamps must match"
        )

    if not (
        pd.api.types.is_numeric_dtype(actual)
        and pd.api.types.is_numeric_dtype(predicted)
    ):
        raise DataValidationError("Evaluation values must be numeric")

    y_true = actual.to_numpy(dtype=float)
    y_pred = predicted.to_numpy(dtype=float)

    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise DataValidationError("Evaluation values must be finite")

    if np.any(y_true == 0):
        raise DataValidationError(
            "MAPE cannot be calculated when actual demand is zero"
        )

    errors = y_true - y_pred

    metrics = {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "mape": float(np.mean(np.abs(errors / y_true)) * 100),
    }

    logger.info("Forecast evaluation completed: %s", metrics)

    return metrics