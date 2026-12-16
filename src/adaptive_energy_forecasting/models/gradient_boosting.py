import logging
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from adaptive_energy_forecasting.utils.exceptions import (
    DataValidationError,
)

logger = logging.getLogger(__name__)


class XGBoostForecaster:
    """Load a trained XGBoost model and generate demand forecasts."""

    def __init__(self, model_path: str | Path):
        self.model_path = Path(model_path)

        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Model not found: {self.model_path}"
            )

        self.model = XGBRegressor()
        self.model.load_model(str(self.model_path))

        self.feature_names = self.model.get_booster().feature_names

        if not self.feature_names:
            raise ValueError(
                "Saved model does not contain feature names"
            )

        logger.info(
            "XGBoost model loaded from %s",
            self.model_path,
        )

    def predict(self, features: pd.DataFrame) -> pd.Series:
        """Generate demand predictions in MW."""

        # Validate input type and shape
        if not isinstance(features, pd.DataFrame) or features.empty:
            raise DataValidationError(
                "Features must be a non-empty DataFrame"
            )

        # Verify the exact feature order expected by the model
        if features.columns.tolist() != self.feature_names:
            raise DataValidationError(
                "Feature columns do not match the trained model"
            )

        # Validate numeric values
        if not all(
            pd.api.types.is_numeric_dtype(dtype)
            for dtype in features.dtypes
        ):
            raise DataValidationError(
                "All features must be numeric"
            )

        if not np.isfinite(
            features.to_numpy(dtype=float)
        ).all():
            raise DataValidationError(
                "Features contain missing or infinite values"
            )

        # Generate predictions
        predictions = self.model.predict(features)

        logger.info(
            "Generated %d XGBoost predictions",
            len(predictions),
        )

        return pd.Series(
            predictions,
            index=features.index,
            name="predicted_nd_mw",
        )