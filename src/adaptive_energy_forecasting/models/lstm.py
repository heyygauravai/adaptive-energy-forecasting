import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn

from adaptive_energy_forecasting.utils.exceptions import (
    DataValidationError,
)

logger = logging.getLogger(__name__)


class EnergyLSTM(nn.Module):
    """LSTM model for day-ahead electricity demand forecasting."""

    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
        output_size: int = 50,
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            batch_first=True,
        )

        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (hidden, _) = self.lstm(x)

        return self.fc(hidden[-1])


class LSTMForecaster:
    """Load the trained LSTM and generate demand predictions."""

    def __init__(
        self,
        model_path: str | Path,
        scaler_path: str | Path,
    ):
        model_path = Path(model_path)
        scaler_path = Path(scaler_path)

        if not model_path.is_file():
            raise FileNotFoundError(f"LSTM model not found: {model_path}")

        if not scaler_path.is_file():
            raise FileNotFoundError(f"Scaler not found: {scaler_path}")

        # Load the original training scaler
        self.scaler = joblib.load(scaler_path)

        # Restore the trained model
        checkpoint = torch.load(
            model_path,
            map_location="cpu",
            weights_only=True,
        )

        self.model = EnergyLSTM(**checkpoint["model_config"])
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        logger.info("Loaded trained LSTM model from %s", model_path)

    def predict(
        self,
        history: pd.Series,
        target_times: pd.DatetimeIndex,
    ) -> pd.Series:
        """Predict demand using 336 historical observations."""

        # Validate the historical sequence
        if (
            not isinstance(history, pd.Series)
            or len(history) != 336
            or not isinstance(history.index, pd.DatetimeIndex)
            or history.index.tz is None
        ):
            raise DataValidationError(
                "LSTM requires 336 timestamped historical observations"
            )

        expected_times = pd.date_range(
            start=history.index[0],
            periods=336,
            freq="30min",
        )

        if not history.index.equals(expected_times):
            raise DataValidationError(
                "LSTM history must be continuous and chronological"
            )

        if not pd.api.types.is_numeric_dtype(history):
            raise DataValidationError("Historical demand must be numeric")

        values = history.to_numpy(dtype=np.float32).reshape(-1, 1)

        if not np.isfinite(values).all():
            raise DataValidationError(
                "Historical demand contains invalid values"
            )

        # Validate target timestamps
        if (
            not isinstance(target_times, pd.DatetimeIndex)
            or target_times.tz is None
            or len(target_times) not in (46, 48, 50)
            or not target_times.is_monotonic_increasing
            or target_times.has_duplicates
        ):
            raise DataValidationError(
                "Expected 46, 48 or 50 ordered forecast timestamps"
            )

        # Apply the original training scaler
        scaled_history = self.scaler.transform(values).astype(np.float32)

        # Prepare input: (batch=1, sequence=336, features=1)
        X = torch.tensor(
            scaled_history,
            dtype=torch.float32,
        ).reshape(1, 336, 1)

        # Generate predictions
        with torch.inference_mode():
            scaled_predictions = self.model(X)

        # Convert predictions back to MW
        predictions_mw = self.scaler.inverse_transform(
            scaled_predictions.numpy().reshape(-1, 1)
        ).flatten()

        # Keep only the valid settlement periods
        predictions_mw = predictions_mw[:len(target_times)]

        logger.info(
            "Generated %d LSTM predictions",
            len(predictions_mw),
        )

        return pd.Series(
            predictions_mw,
            index=target_times,
            name="predicted_nd_mw",
        )