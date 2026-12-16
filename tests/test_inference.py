from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from adaptive_energy_forecasting.data.ingestion import DemandDataIngestion
from adaptive_energy_forecasting.data.preprocessing import preprocess_demand
from adaptive_energy_forecasting.inference import DayAheadForecaster
from adaptive_energy_forecasting.features import DemandFeatureBuilder


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
MODEL_PATH = ROOT / "artifacts" / "models" / "xgboost_baseline.json"


@pytest.fixture(scope="module")
def demand_history():
    """Load and preprocess real NESO historical demand."""

    ingestion = DemandDataIngestion(DATA_DIR)
    raw_data = ingestion.load()

    return preprocess_demand(raw_data)


@pytest.fixture(scope="module")
def forecaster():
    """Load the real trained XGBoost model."""

    return DayAheadForecaster(MODEL_PATH)


@pytest.mark.parametrize(
    "forecast_day, expected_periods",
    [
        ("2025-01-15", 48),
        ("2025-03-30", 46),
        ("2025-10-26", 50),
    ],
)
def test_real_xgboost_forecast(
    forecaster,
    demand_history,
    forecast_day,
    expected_periods,
):
    """Generate real XGBoost forecasts for different settlement days."""

    predictions = forecaster.forecast(
        demand=demand_history,
        forecast_day=forecast_day,
        model="xgboost",
    )

    assert len(predictions) == expected_periods
    assert predictions.index.tz is not None
    assert str(predictions.index.tz) == "UTC"
    assert predictions.index.is_unique

    assert predictions.name == "predicted_nd_mw"
    assert np.isfinite(predictions.to_numpy()).all()


def test_weekly_naive_forecast(forecaster, demand_history):
    """Weekly naive predictions must equal the weekly lag."""

    forecast_day = "2025-01-15"

    predictions = forecaster.forecast(
        demand=demand_history,
        forecast_day=forecast_day,
        model="weekly_naive",
    )

    features = DemandFeatureBuilder().build_features(
        demand_history,
        forecast_day,
    )

    expected = features["lag_336"].rename("predicted_nd_mw")

    pd.testing.assert_series_equal(predictions, expected)


def test_no_future_data_leakage(forecaster, demand_history):
    """Removing future observations must not change predictions."""

    forecast_day = "2025-01-15"

    complete_predictions = forecaster.forecast(
        demand_history,
        forecast_day,
    )

    cutoff = forecaster.feature_builder.get_latest_available_time(
        forecast_day
    )

    available_history = demand_history.loc[:cutoff]

    available_predictions = forecaster.forecast(
        available_history,
        forecast_day,
    )

    pd.testing.assert_series_equal(
        complete_predictions,
        available_predictions,
    )


def test_unsupported_model(forecaster, demand_history):
    """Unsupported model selections must be rejected."""

    with pytest.raises(ValueError, match="Unsupported forecasting model"):
        forecaster.forecast(
            demand_history,
            "2025-01-15",
            model="invalid_model",
        )

LSTM_MODEL_PATH = (
    ROOT / "artifacts" / "models" / "lstm_baseline.pt"
)

LSTM_SCALER_PATH = (
    ROOT / "artifacts" / "models" / "demand_scaler.joblib"
)


@pytest.fixture(scope="module")
def full_forecaster():
    """Load both trained XGBoost and LSTM models."""

    return DayAheadForecaster(
        model_path=MODEL_PATH,
        lstm_model_path=LSTM_MODEL_PATH,
        lstm_scaler_path=LSTM_SCALER_PATH,
    )


@pytest.mark.parametrize(
    "forecast_day, expected_periods",
    [
        ("2025-01-15", 48),
        ("2025-03-30", 46),
        ("2025-10-26", 50),
    ],
)
def test_real_lstm_forecast(
    full_forecaster,
    demand_history,
    forecast_day,
    expected_periods,
):
    """Generate LSTM forecasts using real historical data."""

    predictions = full_forecaster.forecast(
        demand=demand_history,
        forecast_day=forecast_day,
        model="lstm",
    )

    assert len(predictions) == expected_periods
    assert predictions.index.tz is not None
    assert str(predictions.index.tz) == "UTC"
    assert predictions.index.is_unique
    assert predictions.name == "predicted_nd_mw"

    assert np.isfinite(predictions.to_numpy()).all()


def test_lstm_no_future_leakage(
    full_forecaster,
    demand_history,
):
    """Future demand observations must not affect LSTM forecasts."""

    forecast_day = "2025-01-15"

    original_predictions = full_forecaster.forecast(
        demand_history,
        forecast_day,
        model="lstm",
    )

    cutoff = full_forecaster.feature_builder.get_latest_available_time(
        forecast_day
    )

    available_history = demand_history.loc[:cutoff]

    available_predictions = full_forecaster.forecast(
        available_history,
        forecast_day,
        model="lstm",
    )

    pd.testing.assert_series_equal(
        original_predictions,
        available_predictions,
    )


def test_lstm_not_configured(
    forecaster,
    demand_history,
):
    """Using LSTM without its artifacts must raise an error."""

    with pytest.raises(
        ValueError,
        match="LSTM model and scaler are not configured",
    ):
        forecaster.forecast(
            demand_history,
            "2025-01-15",
            model="lstm",
        )