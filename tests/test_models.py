import numpy as np
import pandas as pd
import pytest
from xgboost import XGBRegressor
import torch
import joblib
from sklearn.preprocessing import StandardScaler

from adaptive_energy_forecasting.models.lstm import LSTMForecaster

from adaptive_energy_forecasting.models.lstm import EnergyLSTM
from adaptive_energy_forecasting.models.baseline import (
    weekly_naive_forecast,
)
from adaptive_energy_forecasting.models.gradient_boosting import (
    XGBoostForecaster,
)
from adaptive_energy_forecasting.utils.exceptions import (
    DataValidationError,
)


@pytest.fixture
def sample_model(tmp_path):
    """Create and save a small XGBoost model for testing."""

    timestamps = pd.date_range(
        start="2025-01-01",
        periods=24,
        freq="30min",
        tz="UTC",
    )

    X = pd.DataFrame(
        {
            "hour": timestamps.hour,
            "minute": timestamps.minute,
            "day_of_week": timestamps.dayofweek,
            "month": timestamps.month,
            "is_weekend": (timestamps.dayofweek >= 5).astype(int),
            "lag_recent_same_time": 25000 + np.arange(24) * 10,
            "lag_periods": [48] * 12 + [96] * 12,
            "lag_336": 24000 + np.arange(24) * 5,
        },
        index=timestamps,
    )

    y = X["lag_recent_same_time"] + 500

    model = XGBRegressor(
        n_estimators=5,
        max_depth=2,
        random_state=42,
        n_jobs=1,
    )

    model.fit(X, y)

    model_path = tmp_path / "test_xgboost.json"
    model.save_model(str(model_path))

    return model_path, X, model


def test_model_loading_and_prediction(sample_model):
    """Loaded model should reproduce original predictions."""

    model_path, X, original_model = sample_model

    forecaster = XGBoostForecaster(model_path)
    predictions = forecaster.predict(X)

    expected = original_model.predict(X)

    np.testing.assert_allclose(
        predictions.to_numpy(),
        expected,
    )

    assert len(predictions) == len(X)
    assert predictions.index.equals(X.index)
    assert predictions.name == "predicted_nd_mw"


def test_incorrect_feature_order(sample_model):
    """Incorrect feature ordering must be rejected."""

    model_path, X, _ = sample_model

    forecaster = XGBoostForecaster(model_path)

    incorrect_features = X[X.columns[::-1]]

    with pytest.raises(
        DataValidationError,
        match="Feature columns do not match",
    ):
        forecaster.predict(incorrect_features)


@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf],
)
def test_invalid_feature_values(sample_model, invalid_value):
    """Model must reject missing and infinite feature values."""

    model_path, X, _ = sample_model

    forecaster = XGBoostForecaster(model_path)

    # Convert columns to float so NaN and infinity are supported
    invalid_features = X.copy().astype(float)

    invalid_features.iloc[0, 0] = invalid_value

    with pytest.raises(
        DataValidationError,
        match="missing or infinite",
    ):
        forecaster.predict(invalid_features)


def test_missing_model_file(tmp_path):
    """Missing model artifacts must raise FileNotFoundError."""

    nonexistent_path = tmp_path / "nonexistent_model.json"

    with pytest.raises(
        FileNotFoundError,
        match="Model not found",
    ):
        XGBoostForecaster(nonexistent_path)

def test_lstm_output_shape():
    """LSTM should produce 50 outputs per input sequence."""

    model = EnergyLSTM()
    model.eval()

    X = torch.randn(2, 336, 1)

    with torch.no_grad():
        predictions = model(X)

    assert predictions.shape == (2, 50)
    assert torch.isfinite(predictions).all()


def test_lstm_checkpoint_reload(tmp_path):
    """Saved and reloaded LSTM should produce identical predictions."""

    model = EnergyLSTM()
    model.eval()

    X = torch.randn(2, 336, 1)

    checkpoint_path = tmp_path / "test_lstm.pt"

    # Save model parameters
    torch.save(
        model.state_dict(),
        checkpoint_path,
    )

    # Reconstruct model and restore parameters
    restored_model = EnergyLSTM()

    restored_model.load_state_dict(
        torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
    )

    restored_model.eval()

    # Compare predictions
    with torch.no_grad():
        original_predictions = model(X)
        restored_predictions = restored_model(X)

    torch.testing.assert_close(
        original_predictions,
        restored_predictions,
    )

def test_weekly_naive_predictions(sample_model):
    """Predictions must equal the historical weekly lag."""

    _, X, _ = sample_model

    original_features = X.copy()
    predictions = weekly_naive_forecast(X)

    expected = X["lag_336"].rename("predicted_nd_mw")

    pd.testing.assert_series_equal(predictions, expected)

    assert predictions.index.equals(X.index)
    assert len(predictions) == len(X)

    # Forecasting should not modify the input features
    pd.testing.assert_frame_equal(X, original_features)


def test_weekly_naive_missing_column(sample_model):
    """Missing weekly lag must raise an error."""

    _, X, _ = sample_model

    invalid_features = X.drop(columns=["lag_336"])

    with pytest.raises(
        DataValidationError,
        match="Required feature",
    ):
        weekly_naive_forecast(invalid_features)


def test_weekly_naive_nonnumeric_values(sample_model):
    """Weekly lag must contain numeric values."""

    _, X, _ = sample_model

    invalid_features = X.copy()
    invalid_features["lag_336"] = "invalid"

    with pytest.raises(
        DataValidationError,
        match="must be numeric",
    ):
        weekly_naive_forecast(invalid_features)


@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf],
)
def test_weekly_naive_invalid_values(sample_model, invalid_value):
    """Reject NaN and infinite historical demand."""

    _, X, _ = sample_model

    invalid_features = X.copy()

    # Float dtype supports NaN and infinity
    invalid_features["lag_336"] = (
        invalid_features["lag_336"].astype(float)
    )

    invalid_features.loc[
        invalid_features.index[0], "lag_336"
    ] = invalid_value

    with pytest.raises(
        DataValidationError,
        match="missing or infinite",
    ):
        weekly_naive_forecast(invalid_features)


def test_weekly_naive_empty_features():
    """Empty input must be rejected."""

    with pytest.raises(
        DataValidationError,
        match="non-empty DataFrame",
    ):
        weekly_naive_forecast(pd.DataFrame())

@pytest.fixture
def lstm_forecaster_setup(tmp_path):
    """Create temporary LSTM and scaler artifacts."""

    timestamps = pd.date_range(
        end="2025-01-14 17:00",
        periods=336,
        freq="30min",
        tz="UTC",
    )

    history = pd.Series(
        25000 + 1000 * np.sin(np.arange(336) / 12),
        index=timestamps,
        name="ND",
    )

    scaler = StandardScaler()
    scaler.fit(history.to_numpy().reshape(-1, 1))

    scaler_path = tmp_path / "test_scaler.joblib"
    joblib.dump(scaler, scaler_path)

    model_config = {
        "input_size": 1,
        "hidden_size": 64,
        "num_layers": 2,
        "dropout": 0.1,
        "output_size": 50,
    }

    model = EnergyLSTM(**model_config)
    model.eval()

    model_path = tmp_path / "test_lstm.pt"

    torch.save(
        {
            "model_config": model_config,
            "model_state_dict": model.state_dict(),
        },
        model_path,
    )

    return model_path, scaler_path, history, model, scaler


@pytest.mark.parametrize(
    "forecast_day, expected_periods",
    [
        ("2025-01-15", 48),
        ("2025-03-30", 46),
        ("2025-10-26", 50),
    ],
)
def test_lstm_forecast_output(
    lstm_forecaster_setup,
    forecast_day,
    expected_periods,
):
    """LSTM should generate the correct number of predictions."""

    model_path, scaler_path, history, _, _ = lstm_forecaster_setup

    forecaster = LSTMForecaster(model_path, scaler_path)

    day = pd.Timestamp(forecast_day)
    start = day.tz_localize("Europe/London")
    end = (day + pd.DateOffset(days=1)).tz_localize(
        "Europe/London"
    )

    target_times = pd.date_range(
        start=start.tz_convert("UTC"),
        end=end.tz_convert("UTC"),
        freq="30min",
        inclusive="left",
    )

    predictions = forecaster.predict(history, target_times)

    assert len(predictions) == expected_periods
    assert predictions.index.equals(target_times)
    assert predictions.name == "predicted_nd_mw"
    assert np.isfinite(predictions.to_numpy()).all()


def test_lstm_scaling_and_predictions(lstm_forecaster_setup):
    """Loaded forecaster must reproduce the original model output."""

    model_path, scaler_path, history, model, scaler = (
        lstm_forecaster_setup
    )

    forecaster = LSTMForecaster(model_path, scaler_path)

    target_times = pd.date_range(
        "2025-01-15",
        periods=48,
        freq="30min",
        tz="UTC",
    )

    predictions = forecaster.predict(history, target_times)

    # Independently calculate the expected output
    values = history.to_numpy().reshape(-1, 1)
    scaled_values = scaler.transform(values)

    X = torch.tensor(
        scaled_values,
        dtype=torch.float32,
    ).reshape(1, 336, 1)

    with torch.inference_mode():
        expected_scaled = model(X).numpy()

    expected = scaler.inverse_transform(
        expected_scaled.reshape(-1, 1)
    ).flatten()[:48]

    np.testing.assert_allclose(
        predictions.to_numpy(),
        expected,
        rtol=1e-6,
    )


def test_lstm_invalid_history(lstm_forecaster_setup):
    """LSTM must reject missing historical observations."""

    model_path, scaler_path, history, _, _ = lstm_forecaster_setup

    forecaster = LSTMForecaster(model_path, scaler_path)

    invalid_history = history.iloc[:-1]

    target_times = pd.date_range(
        "2025-01-15",
        periods=48,
        freq="30min",
        tz="UTC",
    )

    with pytest.raises(DataValidationError, match="336"):
        forecaster.predict(invalid_history, target_times)


def test_lstm_invalid_target_length(lstm_forecaster_setup):
    """LSTM must reject an unsupported forecast length."""

    model_path, scaler_path, history, _, _ = lstm_forecaster_setup

    forecaster = LSTMForecaster(model_path, scaler_path)

    target_times = pd.date_range(
        "2025-01-15",
        periods=47,
        freq="30min",
        tz="UTC",
    )

    with pytest.raises(DataValidationError, match="46, 48 or 50"):
        forecaster.predict(history, target_times)


@pytest.mark.parametrize("missing_artifact", ["model", "scaler"])
def test_lstm_missing_artifact(
    lstm_forecaster_setup,
    tmp_path,
    missing_artifact,
):
    """Missing model or scaler should raise FileNotFoundError."""

    model_path, scaler_path, _, _, _ = lstm_forecaster_setup

    if missing_artifact == "model":
        model_path = tmp_path / "missing_model.pt"
    else:
        scaler_path = tmp_path / "missing_scaler.joblib"

    with pytest.raises(FileNotFoundError):
        LSTMForecaster(model_path, scaler_path)