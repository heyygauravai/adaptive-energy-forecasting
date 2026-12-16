import numpy as np
import pandas as pd
import pytest

from adaptive_energy_forecasting.evaluation import evaluate_forecast
from adaptive_energy_forecasting.utils.exceptions import DataValidationError


@pytest.fixture
def sample_data():
    """Create sample actual and predicted demand values."""

    timestamps = pd.date_range(
        start="2025-01-15",
        periods=3,
        freq="30min",
        tz="UTC",
    )

    actual = pd.Series(
        [25000.0, 27000.0, 29000.0],
        index=timestamps,
    )

    predicted = pd.Series(
        [24500.0, 27500.0, 28000.0],
        index=timestamps,
    )

    return actual, predicted


def test_evaluation_metrics(sample_data):
    """Verify MAE, RMSE and MAPE calculations."""

    actual, predicted = sample_data

    metrics = evaluate_forecast(actual, predicted)

    assert metrics["mae"] == pytest.approx(666.666667)
    assert metrics["rmse"] == pytest.approx(707.106781)
    assert metrics["mape"] == pytest.approx(2.4333759046)

    assert set(metrics) == {"mae", "rmse", "mape"}


def test_perfect_predictions(sample_data):
    """Perfect predictions should produce zero error."""

    actual, _ = sample_data

    metrics = evaluate_forecast(actual, actual.copy())

    assert metrics["mae"] == 0.0
    assert metrics["rmse"] == 0.0
    assert metrics["mape"] == 0.0


def test_mismatched_timestamps(sample_data):
    """Actual and predicted timestamps must match."""

    actual, predicted = sample_data

    predicted.index = predicted.index + pd.Timedelta(days=1)

    with pytest.raises(
        DataValidationError,
        match="timestamps must match",
    ):
        evaluate_forecast(actual, predicted)


def test_empty_evaluation_data(sample_data):
    """Empty data must be rejected."""

    _, predicted = sample_data

    actual = pd.Series(dtype=float)

    with pytest.raises(
        DataValidationError,
        match="cannot be empty",
    ):
        evaluate_forecast(actual, predicted)


@pytest.mark.parametrize(
    "invalid_input",
    ["actual", "predicted"],
)
def test_non_series_inputs(sample_data, invalid_input):
    """Both inputs must be Pandas Series."""

    actual, predicted = sample_data

    if invalid_input == "actual":
        actual = actual.tolist()
    else:
        predicted = predicted.tolist()

    with pytest.raises(
        DataValidationError,
        match="must be Series",
    ):
        evaluate_forecast(actual, predicted)


@pytest.mark.parametrize(
    "invalid_input",
    ["actual", "predicted"],
)
def test_nonnumeric_values(sample_data, invalid_input):
    """Text values must be rejected."""

    actual, predicted = sample_data

    invalid_series = pd.Series(
        ["a", "b", "c"],
        index=actual.index,
    )

    if invalid_input == "actual":
        actual = invalid_series
    else:
        predicted = invalid_series

    with pytest.raises(
        DataValidationError,
        match="must be numeric",
    ):
        evaluate_forecast(actual, predicted)


@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf],
)
@pytest.mark.parametrize(
    "invalid_input",
    ["actual", "predicted"],
)
def test_invalid_evaluation_values(
    sample_data,
    invalid_value,
    invalid_input,
):
    """Reject NaN and infinite observations or predictions."""

    actual, predicted = sample_data

    if invalid_input == "actual":
        actual.iloc[0] = invalid_value
    else:
        predicted.iloc[0] = invalid_value

    with pytest.raises(
        DataValidationError,
        match="must be finite",
    ):
        evaluate_forecast(actual, predicted)


def test_zero_actual_demand(sample_data):
    """MAPE must reject zero actual demand."""

    actual, predicted = sample_data

    actual.iloc[0] = 0.0

    with pytest.raises(
        DataValidationError,
        match="actual demand is zero",
    ):
        evaluate_forecast(actual, predicted)