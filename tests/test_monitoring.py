import numpy as np
import pandas as pd
import pytest

from adaptive_energy_forecasting.monitoring import (
    check_forecast_performance,
)
from adaptive_energy_forecasting.utils.exceptions import (
    DataValidationError,
)


@pytest.fixture
def sample_data():
    """Create sample actual and predicted electricity demand."""

    timestamps = pd.date_range(
        start="2025-01-15",
        periods=2,
        freq="30min",
        tz="UTC",
    )

    actual = pd.Series(
        [100.0, 200.0],
        index=timestamps,
    )

    predicted = pd.Series(
        [95.0, 190.0],
        index=timestamps,
    )

    return actual, predicted


def test_acceptable_performance(sample_data):
    """Forecast accuracy within the threshold should be acceptable."""

    actual, predicted = sample_data

    result = check_forecast_performance(
        actual=actual,
        predicted=predicted,
        reference_mape=5.0,
        threshold=0.30,
    )

    assert result["mape"] == pytest.approx(5.0)
    assert result["mape_limit"] == pytest.approx(6.5)
    assert result["is_degraded"] is False


def test_degraded_performance(sample_data):
    """High forecasting error should trigger degradation detection."""

    actual, _ = sample_data

    predicted = pd.Series(
        [90.0, 180.0],
        index=actual.index,
    )

    result = check_forecast_performance(
        actual=actual,
        predicted=predicted,
        reference_mape=5.0,
        threshold=0.30,
    )

    assert result["mape"] == pytest.approx(10.0)
    assert result["is_degraded"] is True


def test_performance_at_threshold():
    """MAPE equal to the limit should not trigger degradation."""

    timestamps = pd.date_range(
        "2025-01-15",
        periods=2,
        freq="30min",
        tz="UTC",
    )

    actual = pd.Series(
        [100.0, 100.0],
        index=timestamps,
    )

    predicted = pd.Series(
        [85.0, 85.0],
        index=timestamps,
    )

    result = check_forecast_performance(
        actual,
        predicted,
        reference_mape=10.0,
        threshold=0.50,
    )

    assert result["mape"] == pytest.approx(15.0)
    assert result["mape_limit"] == pytest.approx(15.0)
    assert result["is_degraded"] is False


def test_monitoring_metrics(sample_data):
    """Monitoring should return all required metrics."""

    actual, predicted = sample_data

    result = check_forecast_performance(
        actual,
        predicted,
        reference_mape=5.0,
    )

    expected_keys = {
        "mae",
        "rmse",
        "mape",
        "reference_mape",
        "mape_limit",
        "is_degraded",
    }

    assert set(result.keys()) == expected_keys

    assert result["mae"] == pytest.approx(7.5)
    assert result["rmse"] == pytest.approx(np.sqrt(62.5))


@pytest.mark.parametrize(
    "invalid_reference",
    [0, -5, np.nan, np.inf],
)
def test_invalid_reference_mape(
    sample_data,
    invalid_reference,
):
    """Reference MAPE must be positive and finite."""

    actual, predicted = sample_data

    with pytest.raises(
        DataValidationError,
        match="Reference MAPE",
    ):
        check_forecast_performance(
            actual,
            predicted,
            reference_mape=invalid_reference,
        )


@pytest.mark.parametrize(
    "invalid_threshold",
    [-0.1, np.nan, np.inf],
)
def test_invalid_threshold(
    sample_data,
    invalid_threshold,
):
    """Threshold must be non-negative and finite."""

    actual, predicted = sample_data

    with pytest.raises(
        DataValidationError,
        match="Threshold",
    ):
        check_forecast_performance(
            actual,
            predicted,
            reference_mape=5.0,
            threshold=invalid_threshold,
        )


def test_mismatched_timestamps(sample_data):
    """Monitoring must reject misaligned timestamps."""

    actual, predicted = sample_data

    predicted.index = (
        predicted.index + pd.Timedelta(days=1)
    )

    with pytest.raises(
        DataValidationError,
        match="timestamps must match",
    ):
        check_forecast_performance(
            actual,
            predicted,
            reference_mape=5.0,
        )