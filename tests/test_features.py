import numpy as np
import pandas as pd
import pytest

from pandas.testing import assert_frame_equal

from adaptive_energy_forecasting.features import DemandFeatureBuilder
from adaptive_energy_forecasting.utils.exceptions import DataValidationError


@pytest.fixture(scope="module")
def demand_history():
    """Create continuous synthetic half-hourly demand data."""

    timestamps = pd.date_range(
        start="2025-01-01",
        end="2025-11-05 23:30",
        freq="30min",
        tz="UTC",
    )

    values = 20000 + np.arange(len(timestamps), dtype=float)

    return pd.Series(
        values,
        index=timestamps,
        name="ND",
    )


@pytest.fixture
def builder():
    return DemandFeatureBuilder()


def test_forecast_issue_time(builder):
    """Forecast issuance must follow UK local time."""

    winter = builder.get_issue_time("2025-01-15")
    summer = builder.get_issue_time("2025-07-15")

    assert winter == pd.Timestamp(
        "2025-01-14 18:00:00",
        tz="Europe/London",
    )

    assert summer == pd.Timestamp(
        "2025-07-14 18:00:00",
        tz="Europe/London",
    )

    assert winter.utcoffset() == pd.Timedelta(hours=0)
    assert summer.utcoffset() == pd.Timedelta(hours=1)


def test_feature_contract(builder, demand_history):
    """Output must match the trained XGBoost feature contract."""

    features = builder.build_features(
        demand_history,
        "2025-01-15",
    )

    assert features.shape == (48, 8)

    assert features.columns.tolist() == [
        "hour",
        "minute",
        "day_of_week",
        "month",
        "is_weekend",
        "lag_recent_same_time",
        "lag_periods",
        "lag_336",
    ]

    assert str(features.index.tz) == "UTC"
    assert features.index.is_unique
    assert features.notna().all().all()


def test_adaptive_lag_selection(builder, demand_history):
    """Select the correct historical lag at forecast issuance."""

    features = builder.build_features(
        demand_history,
        "2025-01-15",
    )

    counts = features["lag_periods"].value_counts()

    assert counts[48] == 35
    assert counts[96] == 13

    # Previous-day demand is available at 17:00.
    assert features.loc[
        "2025-01-15 17:00:00+00:00",
        "lag_periods",
    ] == 48

    # Previous-day demand at 17:30 is not yet available.
    assert features.loc[
        "2025-01-15 17:30:00+00:00",
        "lag_periods",
    ] == 96

    # Verify every lag value against its actual source.
    for target_time, row in features.iterrows():
        lag_periods = int(row["lag_periods"])

        recent_source = target_time - pd.Timedelta(
            minutes=lag_periods * 30
        )

        weekly_source = target_time - pd.Timedelta(
            minutes=336 * 30
        )

        assert row["lag_recent_same_time"] == demand_history.loc[
            recent_source
        ]

        assert row["lag_336"] == demand_history.loc[
            weekly_source
        ]


@pytest.mark.parametrize(
    "forecast_day, expected_periods, expected_start, expected_end",
    [
        (
            "2025-03-30",
            46,
            "2025-03-30 00:00:00+00:00",
            "2025-03-30 22:30:00+00:00",
        ),
        (
            "2025-10-26",
            50,
            "2025-10-25 23:00:00+00:00",
            "2025-10-26 23:30:00+00:00",
        ),
    ],
)
def test_dst_forecast_periods(
    builder,
    demand_history,
    forecast_day,
    expected_periods,
    expected_start,
    expected_end,
):
    """UK settlement days must handle daylight saving changes."""

    features = builder.build_features(
        demand_history,
        forecast_day,
    )

    assert features.shape == (expected_periods, 8)

    assert features.index[0] == pd.Timestamp(expected_start)
    assert features.index[-1] == pd.Timestamp(expected_end)

    assert features.index.is_unique
    assert features.index.is_monotonic_increasing
    assert features["is_weekend"].eq(1).all()

    # The spring transition skips 01:00 UK local time.
    if expected_periods == 46:
        assert not features["hour"].eq(1).any()

    # The autumn transition repeats 01:00 and 01:30.
    if expected_periods == 50:
        assert features["hour"].eq(1).sum() == 4


def test_no_future_data_leakage(builder, demand_history):
    """Changing unavailable future demand must not change features."""

    forecast_day = "2025-01-15"

    original_features = builder.build_features(
        demand_history,
        forecast_day,
    )

    latest_available = builder.get_latest_available_time(
        forecast_day
    )

    modified_demand = demand_history.copy()

    # Deliberately corrupt every observation after the cutoff.
    modified_demand.loc[
        modified_demand.index > latest_available
    ] = 999999999.0

    modified_features = builder.build_features(
        modified_demand,
        forecast_day,
    )

    assert_frame_equal(
        original_features,
        modified_features,
    )


def test_missing_historical_observation(builder, demand_history):
    """Missing source observations must be rejected."""

    modified_demand = demand_history.drop(
        pd.Timestamp("2025-01-14 00:00:00", tz="UTC")
    )

    with pytest.raises(
        DataValidationError,
        match="Missing historical demand",
    ):
        builder.build_features(
            modified_demand,
            "2025-01-15",
        )


@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf],
)
def test_invalid_demand_values(
    builder,
    demand_history,
    invalid_value,
):
    """Missing and non-finite demand values must be rejected."""

    modified_demand = demand_history.copy()

    modified_demand.loc[
        pd.Timestamp("2025-01-14 00:00:00", tz="UTC")
    ] = invalid_value

    with pytest.raises(
        DataValidationError,
        match="missing or non-finite",
    ):
        builder.build_features(
            modified_demand,
            "2025-01-15",
        )


def test_duplicate_timestamps(builder, demand_history):
    """Duplicate historical timestamps must be rejected."""

    duplicate_demand = pd.concat(
        [demand_history, demand_history.iloc[:1]]
    )

    with pytest.raises(
        DataValidationError,
        match="unique",
    ):
        builder.build_features(
            duplicate_demand,
            "2025-01-15",
        )