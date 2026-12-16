import logging

import pandas as pd

from adaptive_energy_forecasting.utils.exceptions import (
    DataValidationError,
)

logger = logging.getLogger(__name__)


def preprocess_demand(df: pd.DataFrame) -> pd.Series:
    """Convert raw NESO data into a UTC-indexed ND series."""

    logger.info("Starting demand preprocessing")

    data = df.copy()

    # 1. Parse settlement dates
    dates = pd.to_datetime(
        data["SETTLEMENT_DATE"],
        format="mixed",
        dayfirst=True,
        errors="coerce",
    ).dt.normalize()

    # 2. Convert required values to numeric
    periods = pd.to_numeric(
        data["SETTLEMENT_PERIOD"],
        errors="coerce",
    )

    demand = pd.to_numeric(
        data["ND"],
        errors="coerce",
    )

    # 3. Validate values
    if dates.isna().any():
        raise DataValidationError("Invalid settlement dates")

    if periods.isna().any():
        raise DataValidationError("Invalid settlement periods")

    if demand.isna().any():
        raise DataValidationError("Invalid or missing ND values")

    # 4. Convert UK settlement-day midnight to UTC
    day_start = dates.dt.tz_localize("Europe/London").dt.tz_convert("UTC")

    next_day_start = (
        (dates + pd.Timedelta(days=1))
        .dt.tz_localize("Europe/London")
        .dt.tz_convert("UTC")
    )

    # 5. Calculate valid periods for each day
    max_periods = ((next_day_start - day_start) / pd.Timedelta(minutes=30)).astype(int)

    invalid_periods = (periods < 1) | (periods > max_periods) | (periods % 1 != 0)

    if invalid_periods.any():
        raise DataValidationError("Invalid settlement period numbers")

    # 6. Construct UTC timestamps
    timestamps = day_start + pd.to_timedelta(
        (periods - 1) * 30,
        unit="min",
    )

    # 7. Create chronological demand series
    series = pd.Series(
        demand.to_numpy(),
        index=pd.DatetimeIndex(timestamps),
        name="ND",
    ).sort_index()

    if series.index.has_duplicates:
        raise DataValidationError("Duplicate UTC timestamps detected")

    logger.info(
        "Preprocessing completed: %d observations",
        len(series),
    )

    return series
