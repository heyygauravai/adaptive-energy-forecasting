import pandas as pd

from adaptive_energy_forecasting.data.ingestion import DemandDataIngestion


def test_ingestion_combines_yearly_files(tmp_path):
    # Create two small mock datasets
    data_2022 = pd.DataFrame(
        {
            "SETTLEMENT_DATE": ["01/01/2022"],
            "SETTLEMENT_PERIOD": [1],
            "ND": [27000],
        }
    )

    data_2023 = pd.DataFrame(
        {
            "SETTLEMENT_DATE": ["01-Jan-23"],
            "SETTLEMENT_PERIOD": [1],
            "ND": [28000],
        }
    )

    # Save temporary CSV files
    data_2022.to_csv(
        tmp_path / "demanddata_2022.csv",
        index=False,
    )

    data_2023.to_csv(
        tmp_path / "demanddata_2023.csv",
        index=False,
    )

    # Execute ingestion
    ingestion = DemandDataIngestion(tmp_path)
    result = ingestion.load()

    # Verify combined output
    assert len(result) == 2
    assert result["ND"].tolist() == [27000, 28000]

    # Ingestion should preserve raw date strings
    assert result["SETTLEMENT_DATE"].tolist() == [
        "01/01/2022",
        "01-Jan-23",
    ]


import pytest

from adaptive_energy_forecasting.utils.exceptions import (
    DataIngestionError,
    DataValidationError,
)


def test_ingestion_no_files(tmp_path):
    """Ingestion should fail when no demand files exist."""

    ingestion = DemandDataIngestion(tmp_path)

    with pytest.raises(
        DataIngestionError,
        match="No demand CSV files",
    ):
        ingestion.load()


def test_ingestion_missing_columns(tmp_path):
    """Ingestion should reject an invalid CSV schema."""

    df = pd.DataFrame(
        {
            "SETTLEMENT_DATE": ["01-Jan-23"],
            "SETTLEMENT_PERIOD": [1],
            # ND column intentionally missing
        }
    )

    df.to_csv(
        tmp_path / "demanddata_2023.csv",
        index=False,
    )

    ingestion = DemandDataIngestion(tmp_path)

    with pytest.raises(
        DataValidationError,
        match="ND",
    ):
        ingestion.load()


import pytest
import pandas as pd

from adaptive_energy_forecasting.data.preprocessing import (
    preprocess_demand,
)


@pytest.mark.parametrize(
    "date, periods, expected_start",
    [
        (
            "30-Mar-25",
            46,
            "2025-03-30 00:00:00+00:00",
        ),
        (
            "26-Oct-25",
            50,
            "2025-10-25 23:00:00+00:00",
        ),
    ],
)
def test_preprocessing_dst(date, periods, expected_start):

    raw = pd.DataFrame(
        {
            "SETTLEMENT_DATE": [date] * periods,
            "SETTLEMENT_PERIOD": range(1, periods + 1),
            "ND": [25000.0] * periods,
        }
    )

    result = preprocess_demand(raw)

    expected_index = pd.date_range(
        start=expected_start,
        periods=periods,
        freq="30min",
    )

    assert len(result) == periods
    assert result.index.equals(expected_index)
    assert result.index.is_monotonic_increasing


from adaptive_energy_forecasting.utils.exceptions import (
    DataValidationError,
)


@pytest.mark.parametrize(
    "date, invalid_period",
    [
        ("01-Jan-25", 0),  # Periods start at 1
        ("01-Jan-25", 49),  # Normal day has 48 periods
        ("30-Mar-25", 47),  # Spring DST has 46 periods
        ("26-Oct-25", 51),  # Autumn DST has 50 periods
        ("01-Jan-25", 1.5),  # Fractional periods are invalid
    ],
)
def test_preprocessing_invalid_periods(date, invalid_period):
    raw = pd.DataFrame(
        {
            "SETTLEMENT_DATE": [date],
            "SETTLEMENT_PERIOD": [invalid_period],
            "ND": [25000.0],
        }
    )

    with pytest.raises(
        DataValidationError,
        match="Invalid settlement period numbers",
    ):
        preprocess_demand(raw)


@pytest.mark.parametrize(
    "raw_data, expected_error",
    [
        # Invalid settlement date
        (
            {
                "SETTLEMENT_DATE": ["invalid-date"],
                "SETTLEMENT_PERIOD": [1],
                "ND": [25000],
            },
            "Invalid settlement dates",
        ),
        # Invalid demand value
        (
            {
                "SETTLEMENT_DATE": ["01-Jan-25"],
                "SETTLEMENT_PERIOD": [1],
                "ND": ["invalid-demand"],
            },
            "Invalid or missing ND values",
        ),
        # Duplicate settlement timestamp
        (
            {
                "SETTLEMENT_DATE": ["01-Jan-25", "01-Jan-25"],
                "SETTLEMENT_PERIOD": [1, 1],
                "ND": [25000, 26000],
            },
            "Duplicate UTC timestamps",
        ),
    ],
)
def test_preprocessing_invalid_data(raw_data, expected_error):
    raw = pd.DataFrame(raw_data)

    with pytest.raises(DataValidationError, match=expected_error):
        preprocess_demand(raw)
