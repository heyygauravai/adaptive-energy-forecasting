import logging
from pathlib import Path

import pandas as pd

from adaptive_energy_forecasting.utils.exceptions import (
    DataIngestionError,
    DataValidationError,
)

logger = logging.getLogger(__name__)


class DemandDataIngestion:
    """Load historical NESO electricity demand data."""

    REQUIRED_COLUMNS = {
        "SETTLEMENT_DATE",
        "SETTLEMENT_PERIOD",
        "ND",
    }

    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir)

    def load(self) -> pd.DataFrame:
        files = sorted(self.data_dir.glob("demanddata_20[0-9][0-9].csv"))

        if not files:
            raise DataIngestionError(f"No demand CSV files found in {self.data_dir}")

        logger.info("Found %d demand files", len(files))

        frames = []

        for file in files:
            logger.info("Loading %s", file.name)

            try:
                df = pd.read_csv(file)

            except (
                OSError,
                pd.errors.ParserError,
                pd.errors.EmptyDataError,
            ) as exc:
                raise DataIngestionError(f"Failed to read {file.name}") from exc

            missing = self.REQUIRED_COLUMNS - set(df.columns)

            if missing:
                raise DataValidationError(
                    f"{file.name} missing columns: {sorted(missing)}"
                )

            frames.append(df)

            logger.info(
                "Loaded %s: %d rows",
                file.name,
                len(df),
            )

        combined = pd.concat(frames, ignore_index=True)

        logger.info(
            "Data ingestion completed: %d rows",
            len(combined),
        )

        return combined
