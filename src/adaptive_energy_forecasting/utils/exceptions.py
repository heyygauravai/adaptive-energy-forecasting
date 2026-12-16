class ForecastingError(Exception):
    """Base exception for the forecasting application."""


class DataIngestionError(ForecastingError):
    """Raised when historical data ingestion fails."""


class DataValidationError(ForecastingError):
    """Raised when demand data fails validation."""
