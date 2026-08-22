"""All framework-specific exceptions."""
from __future__ import annotations


class FLFrameworkError(Exception):
    """Base class for all FL framework errors."""


class ModelContractError(FLFrameworkError):
    """Raised when a model fails to implement the required contract."""


class WeightTransportError(FLFrameworkError):
    """Raised when sending/receiving weights to/from the backend fails."""


class SQSError(FLFrameworkError):
    """Raised for SQS connectivity or message parsing failures."""


class AggregationError(FLFrameworkError):
    """Raised when server-side aggregation cannot proceed."""


class RoundTimeoutError(FLFrameworkError):
    """Raised when a FL round exceeds its configured deadline."""


class ConfigurationError(FLFrameworkError):
    """Raised for invalid or missing configuration."""
