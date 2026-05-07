"""Common exception hierarchy."""

from __future__ import annotations


class HazardPlatformError(Exception):
    """Base class for all platform-defined exceptions."""


class DomainError(HazardPlatformError):
    """Raised when a domain configuration or input is invalid."""


class UnitConversionError(HazardPlatformError):
    """Raised when a unit conversion is requested with an unsupported pair."""


class QAValidationError(HazardPlatformError):
    """Raised when one or more required QA checks fail."""

    def __init__(self, message: str, failed_checks: list[str] | None = None) -> None:
        super().__init__(message)
        self.failed_checks = failed_checks or []
