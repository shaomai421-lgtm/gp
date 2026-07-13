"""Project-specific exceptions."""

from __future__ import annotations


class AShareQuantError(Exception):
    """Base exception for expected project failures."""


class ProviderDataError(AShareQuantError):
    """Raised when an upstream data provider returns an invalid response."""


class StorageError(AShareQuantError):
    """Raised when local data cannot be persisted safely."""
