from __future__ import annotations


class ModelRegistryError(RuntimeError):
    """Base error for model registry operations."""


class ModelNotFoundError(ModelRegistryError):
    """Raised when a model ID is not present in the discovered registry."""

