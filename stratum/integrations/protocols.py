from __future__ import annotations

from typing import Protocol

import pandas as pd


class DataContractProvider(Protocol):
    """Structural data validation against a persisted Stratum contract."""

    name: str
    capability: str

    def validate(self, contract: dict, frame: pd.DataFrame) -> dict:
        """Return provider execution state and value-free normalized issues."""


class TrackingProvider(Protocol):
    """External lifecycle tracking for Stratum-managed fitted runs."""

    name: str
    capability: str

    def log_run(
        self, *, model_id: str, model_path: str, metrics: dict,
        parameters: dict, tags: dict, manifest: dict,
    ) -> dict:
        """Log a run idempotently and return stable external references."""


class DatasetLineageProvider(Protocol):
    """Read repository and data-version state without changing it."""

    name: str
    capability: str

    def inspect(self, file: str) -> dict:
        """Return local repository references and explicit provider status."""

