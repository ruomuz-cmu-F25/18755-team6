"""TfL Tube adapter backed by the shared static flow domain."""
from __future__ import annotations

import pandas as pd

from .static_flow_domain import StaticFlowDomain


class TfLTubeDomain(StaticFlowDomain):
    """Executable Tube routing domain using the shared local-observation API."""

    @classmethod
    def from_csv(cls, path: str, origin: str, destination: str) -> "TfLTubeDomain":
        return cls(pd.read_csv(path), origin, destination)
