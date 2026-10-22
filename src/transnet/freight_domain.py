"""Freight-network adapter for normalized lane tables.

UNCTAD or carrier data can be supplied once licensed/downloaded; no synthetic
freight observations are presented as empirical data.
"""
from __future__ import annotations

import pandas as pd

from .static_flow_domain import StaticFlowDomain


class FreightDomain(StaticFlowDomain):
    """Route a shipment over port, rail, road, or intermodal lane tables."""

    @classmethod
    def from_csv(cls, path: str, origin: str, destination: str) -> "FreightDomain":
        return cls(pd.read_csv(path), origin, destination)
