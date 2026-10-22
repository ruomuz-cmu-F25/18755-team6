"""Shared decision and feature contract across transportation domains."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ActionKind(str, Enum):
    """All domains select a feasible local movement or explicitly reject it."""

    NEXT_HOP = "next_hop"
    REJECT = "reject"


CORE_FEATURES = (
    "remaining_capacity_ratio",
    "load_ratio",
    "normalized_delay",
    "normalized_cost",
    "availability",
    "destination_progress",
)


@dataclass(frozen=True)
class FeatureSemantics:
    """Document how each source maps data into the invariant feature schema."""

    domain: str
    capacity: str
    load: str
    cost: str
    delay: str
    availability: str


FEATURE_MAPPINGS = {
    "airline": FeatureSemantics("airline", "remaining T100 seat proxy / route capacity", "allocated seats / capacity", "time-to-arrival", "tail-propagated schedule delay", "flight cancellation or airport failure"),
    "rail": FeatureSemantics("rail", "line or segment capacity proxy", "observed or proxy segment load", "segment travel time or distance", "service delay", "closure or failed segment"),
    "freight": FeatureSemantics("freight", "lane tonnage/TEU capacity", "allocated shipment flow / capacity", "lane time, distance, or price", "congestion/transit delay", "lane, port, or terminal availability"),
}
