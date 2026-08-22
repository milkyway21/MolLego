"""Model-independent molecular design protocol and runtime."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from .protocol import (
    ActionObservation,
    BranchDecision,
    BranchDecisionType,
    BranchStatus,
    BuildStatus,
    DesignState,
    GraphOperation,
    HotspotSnapshot,
    InteractionFamily,
    InteractionOpportunitySnapshot,
    InteractionStateDelta,
    LigandRole,
    Measurement,
    MolecularAction,
    MoleculeSnapshot,
    PlacementHint,
    PlacementMode,
    PocketContext,
    OpportunityStatus,
    ProtocolValidationError,
    ToolResult,
    ToolStatus,
    Transition,
    operation_for_action,
)

__all__ = [
    "ActionObservation",
    "BranchDecision",
    "BranchDecisionType",
    "BranchStatus",
    "BuildStatus",
    "DesignState",
    "GraphOperation",
    "HotspotSnapshot",
    "InteractionFamily",
    "InteractionOpportunitySnapshot",
    "InteractionStateDelta",
    "LigandRole",
    "Measurement",
    "MolecularAction",
    "MoleculeSnapshot",
    "PlacementHint",
    "PlacementMode",
    "PocketContext",
    "OpportunityStatus",
    "ProtocolValidationError",
    "ToolResult",
    "ToolStatus",
    "ToolEvaluationOutcome",
    "Transition",
    "operation_for_action",
    "DesignEpisode",
    "EpisodeRunner",
]


def __getattr__(name: str) -> Any:
    if name in {"DesignEpisode", "EpisodeRunner"}:
        module = import_module(".episode", package=__name__)
        return getattr(module, name)
    if name == "ToolEvaluationOutcome":
        module = import_module(".evaluation", package=__name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
