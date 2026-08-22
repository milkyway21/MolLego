"""
MoLego 规划器子包 — 延迟导出，避免仅加载 fragment_database 时引入完整 Planner / torch 链。
"""

from __future__ import annotations
from importlib import import_module
from typing import Any

__all__ = [
    "LanguageGuidedFragmentGenerator",
    "ChemicalActionSystem",
    "FragmentVocabulary",
    "InteractionPlanningController",
    "MolecularPlanner",
    "MolecularGraphEncoder",
    "APIPlannerBackend",
    "LocalARPlannerBackend",
    "MolecularPlannerBackend",
    "ScriptedPlannerBackend",
    "OpenAICompatibleTransport",
    "PocketPromptV1",
    "StructuredProviderResponse",
    "ProviderTransportError",
    "ProviderWireBudgetExceeded",
    "ResponsesWebSocketTransport",
    "ResponsesWebSocketError",
    "ConversationProbeTokens",
    "run_provider_conversation_conformance",
    "TamGenActionGenerator",
    "load_tamgen_checkpoint",
    "ArchitectPlanner",
    "ArchitectPlannerBackend",
    "ArchitectVocabulary",
    "Stage2ModelBundle",
    "build_stage2_model",
]

_LAZY_IMPORTS: dict[str, tuple[str, str]] = {
    "LanguageGuidedFragmentGenerator": (".fragment_generator", "LanguageGuidedFragmentGenerator"),
    "ChemicalActionSystem": (".chemical_action", "ChemicalActionSystem"),
    "FragmentVocabulary": (".fragment_vocab", "FragmentVocabulary"),
    "InteractionPlanningController": (".planner_controller", "InteractionPlanningController"),
    "MolecularPlanner": (".molecular_planner", "MolecularPlanner"),
    "MolecularGraphEncoder": (".graph_encoder", "MolecularGraphEncoder"),
    "APIPlannerBackend": (".backends", "APIPlannerBackend"),
    "LocalARPlannerBackend": (".backends", "LocalARPlannerBackend"),
    "MolecularPlannerBackend": (".backends", "MolecularPlannerBackend"),
    "ScriptedPlannerBackend": (".backends", "ScriptedPlannerBackend"),
    "OpenAICompatibleTransport": (".openai_transport", "OpenAICompatibleTransport"),
    "PocketPromptV1": (".openai_transport", "PocketPromptV1"),
    "StructuredProviderResponse": (".openai_transport", "StructuredProviderResponse"),
    "ProviderTransportError": (".openai_transport", "ProviderTransportError"),
    "ProviderWireBudgetExceeded": (
        ".openai_transport", "ProviderWireBudgetExceeded"
    ),
    "ResponsesWebSocketTransport": (
        ".responses_websocket", "ResponsesWebSocketTransport"
    ),
    "ResponsesWebSocketError": (
        ".responses_websocket", "ResponsesWebSocketError"
    ),
    "ConversationProbeTokens": (
        ".provider_conformance", "ConversationProbeTokens"
    ),
    "run_provider_conversation_conformance": (
        ".provider_conformance", "run_provider_conversation_conformance"
    ),
    "TamGenActionGenerator": (".tamgen_ar", "TamGenActionGenerator"),
    "load_tamgen_checkpoint": (".tamgen_ar", "load_tamgen_checkpoint"),
    "ArchitectPlanner": (".architect", "ArchitectPlanner"),
    "ArchitectPlannerBackend": (".architect_backend", "ArchitectPlannerBackend"),
    "ArchitectVocabulary": (".architect_vocab", "ArchitectVocabulary"),
    "Stage2ModelBundle": (".factory", "Stage2ModelBundle"),
    "build_stage2_model": (".factory", "build_stage2_model"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_IMPORTS:
        submod, attr = _LAZY_IMPORTS[name]
        module = import_module(submod, package="molego.planner")
        return getattr(module, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
