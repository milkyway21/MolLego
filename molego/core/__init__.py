"""
MoLego 核心数据结构。

延迟导入 MolecularState / InteractionField：避免在仅使用 FragmentToken（如 Web 碎片库）时强制加载 torch。
"""

from .fragment_token import FragmentToken, ChemicalAction

__all__ = [
    "MolecularState",
    "FragmentToken",
    "ChemicalAction",
    "InteractionField",
    "Hotspot",
    "MolecularGraph",
    "RingFusionEngine",
]


def __getattr__(name: str):
    if name == "MolecularState":
        from .molecular_state import MolecularState
        return MolecularState
    if name == "InteractionField":
        from .interaction_field import InteractionField
        return InteractionField
    if name == "Hotspot":
        from .interaction_field import Hotspot
        return Hotspot
    if name == "MolecularGraph":
        from .molecular_graph import MolecularGraph
        return MolecularGraph
    if name == "RingFusionEngine":
        from .ring_fusion import RingFusionEngine
        return RingFusionEngine
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
