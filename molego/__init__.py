"""
MoLego 主入口。

采用 PEP 562 延迟导入，避免 `import molego` 或加载碎片等轻量子模块时强制依赖 torch。
完整训练 / 推理仍需安装 `torch` 及项目依赖。
"""

from __future__ import annotations
from importlib import import_module
from typing import Any

__all__ = [
    "MolecularState",
    "FragmentToken",
    "ChemicalAction",
    "InteractionField",
    "Hotspot",
    "MolecularGraph",
    "RingFusionEngine",
    "InteractionWorldModel",
    "MolecularPlanner",
    "MolecularGraphEncoder",
    "GeometryEnergyConstraintEngine",
    "DiffusionGeometricRefiner",
    "MolecularValidationSystem",
    "MolecularScoringSystem",
    "SurrogateAffinityPredictor",
    "VinaDockEngine",
    "TreeSearchEngine",
    "MoLegoTrainer",
    "InferencePipeline",
    "AutoregressiveDesignPipeline",
]

# (子模块相对路径, 属性名)
_LAZY_IMPORTS: dict[str, tuple[str, str]] = {
    "MolecularState": (".core", "MolecularState"),
    "FragmentToken": (".core", "FragmentToken"),
    "ChemicalAction": (".core", "ChemicalAction"),
    "InteractionField": (".core", "InteractionField"),
    "Hotspot": (".core", "Hotspot"),
    "MolecularGraph": (".core", "MolecularGraph"),
    "RingFusionEngine": (".core", "RingFusionEngine"),
    "InteractionWorldModel": (".world_model", "InteractionWorldModel"),
    "MolecularPlanner": (".planner", "MolecularPlanner"),
    "MolecularGraphEncoder": (".planner", "MolecularGraphEncoder"),
    "GeometryEnergyConstraintEngine": (".constructor", "GeometryEnergyConstraintEngine"),
    "DiffusionGeometricRefiner": (".constructor", "DiffusionGeometricRefiner"),
    "MolecularValidationSystem": (".constructor", "MolecularValidationSystem"),
    "MolecularScoringSystem": (".scoring", "MolecularScoringSystem"),
    "SurrogateAffinityPredictor": (".affinity", "SurrogateAffinityPredictor"),
    "VinaDockEngine": (".affinity", "VinaDockEngine"),
    "TreeSearchEngine": (".search.tree_search", "TreeSearchEngine"),
    "MoLegoTrainer": (".training.trainer", "MoLegoTrainer"),
    "InferencePipeline": (".inference.pipeline", "InferencePipeline"),
    "AutoregressiveDesignPipeline": (
        ".inference.design_pipeline", "AutoregressiveDesignPipeline"
    ),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_IMPORTS:
        submod, attr = _LAZY_IMPORTS[name]
        module = import_module(submod, package="molego")
        return getattr(module, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
