"""Data loading package.

Provides:
- PDBbindDataset: Protein-ligand complex dataset for Stage 1 training.
- MockPDBbindDataset: Random pocket data for pipeline testing without real data.
- collate_variable_length: Collate function for variable-length pockets.
- PseudoTrajectoryBuilder: deterministic pseudo supervision for Stage 2.
- Stage2DatasetV2 / build_stage2_dataset / collate_stage2: Stage-2 AR data.
"""

from __future__ import annotations

__all__ = [
    "PDBbindDataset",
    "MockPDBbindDataset",
    "collate_variable_length",
    "build_stage2_dataset",
    "collate_stage2",
    "Stage2DatasetV2",
    "PseudoTrajectoryBuilder",
    "AtomRecord",
    "INTERACTION_TYPES",
    "annotate_native_interactions",
    "build_stage1_sample",
    "ProcessedStage1Dataset",
    "Stage1Preprocessor",
    "PocketBudgetBatchSampler",
    "CAVITY_INTERACTION_TYPES",
    "ArchitectStage2Dataset",
    "build_architect_stage2_dataset",
    "collate_architect_stage2",
    "GlideXPPackage",
    "GlideXPSupervisedDataset",
    "PoseMode",
    "DiffDynamicPocketSelection",
    "resolve_diffdynamic_pocket",
]


def __getattr__(name: str):
    """Lazy import so ``import molego.data`` succeeds before M1 modules land."""
    if name in ("PDBbindDataset", "MockPDBbindDataset", "collate_variable_length", "build_stage1_sample"):
        from molego.data.pdbbind_dataset import PDBbindDataset, MockPDBbindDataset, build_stage1_sample, collate_variable_length

        return {
            "PDBbindDataset": PDBbindDataset,
            "MockPDBbindDataset": MockPDBbindDataset,
            "collate_variable_length": collate_variable_length,
            "build_stage1_sample": build_stage1_sample,
        }[name]
    if name in (
        "ProcessedStage1Dataset",
        "Stage1Preprocessor",
        "PocketBudgetBatchSampler",
    ):
        from molego.data.stage1_preprocess import (
            PocketBudgetBatchSampler,
            ProcessedStage1Dataset,
            Stage1Preprocessor,
        )

        return {
            "ProcessedStage1Dataset": ProcessedStage1Dataset,
            "Stage1Preprocessor": Stage1Preprocessor,
            "PocketBudgetBatchSampler": PocketBudgetBatchSampler,
        }[name]
    if name == "CAVITY_INTERACTION_TYPES":
        from molego.data.pocket_geometry import CAVITY_INTERACTION_TYPES

        return CAVITY_INTERACTION_TYPES
    if name in ("build_stage2_dataset", "collate_stage2", "Stage2DatasetV2"):
        from molego.data import stage2_dataset as _s2

        return getattr(_s2, name)
    if name in (
        "ArchitectStage2Dataset",
        "build_architect_stage2_dataset",
        "collate_architect_stage2",
    ):
        from molego.data import architect_stage2 as _architect_s2

        return getattr(_architect_s2, name)
    if name in ("GlideXPPackage", "PoseMode"):
        from molego.data import glide_xp as _glide_xp

        return getattr(_glide_xp, name)
    if name == "GlideXPSupervisedDataset":
        from molego.data.glide_xp_supervision import GlideXPSupervisedDataset

        return GlideXPSupervisedDataset
    if name == "PseudoTrajectoryBuilder":
        from molego.data.dataset import PseudoTrajectoryBuilder

        return PseudoTrajectoryBuilder
    if name in ("DiffDynamicPocketSelection", "resolve_diffdynamic_pocket"):
        from molego.data.diffdynamic_selection import (
            DiffDynamicPocketSelection,
            resolve_diffdynamic_pocket,
        )

        return {
            "DiffDynamicPocketSelection": DiffDynamicPocketSelection,
            "resolve_diffdynamic_pocket": resolve_diffdynamic_pocket,
        }[name]
    if name in ("AtomRecord", "INTERACTION_TYPES", "annotate_native_interactions"):
        from molego.data.interaction_annotations import (
            AtomRecord,
            INTERACTION_TYPES,
            annotate_native_interactions,
        )
        return {
            "AtomRecord": AtomRecord,
            "INTERACTION_TYPES": INTERACTION_TYPES,
            "annotate_native_interactions": annotate_native_interactions,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
