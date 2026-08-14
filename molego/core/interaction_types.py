"""Shared interaction and opportunity vocabularies across MoLego stages."""

from __future__ import annotations

from enum import Enum


class InteractionFamily(str, Enum):
    """Biologically distinct protein-ligand interaction families."""

    DIRECT_HBOND = "DIRECT_HBOND"
    SALT_BRIDGE = "SALT_BRIDGE"
    HYDROPHOBIC_PACKING = "HYDROPHOBIC_PACKING"
    PI_STACKING = "PI_STACKING"
    CATION_PI = "CATION_PI"
    METAL_COORDINATION = "METAL_COORDINATION"
    HALOGEN_BOND = "HALOGEN_BOND"
    WATER_BRIDGE = "WATER_BRIDGE"
    STERIC_CLASH = "STERIC_CLASH"
    POLAR_EXPOSURE_PENALTY = "POLAR_EXPOSURE_PENALTY"


class LigandRole(str, Enum):
    """Ligand-side chemical feature required at an opportunity."""

    HBOND_DONOR = "HBOND_DONOR"
    HBOND_ACCEPTOR = "HBOND_ACCEPTOR"
    HYDROPHOBIC = "HYDROPHOBIC"
    AROMATIC = "AROMATIC"
    CATION = "CATION"
    ANION = "ANION"
    METAL_COORDINATOR = "METAL_COORDINATOR"
    HALOGEN_DONOR = "HALOGEN_DONOR"
    WATER_BRIDGE_DONOR = "WATER_BRIDGE_DONOR"
    WATER_BRIDGE_ACCEPTOR = "WATER_BRIDGE_ACCEPTOR"


class OpportunityStatus(str, Enum):
    """Current satisfaction state of a protein-conditioned opportunity."""

    UNSATISFIED = "UNSATISFIED"
    SATISFIED = "SATISFIED"
    BLOCKED = "BLOCKED"
    UNKNOWN = "UNKNOWN"
