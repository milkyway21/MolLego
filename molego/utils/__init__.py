"""MoLego 工具模块。"""

from .geometry import (
    compute_bond_length,
    compute_bond_angle,
    compute_dihedral_angle,
    compute_pairwise_distances,
    align_coords_to_reference,
    rotation_matrix_from_axis_angle,
    se3_transform,
    clamp_coords_to_box,
)
from .chem_utils import (
    validate_smiles,
    smiles_to_rdkit_mol,
    mol_to_smiles,
    compute_molecular_descriptors,
    canonicalize_smiles,
    fragment_smiles_to_mol,
    merge_fragments,
    mol_to_pdbqt_string,
)
from .tensor_utils import (
    safe_log,
    safe_softmax,
    top_p_filtering,
    top_k_filtering,
    masked_mean,
    masked_max,
    batched_index_select,
    scatter_mean,
)
from .logging_utils import (
    get_logger,
    Timer,
    log_model_summary,
)
from .paths import (
    project_root,
    resolve_run_dir,
    resolve_checkpoint_dir,
    resolve_log_dir,
    default_data_dir,
)

__all__ = [
    # geometry
    "compute_bond_length", "compute_bond_angle", "compute_dihedral_angle",
    "compute_pairwise_distances", "align_coords_to_reference",
    "rotation_matrix_from_axis_angle", "se3_transform", "clamp_coords_to_box",
    # chem_utils
    "validate_smiles", "smiles_to_rdkit_mol", "mol_to_smiles",
    "compute_molecular_descriptors", "canonicalize_smiles",
    "fragment_smiles_to_mol", "merge_fragments", "mol_to_pdbqt_string",
    # tensor_utils
    "safe_log", "safe_softmax", "top_p_filtering", "top_k_filtering",
    "masked_mean", "masked_max", "batched_index_select", "scatter_mean",
    # logging_utils
    "get_logger", "Timer", "log_model_summary",
    # paths
    "project_root", "resolve_run_dir", "resolve_checkpoint_dir",
    "resolve_log_dir", "default_data_dir",
]
