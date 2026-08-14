"""PDBbind data loading for native-complex Interaction World Model training.

The dataset uses the experimental/native ligand pose only to create training
labels.  The model input remains protein-pocket atoms, coordinates and local
features, so inference can run without a ligand.
"""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import os
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import Dataset

from ..core.interaction_types import InteractionFamily
from .interaction_annotations import (
    INTERACTION_TYPES,
    NUM_INTERACTION_TYPES,
    AtomRecord,
    atom_feature_vector,
    annotate_native_interactions,
    element_to_atom_type,
    parse_ligand_file,
    parse_protein_pdb,
)
from .pocket_geometry import (
    CAVITY_INTERACTION_TYPES,
    build_cavity_grid,
    build_cavity_targets,
    build_ligand_role_features,
    build_query_family_targets,
)


FEATURE_DIM: int = 6
_ELEMENT_MAP: dict[str, int] = {
    element: element_to_atom_type(element)
    for element in (
        "C",
        "N",
        "O",
        "S",
        "P",
        "H",
        "F",
        "CL",
        "BR",
        "I",
        "SE",
        "ZN",
        "MG",
        "CA",
        "FE",
        "MN",
        "CU",
        "CO",
        "NI",
        "UNKNOWN",
    )
}


class OversizedPocketError(ValueError):
    """Raised when a complete-residue pocket exceeds its configured safety limit."""


def _residue_key(record: AtomRecord) -> tuple[str, str, int, str]:
    return (
        record.chain_id,
        record.residue_name,
        record.residue_number,
        record.insertion_code,
    )


def select_pocket2mol_residues(
    protein_records: list[AtomRecord],
    ligand_records: list[AtomRecord],
    *,
    cutoff: float = 10.0,
    max_atoms: int | None = None,
) -> list[AtomRecord]:
    """Select complete residues whose closest atom is within ``cutoff`` of ligand.

    This follows the pocket10 convention used by Pocket2Mol-compatible data:
    the distance criterion decides which residues belong to the pocket, but it
    never removes individual atoms from a selected residue.
    """

    if cutoff <= 0:
        raise ValueError("cutoff must be positive")
    if max_atoms is not None and max_atoms < 1:
        raise ValueError("max_atoms must be positive when configured")
    if not protein_records or not ligand_records:
        raise ValueError("protein_records and ligand_records must be non-empty")

    protein_coords = torch.tensor(
        [record.coordinate for record in protein_records], dtype=torch.float32
    )
    ligand_coords = torch.tensor(
        [record.coordinate for record in ligand_records], dtype=torch.float32
    )
    minimum_distances = torch.cdist(protein_coords, ligand_coords).min(dim=1).values
    hit_indices = torch.nonzero(minimum_distances <= cutoff).flatten().tolist()
    selected_residues = {_residue_key(protein_records[index]) for index in hit_indices}
    if not selected_residues:
        raise ValueError("No protein residues fall within the configured pocket cutoff")

    selected = [
        record for record in protein_records if _residue_key(record) in selected_residues
    ]
    if max_atoms is not None and len(selected) > max_atoms:
        raise OversizedPocketError(
            f"Complete-residue pocket with {len(selected)} atoms exceeds safety limit "
            f"{max_atoms}; refusing to truncate residues"
        )
    return selected


class PDBbindDataset(Dataset):
    """Load native PDBbind complexes and generate weak interaction labels.

    Expected directory structure is either ``<root>/<pdb_id>/`` or a nested
    PDBbind release directory containing that folder.  Each complex must have
    ``*_protein.pdb`` and ``*_ligand.sdf`` or ``*_ligand.mol2``.  Missing
    ligands are hard errors because a fabricated ligand position would create
    scientifically invalid supervision.
    """

    def __init__(
        self,
        data_dir: str | Path,
        cutoff: float = 10.0,
        max_atoms: int | None = None,
        max_samples: Optional[int] = None,
        index_file: Optional[str] = None,
        cache_path: Optional[str | Path] = None,
        grid_spacing: float = 1.0,
        grid_padding: float = 4.0,
        max_query_points: int = 2048,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.cutoff = float(cutoff)
        self.max_atoms = None if max_atoms is None else int(max_atoms)
        self.max_samples = max_samples
        self.cache_path = Path(cache_path) if cache_path else None
        self.grid_spacing = float(grid_spacing)
        self.grid_padding = float(grid_padding)
        self.max_query_points = int(max_query_points)
        if self.cutoff <= 0:
            raise ValueError("cutoff must be positive")
        if self.max_atoms is not None and self.max_atoms < 1:
            raise ValueError("max_atoms must be positive when configured")
        if self.grid_spacing <= 0 or self.grid_padding < 0:
            raise ValueError("invalid cavity grid parameters")
        if self.max_query_points < 1:
            raise ValueError("max_query_points must be positive")

        index_path = self._resolve_index(index_file)
        self.index_statistics = self._index_statistics(index_path)
        self._pdb_ids = self._load_index(index_path)
        self.index_statistics["retained_entries"] = len(self._pdb_ids)
        self.index_statistics["filtered_entries"] = (
            self.index_statistics["raw_entries"] - self.index_statistics["retained_entries"]
        )
        if max_samples is not None:
            self._pdb_ids = self._pdb_ids[:max_samples]
        self.complex_directories = self._build_complex_index()

        self._cache: dict[int, dict[str, object]] = {}
        if self.cache_path and self.cache_path.exists():
            loaded = torch.load(self.cache_path, weights_only=False)
            if not isinstance(loaded, dict):
                raise ValueError(f"Dataset cache must be a dictionary: {self.cache_path}")
            self._cache = loaded

    def _resolve_index(self, index_file: Optional[str]) -> Path:
        candidates = [
            index_file,
            "INDEX_refined_set.2020",
            "INDEX_general_PL_data.2020",
            "INDEX_refined_data.2020",
            "INDEX_general_set.2020",
            "INDEX_general_PL.2020",
            "INDEX_general_PL.2020R1.lst",
        ]
        if index_file:
            candidates = [index_file]
        search_roots = (
            self.data_dir / "index" / "index",
            self.data_dir / "index",
            self.data_dir,
        )
        for candidate in candidates:
            if not candidate:
                continue
            candidate_path = Path(candidate)
            if candidate_path.is_absolute() and candidate_path.is_file():
                return candidate_path
            for root in search_roots:
                path = root / candidate
                if path.exists():
                    return path
        if not index_file:
            release_indexes = sorted(
                path
                for path in self.data_dir.rglob("INDEX*")
                if path.is_file() and "general_PL" in path.name
            )
            if release_indexes:
                return release_indexes[0]
        raise FileNotFoundError(
            f"No PDBbind index file found below {self.data_dir}. "
            f"Expected one of {candidates}"
        )

    @staticmethod
    def _load_index(index_path: Path) -> list[str]:
        pdb_ids: list[str] = []
        with index_path.open(encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                fields = line.strip().split()
                if not fields or fields[0].startswith("#"):
                    continue
                annotation = line.split("//", maxsplit=1)[-1].lower() if "//" in line else ""
                if "covalent" in annotation or "incomplete ligand" in annotation:
                    continue
                if len(fields[0]) == 4 and fields[0].isalnum():
                    pdb_ids.append(fields[0].lower())
        return pdb_ids

    @staticmethod
    def _index_statistics(index_path: Path) -> dict[str, int]:
        """Count raw index entries and intentional loader exclusions."""

        raw_entries = 0
        covalent_entries = 0
        incomplete_ligand_entries = 0
        filtered_entries = 0
        with index_path.open(encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                fields = line.strip().split()
                if not fields or fields[0].startswith("#"):
                    continue
                if len(fields[0]) != 4 or not fields[0].isalnum():
                    continue
                raw_entries += 1
                annotation = (
                    line.split("//", maxsplit=1)[-1].lower()
                    if "//" in line
                    else ""
                )
                is_covalent = "covalent" in annotation
                is_incomplete = "incomplete ligand" in annotation
                covalent_entries += int(is_covalent)
                incomplete_ligand_entries += int(is_incomplete)
                filtered_entries += int(is_covalent or is_incomplete)
        return {
            "raw_entries": raw_entries,
            "covalent_entries": covalent_entries,
            "incomplete_ligand_entries": incomplete_ligand_entries,
            "filtered_entries": filtered_entries,
        }

    def _build_complex_index(
        self, search_root: Optional[Path] = None
    ) -> dict[str, Path]:
        """Scan protein files once and map PDB IDs to complex directories."""

        root = Path(search_root) if search_root is not None else self.data_dir
        directories: dict[str, Path] = {}
        duplicates: dict[str, list[Path]] = {}
        for protein_path in _iter_protein_paths(root):
            pdb_id = protein_path.name[: -len("_protein.pdb")].lower()
            if pdb_id in directories and directories[pdb_id] != protein_path.parent:
                duplicates.setdefault(pdb_id, [directories[pdb_id]]).append(
                    protein_path.parent
                )
                continue
            directories[pdb_id] = protein_path.parent
        if duplicates:
            summary = "; ".join(
                f"{pdb_id}: {', '.join(str(path) for path in paths)}"
                for pdb_id, paths in sorted(duplicates.items())
            )
            raise ValueError(f"Duplicate complex directories detected: {summary}")
        return directories

    def _resolve_complex_dir(self, pdb_id: str) -> Path:
        path = self.complex_directories.get(pdb_id.lower())
        if path is not None:
            return path
        raise FileNotFoundError(
            f"No complex directory found for {pdb_id} below {self.data_dir}"
        )

    @staticmethod
    def _find_file(complex_dir: Path, pdb_id: str, suffix: str) -> Optional[Path]:
        preferred = complex_dir / f"{pdb_id}_{suffix}"
        if preferred.exists():
            return preferred
        case_insensitive = [
            path
            for path in complex_dir.iterdir()
            if path.is_file() and path.name.lower() == preferred.name.lower()
        ]
        if case_insensitive:
            return case_insensitive[0]
        return None

    def _protein_path(self, complex_dir: Path, pdb_id: str) -> Path:
        path = self._find_file(complex_dir, pdb_id, "protein.pdb")
        if path is None:
            matches = list(complex_dir.glob("*_protein.pdb"))
            path = matches[0] if matches else None
        if path is None:
            raise FileNotFoundError(f"Protein PDB not found for {pdb_id} in {complex_dir}")
        return path

    def _ligand_path(self, complex_dir: Path, pdb_id: str) -> Path:
        for suffix in ("ligand.sdf", "ligand.mol2"):
            path = self._find_file(complex_dir, pdb_id, suffix)
            if path is not None:
                return path
        matches = list(complex_dir.glob("*_ligand.sdf")) + list(
            complex_dir.glob("*_ligand.mol2")
        )
        if matches:
            return matches[0]
        raise FileNotFoundError(
            f"Native ligand file not found for {pdb_id} in {complex_dir}; "
            "refusing to fabricate a ligand position"
        )

    @staticmethod
    def _records_to_tensors(
        records: list[AtomRecord],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        coords = torch.tensor(
            [record.coordinate for record in records], dtype=torch.float32
        )
        atom_types = torch.tensor(
            [element_to_atom_type(record.element) for record in records],
            dtype=torch.long,
        )
        features = torch.tensor(
            [atom_feature_vector(record) for record in records], dtype=torch.float32
        )
        return coords, atom_types, features

    def _extract_pocket_records(
        self,
        protein_records: list[AtomRecord],
        ligand_records: list[AtomRecord],
    ) -> list[AtomRecord]:
        return select_pocket2mol_residues(
            protein_records,
            ligand_records,
            cutoff=self.cutoff,
            max_atoms=self.max_atoms,
        )

    @staticmethod
    def _residue_metadata(records: list[AtomRecord]) -> tuple[torch.Tensor, list[dict]]:
        residue_ids: dict[tuple[str, str, int, str], int] = {}
        indices: list[int] = []
        metadata: list[dict] = []
        for record in records:
            key = (
                record.chain_id,
                record.residue_name,
                record.residue_number,
                record.insertion_code,
            )
            if key not in residue_ids:
                residue_ids[key] = len(residue_ids)
                metadata.append(
                    {
                        "residue_index": residue_ids[key],
                        "residue_id": record.residue_key,
                        "chain_id": record.chain_id,
                        "residue_name": record.residue_name,
                        "residue_number": record.residue_number,
                        "insertion_code": record.insertion_code,
                    }
                )
            indices.append(residue_ids[key])
        return torch.tensor(indices, dtype=torch.long), metadata

    def __len__(self) -> int:
        return len(self._pdb_ids)

    def __getitem__(self, index: int) -> dict[str, object]:
        if index in self._cache:
            return self._cache[index]

        pdb_id = self._pdb_ids[index]
        complex_dir = self._resolve_complex_dir(pdb_id)
        protein_path = self._protein_path(complex_dir, pdb_id)
        sample = build_stage1_sample(
            protein_path,
            self._ligand_path(complex_dir, pdb_id),
            sample_id=pdb_id,
            cutoff=self.cutoff,
            max_atoms=self.max_atoms,
            grid_spacing=self.grid_spacing,
            grid_padding=self.grid_padding,
            max_query_points=self.max_query_points,
        )
        sample["protein_sequence_hash"] = self._protein_sequence_hash(protein_path)
        if self.cache_path:
            self._cache[index] = sample
        return sample

    @staticmethod
    def _protein_sequence_hash(protein_path: Path) -> str:
        """Hash the ordered ATOM residue sequence for deterministic grouping."""

        residues: list[str] = []
        seen: set[tuple[str, str, str]] = set()
        with protein_path.open(encoding="ascii", errors="ignore") as handle:
            for line in handle:
                if not line.startswith("ATOM  ") or len(line) < 27:
                    continue
                key = (line[21:22], line[22:26], line[26:27])
                if key in seen:
                    continue
                seen.add(key)
                residues.append(line[17:20].strip().upper())
        sequence = "-".join(residues)
        return hashlib.sha256(sequence.encode("ascii", errors="ignore")).hexdigest()

    # Compatibility helpers retained for callers that used the previous parser.
    def _parse_pdb_atoms(self, pdb_path: Path) -> tuple[torch.Tensor, torch.Tensor]:
        records = parse_protein_pdb(pdb_path)
        coords, atom_types, _ = self._records_to_tensors(records)
        return coords, atom_types

    def _parse_ligand_coords(self, pdb_id: str) -> Optional[torch.Tensor]:
        complex_dir = self._resolve_complex_dir(pdb_id)
        try:
            records = parse_ligand_file(self._ligand_path(complex_dir, pdb_id))
        except (FileNotFoundError, ValueError):
            return None
        if not records:
            return None
        return torch.tensor([record.coordinate for record in records], dtype=torch.float32)


def build_stage1_sample(
    protein_path: str | Path,
    ligand_path: str | Path,
    *,
    sample_id: str = "target",
    cutoff: float = 10.0,
    max_atoms: int | None = None,
    grid_spacing: float = 1.0,
    grid_padding: float = 4.0,
    max_query_points: int = 2048,
) -> dict[str, object]:
    """Build the Stage 1 contract for one positioned reference complex."""

    if cutoff <= 0 or (max_atoms is not None and max_atoms < 1) or max_query_points < 1:
        raise ValueError("invalid Stage 1 geometry limits")
    protein_records = parse_protein_pdb(protein_path)
    ligand_records = parse_ligand_file(ligand_path)
    if not protein_records:
        raise ValueError(f"No protein heavy atoms found in {protein_path}")
    if not ligand_records:
        raise ValueError(f"No ligand heavy atoms found in {ligand_path}")
    ligand_coords = torch.tensor(
        [record.coordinate for record in ligand_records], dtype=torch.float32
    )
    pocket_records = select_pocket2mol_residues(
        protein_records,
        ligand_records,
        cutoff=cutoff,
        max_atoms=max_atoms,
    )
    coords, atom_types, features = PDBbindDataset._records_to_tensors(pocket_records)
    annotation = annotate_native_interactions(pocket_records, ligand_records)
    residue_indices, residue_metadata = PDBbindDataset._residue_metadata(pocket_records)
    cavity = build_cavity_grid(
        pocket_records,
        ligand_records,
        spacing=grid_spacing,
        padding=grid_padding,
        max_points=max_query_points,
    )
    query_interactions = build_cavity_targets(
        cavity.points,
        ligand_records,
        interaction_pairs=annotation.pair_records,
    )
    return {
        "sample_id": sample_id,
        "pocket_selection": "pocket2mol_residue10",
        "pocket_cutoff": float(cutoff),
        "pocket_atom_count": len(pocket_records),
        "pocket_residue_count": len(residue_metadata),
        "atom_types": atom_types,
        "coords": coords,
        "features": features,
        "hotspot_labels": annotation.hotspot_labels,
        "interaction_type_labels": annotation.interaction_labels,
        "interaction_labels": annotation.interaction_labels,
        "intensity_labels": annotation.intensity_labels,
        "annotation_confidence": annotation.confidence_labels,
        "residue_indices": residue_indices,
        "residue_metadata": residue_metadata,
        "atom_metadata": [asdict(record) for record in pocket_records],
        "interaction_pairs": list(annotation.pair_records),
        "query_coords": cavity.points,
        "query_features": cavity.free_radius.unsqueeze(-1),
        "query_occupancy_labels": cavity.native_occupancy,
        "query_interaction_labels": query_interactions,
        "query_boundary_mask": cavity.boundary_mask,
        "ligand_coords": ligand_coords,
        "ligand_features": build_ligand_role_features(ligand_records),
    }


def _iter_protein_paths(root: Path) -> list[Path]:
    """Enumerate release proteins efficiently on Windows/WSL mounted disks."""

    release_root = root / "P-L" / "P-L"
    paths: list[Path] = []
    if release_root.is_dir():
        for period in os.scandir(release_root):
            if not period.is_dir():
                continue
            for complex_entry in os.scandir(period.path):
                if not complex_entry.is_dir():
                    continue
                pdb_id = complex_entry.name.lower()
                protein = Path(complex_entry.path) / f"{pdb_id}_protein.pdb"
                if protein.is_file():
                    paths.append(protein)
        return sorted(paths)
    for directory, _, filenames in os.walk(root):
        for filename in filenames:
            if filename.lower().endswith("_protein.pdb"):
                paths.append(Path(directory) / filename)
    return sorted(paths)


def collate_variable_length(batch: list[dict[str, object]]) -> dict[str, object]:
    """Pad variable-length pockets while preserving residue metadata."""

    if not batch:
        raise ValueError("Cannot collate an empty batch")
    max_atoms = max(int(sample["atom_types"].shape[0]) for sample in batch)
    batch_size = len(batch)

    atom_types = torch.zeros(batch_size, max_atoms, dtype=torch.long)
    coords = torch.zeros(batch_size, max_atoms, 3, dtype=torch.float32)
    features = torch.zeros(batch_size, max_atoms, FEATURE_DIM, dtype=torch.float32)
    mask = torch.zeros(batch_size, max_atoms, dtype=torch.bool)
    hotspot_labels = torch.zeros(batch_size, max_atoms, dtype=torch.float32)
    interaction_labels = torch.zeros(
        batch_size, max_atoms, NUM_INTERACTION_TYPES, dtype=torch.float32
    )
    intensity_labels = torch.zeros(batch_size, max_atoms, dtype=torch.float32)
    annotation_confidence = torch.zeros(batch_size, max_atoms, dtype=torch.float32)
    residue_indices = torch.full((batch_size, max_atoms), -1, dtype=torch.long)

    residue_metadata: list[list[dict]] = []
    atom_metadata: list[list[dict]] = []
    interaction_pairs: list[list[dict]] = []
    sample_ids: list[str] = []

    has_queries = all("query_coords" in sample for sample in batch)
    if has_queries:
        max_queries = max(int(sample["query_coords"].shape[0]) for sample in batch)
        query_coords = torch.zeros(batch_size, max_queries, 3, dtype=torch.float32)
        query_features = torch.zeros(batch_size, max_queries, 1, dtype=torch.float32)
        query_mask = torch.zeros(batch_size, max_queries, dtype=torch.bool)
        query_occupancy = torch.zeros(batch_size, max_queries, dtype=torch.float32)
        query_interactions = torch.zeros(
            batch_size,
            max_queries,
            len(CAVITY_INTERACTION_TYPES),
            dtype=torch.float32,
        )
        query_boundary = torch.zeros(batch_size, max_queries, dtype=torch.bool)
        query_families = torch.zeros(
            batch_size,
            max_queries,
            len(InteractionFamily),
            dtype=torch.float32,
        )
        query_family_mask = torch.zeros(
            batch_size, max_queries, dtype=torch.bool
        )

    has_ligands = all("ligand_coords" in sample for sample in batch)
    if has_ligands:
        max_ligand_atoms = max(int(sample["ligand_coords"].shape[0]) for sample in batch)
        ligand_coords = torch.zeros(batch_size, max_ligand_atoms, 3, dtype=torch.float32)
        ligand_features = torch.zeros(
            batch_size,
            max_ligand_atoms,
            len(CAVITY_INTERACTION_TYPES),
            dtype=torch.float32,
        )
        ligand_mask = torch.zeros(batch_size, max_ligand_atoms, dtype=torch.bool)
        ligand_feature_available = torch.zeros(batch_size, dtype=torch.bool)

    for batch_index, sample in enumerate(batch):
        count = int(sample["atom_types"].shape[0])
        atom_types[batch_index, :count] = sample["atom_types"]
        coords[batch_index, :count] = sample["coords"]
        features[batch_index, :count] = sample["features"]
        mask[batch_index, :count] = True
        hotspot_labels[batch_index, :count] = sample["hotspot_labels"]
        labels = sample.get("interaction_type_labels", sample.get("interaction_labels"))
        if labels is not None:
            interaction_labels[batch_index, :count] = labels
        intensity_labels[batch_index, :count] = sample["intensity_labels"]
        if "annotation_confidence" in sample:
            annotation_confidence[batch_index, :count] = sample["annotation_confidence"]
        if "residue_indices" in sample:
            residue_indices[batch_index, :count] = sample["residue_indices"]
        residue_metadata.append(sample.get("residue_metadata", []))
        atom_metadata.append(sample.get("atom_metadata", []))
        interaction_pairs.append(sample.get("interaction_pairs", []))
        sample_ids.append(str(sample.get("sample_id", batch_index)))
        if has_queries:
            query_count = int(sample["query_coords"].shape[0])
            query_coords[batch_index, :query_count] = sample["query_coords"]
            query_features[batch_index, :query_count] = sample["query_features"]
            query_mask[batch_index, :query_count] = True
            query_occupancy[batch_index, :query_count] = sample[
                "query_occupancy_labels"
            ]
            query_interactions[batch_index, :query_count] = sample[
                "query_interaction_labels"
            ]
            if "query_family_labels" in sample:
                query_families[batch_index, :query_count] = sample[
                    "query_family_labels"
                ]
                query_family_mask[batch_index, :query_count] = sample.get(
                    "query_family_mask",
                    torch.ones(query_count, dtype=torch.bool),
                )
            else:
                family_targets, family_target_mask = build_query_family_targets(
                    sample["query_interaction_labels"]
                )
                query_families[batch_index, :query_count] = family_targets
                query_family_mask[
                    batch_index, :query_count
                ] = family_target_mask
            query_boundary[batch_index, :query_count] = sample[
                "query_boundary_mask"
            ]
        if has_ligands:
            ligand_count = int(sample["ligand_coords"].shape[0])
            ligand_coords[batch_index, :ligand_count] = sample["ligand_coords"]
            if "ligand_features" in sample:
                ligand_features[batch_index, :ligand_count] = sample[
                    "ligand_features"
                ]
                ligand_feature_available[batch_index] = True
            ligand_mask[batch_index, :ligand_count] = True

    result: dict[str, object] = {
        "sample_id": sample_ids,
        "atom_types": atom_types,
        "coords": coords,
        "features": features,
        "mask": mask,
        "hotspot_labels": hotspot_labels,
        "interaction_type_labels": interaction_labels,
        "interaction_labels": interaction_labels,
        "intensity_labels": intensity_labels,
        "annotation_confidence": annotation_confidence,
        "residue_indices": residue_indices,
        "residue_metadata": residue_metadata,
        "atom_metadata": atom_metadata,
        "interaction_pairs": interaction_pairs,
    }
    if has_queries:
        result.update(
            {
                "query_coords": query_coords,
                "query_features": query_features,
                "query_mask": query_mask,
                "query_occupancy_labels": query_occupancy,
                "query_interaction_labels": query_interactions,
                "query_family_labels": query_families,
                "query_family_mask": query_family_mask,
                "query_boundary_mask": query_boundary,
            }
        )
        optional_query_fields = (
            "query_direction_labels",
            "query_direction_mask",
            "query_geometry_labels",
            "query_geometry_mask",
            "query_xp_utility_labels",
            "query_xp_utility_mask",
            "state_satisfaction_labels",
            "state_satisfaction_mask",
            "state_interaction_labels",
            "state_interaction_mask",
            "state_blocked_labels",
            "state_blocked_mask",
            "state_score_delta_labels",
            "state_score_delta_mask",
        )
        for field_name in optional_query_fields:
            if not all(field_name in sample for sample in batch):
                continue
            first = batch[0][field_name]
            if not isinstance(first, torch.Tensor):
                raise TypeError(f"{field_name} must be a tensor")
            padded = torch.zeros(
                (batch_size, max_queries, *first.shape[1:]), dtype=first.dtype
            )
            for batch_index, sample in enumerate(batch):
                value = sample[field_name]
                if not isinstance(value, torch.Tensor):
                    raise TypeError(f"{field_name} must be a tensor")
                query_count = int(sample["query_coords"].shape[0])
                if value.shape[0] != query_count or value.shape[1:] != first.shape[1:]:
                    raise ValueError(
                        f"{field_name} shape must align with query_coords"
                    )
                padded[batch_index, :query_count] = value
            result[field_name] = padded
    if has_ligands:
        result.update(
            {
                "ligand_coords": ligand_coords,
                "ligand_features": ligand_features,
                "ligand_mask": ligand_mask,
                "ligand_feature_available": ligand_feature_available,
            }
        )
    return result


class MockPDBbindDataset(Dataset):
    """Deterministic mock data with the same Stage 1 contract."""

    def __init__(
        self,
        num_samples: int = 100,
        max_atoms: int = 64,
        feature_dim: int = FEATURE_DIM,
        seed: int = 42,
    ) -> None:
        self.num_samples = num_samples
        self.max_atoms = max_atoms
        self.feature_dim = feature_dim
        self.seed = seed
        if self.max_atoms < 1:
            raise ValueError("max_atoms must be positive")
        generator = torch.Generator().manual_seed(seed)
        min_atoms = max(1, min(20, self.max_atoms // 2))
        self._sizes = torch.randint(
            min_atoms, self.max_atoms + 1, (num_samples,), generator=generator
        ).tolist()

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> dict[str, object]:
        count = self._sizes[index]
        generator = torch.Generator().manual_seed(self.seed + index)
        atom_types = torch.randint(0, 6, (count,), generator=generator)
        coords = torch.randn(count, 3, generator=generator) * 5.0
        features = torch.zeros(count, self.feature_dim)
        features[:, 0] = (atom_types == 0).float()
        features[:, 1] = (atom_types == 1).float()
        features[:, 2] = (atom_types == 2).float()
        features[:, 3] = ((atom_types == 0) & (torch.arange(count) % 5 == 0)).float()
        features[:, 4] = 0.0
        features[:, 5] = ((atom_types == 1) | (atom_types == 2)).float()

        interaction_labels = torch.zeros(count, NUM_INTERACTION_TYPES)
        interaction_labels[:, INTERACTION_TYPES.index("hbond_donor")] = features[:, 1]
        interaction_labels[:, INTERACTION_TYPES.index("hbond_acceptor")] = features[:, 2]
        interaction_labels[:, INTERACTION_TYPES.index("hydrophobic")] = features[:, 0]
        interaction_labels[:, INTERACTION_TYPES.index("pi_stacking")] = features[:, 3]
        hotspot_labels = (interaction_labels.sum(dim=-1) > 0).float()
        intensity_labels = hotspot_labels * 0.75
        residue_indices = torch.arange(count, dtype=torch.long) // 3
        residue_metadata = [
            {
                "residue_index": residue_index,
                "residue_id": f"A:MOCK{residue_index}",
                "chain_id": "A",
                "residue_name": "MOCK",
                "residue_number": residue_index,
                "insertion_code": "",
            }
            for residue_index in range(int(residue_indices.max().item()) + 1)
        ]
        query_coords = coords + 0.25 * torch.randn(
            count, 3, generator=generator
        )
        query_features = torch.rand(count, 1, generator=generator) + 0.25
        query_interactions = torch.zeros(count, len(CAVITY_INTERACTION_TYPES))
        query_interactions[:, CAVITY_INTERACTION_TYPES.index("ligand_hbond_donor")] = (
            features[:, 2]
        )
        query_interactions[
            :, CAVITY_INTERACTION_TYPES.index("ligand_hbond_acceptor")
        ] = features[:, 1]
        query_interactions[:, CAVITY_INTERACTION_TYPES.index("hydrophobic")] = (
            features[:, 0]
        )
        query_interactions[:, CAVITY_INTERACTION_TYPES.index("pi_stacking")] = (
            features[:, 3]
        )
        ligand_count = min(4, count)
        ligand_coords = query_coords[:ligand_count].clone()
        ligand_features = query_interactions[:ligand_count].clone()
        return {
            "sample_id": f"mock_{index}",
            "atom_types": atom_types,
            "coords": coords,
            "features": features,
            "hotspot_labels": hotspot_labels,
            "interaction_type_labels": interaction_labels,
            "interaction_labels": interaction_labels,
            "intensity_labels": intensity_labels,
            "annotation_confidence": torch.ones(count),
            "residue_indices": residue_indices,
            "residue_metadata": residue_metadata,
            "atom_metadata": [],
            "interaction_pairs": [],
            "query_coords": query_coords,
            "query_features": query_features,
            "query_occupancy_labels": hotspot_labels,
            "query_interaction_labels": query_interactions,
            "query_boundary_mask": torch.zeros(count, dtype=torch.bool),
            "ligand_coords": ligand_coords,
            "ligand_features": ligand_features,
        }
