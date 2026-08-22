"""Reference complex and complete-residue pocket context for MoLego-AllAI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from ..constructor.action_executor import snapshot_from_mol
from ..data.pdbbind_dataset import build_stage1_sample
from .protocol import MoleculeSnapshot


_INTERACTION_CUTOFFS = {
    "hbond_donor": 3.6,
    "hbond_acceptor": 3.6,
    "hydrophobic": 4.5,
    "pi_stacking": 5.5,
    "ionic": 5.0,
    "cation_pi": 6.0,
    "metal_or_halogen": 4.0,
}
_TARGETDIFF_PROTEIN_ELEMENTS = (1, 6, 7, 8, 16, 34)
_TARGETDIFF_AMINO_ACIDS = (
    "ALA", "CYS", "ASP", "GLU", "PHE", "GLY", "HIS", "ILE", "LYS", "LEU",
    "MET", "ASN", "PRO", "GLN", "ARG", "SER", "THR", "VAL", "TRP", "TYR",
)
_TARGETDIFF_BACKBONE_ATOMS = {"CA", "C", "N", "O"}


@dataclass(frozen=True)
class AllAIComplexContext:
    """Deterministic, model-free reference and pocket evidence."""

    sample: Mapping[str, Any]
    reference_mol: Chem.Mol
    reference_snapshot: MoleculeSnapshot
    pocket_residues: tuple[dict[str, Any], ...]
    reference_interactions: tuple[dict[str, Any], ...]

    def prompt_context(
        self,
        *,
        objective: Mapping[str, Any],
        fragment_guidance: str,
        reference_fixed_score: float | None,
    ) -> dict[str, Any]:
        from ..planner.fragment_database import build_allai_fragment_catalog

        return {
            "objective": dict(objective),
            "reference": {
                "canonical_isomeric_smiles": canonical_isomeric_smiles(
                    self.reference_mol
                ),
                "structure": self.reference_snapshot.to_dict(),
                "coordinates": [
                    list(coord) for coord in self.reference_snapshot.coordinates
                ],
                "fixed_pose_score": reference_fixed_score,
                "score_semantics": "VINA_FIXED_POSE_SCORE_ONLY",
            },
            "reference_interactions": list(self.reference_interactions),
            "fragment_guidance": fragment_guidance,
            "fragment_catalog": build_allai_fragment_catalog(limit=48),
            "pocket_residues": list(self.pocket_residues),
        }


def load_positioned_ligand(path: str | Path) -> Chem.Mol:
    """Load one sanitized, positioned ligand without creating a new conformer."""

    source = Path(path)
    suffix = source.suffix.lower()
    if suffix in {".sdf", ".mol"}:
        mol = Chem.MolFromMolFile(str(source), removeHs=False, sanitize=True)
    elif suffix == ".mol2":
        mol = Chem.MolFromMol2File(str(source), removeHs=False, sanitize=True)
    elif suffix in {".pdb", ".pdbqt"}:
        mol = Chem.MolFromPDBFile(str(source), removeHs=False, sanitize=True)
    else:
        raise ValueError(f"unsupported positioned ligand format: {suffix}")
    if mol is None:
        raise ValueError(f"RDKit could not parse ligand: {source}")
    if mol.GetNumConformers() == 0:
        raise ValueError("reference ligand requires positioned 3D coordinates")
    mol = Chem.RemoveHs(mol)
    Chem.SanitizeMol(mol)
    if mol.GetNumConformers() == 0:
        raise ValueError("reference ligand lost its positioned conformer")
    return mol


def snapshot_from_positioned_mol(mol: Chem.Mol) -> MoleculeSnapshot:
    conformer = mol.GetConformer()
    coordinates = tuple(
        (
            float(conformer.GetAtomPosition(index).x),
            float(conformer.GetAtomPosition(index).y),
            float(conformer.GetAtomPosition(index).z),
        )
        for index in range(mol.GetNumAtoms())
    )
    return snapshot_from_mol(mol, coordinates=coordinates)


def canonical_isomeric_smiles(mol: Chem.Mol) -> str:
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def exact_reference_copy(candidate: Chem.Mol, reference: Chem.Mol) -> bool:
    return canonical_isomeric_smiles(candidate) == canonical_isomeric_smiles(reference)


def reference_similarity(candidate: Chem.Mol, reference: Chem.Mol) -> float:
    """Report Morgan radius-2/2048-bit Tanimoto without applying a threshold."""

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    return float(
        DataStructs.TanimotoSimilarity(
            generator.GetFingerprint(candidate),
            generator.GetFingerprint(reference),
        )
    )


def _pocket_residues(sample: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
    grouped: dict[str, dict[str, Any]] = {}
    for atom in sample.get("atom_metadata", []):
        atom = dict(atom)
        residue_id = (
            f"{atom.get('chain_id', '')}:{atom.get('residue_name', '')}"
            f"{atom.get('residue_number', 0)}{atom.get('insertion_code', '')}"
        )
        entry = grouped.setdefault(residue_id, {
            "residue_id": residue_id,
            "chain_id": atom.get("chain_id", ""),
            "residue_name": atom.get("residue_name", ""),
            "residue_number": atom.get("residue_number", 0),
            "insertion_code": atom.get("insertion_code", ""),
            "atoms": [],
        })
        entry["atoms"].append({
            "atom_name": atom.get("atom_name", ""),
            "element": atom.get("element", ""),
            "xyz": list(atom["coordinate"]),
        })
    residues: list[dict[str, Any]] = []
    for residue_id in sorted(grouped):
        entry = grouped[residue_id]
        atoms = entry["atoms"]
        entry["centroid"] = [
            sum(float(atom["xyz"][axis]) for atom in atoms) / len(atoms)
            for axis in range(3)
        ]
        residues.append(entry)
    return tuple(residues)


def targetdiff_protein_features(
    atom_metadata: Sequence[Mapping[str, Any]],
) -> tuple[tuple[float, ...], ...]:
    """Build the repository's 27D TargetDiff protein feature contract."""

    amino_acid_indices = {
        name: index for index, name in enumerate(_TARGETDIFF_AMINO_ACIDS)
    }
    periodic_table = Chem.GetPeriodicTable()
    rows: list[tuple[float, ...]] = []
    for atom in atom_metadata:
        element = str(atom.get("element", "")).title()
        atomic_number = int(periodic_table.GetAtomicNumber(element))
        if atomic_number <= 0:
            raise ValueError(f"unknown protein element for TargetDiff: {element}")
        element_features = tuple(
            float(atomic_number == candidate)
            for candidate in _TARGETDIFF_PROTEIN_ELEMENTS
        )
        residue_features = [0.0] * len(_TARGETDIFF_AMINO_ACIDS)
        residue_index = amino_acid_indices.get(
            str(atom.get("residue_name", "")).upper()
        )
        if residue_index is not None:
            residue_features[residue_index] = 1.0
        backbone = float(
            str(atom.get("atom_name", "")).upper()
            in _TARGETDIFF_BACKBONE_ATOMS
        )
        rows.append(element_features + tuple(residue_features) + (backbone,))
    return tuple(rows)


def aggregate_interactions(
    pair_records: Sequence[Mapping[str, Any]],
    *,
    limit: int,
    minimum_geometry_score: float = 0.0,
    strong_score_threshold: float | None = None,
) -> tuple[dict[str, Any], ...]:
    """Rank residue interactions by deterministic geometry support."""

    grouped: dict[str, dict[str, Any]] = {}
    for record in pair_records:
        residue_id = str(record.get("protein_residue", ""))
        if not residue_id:
            continue
        interaction_type = str(record.get("interaction_type", ""))
        distance = float(record.get("distance", 0.0))
        confidence = float(record.get("confidence", 0.0))
        cutoff = _INTERACTION_CUTOFFS.get(interaction_type, max(distance, 1.0))
        score = confidence * max(0.0, min(1.0, 1.0 - distance / cutoff))
        entry = grouped.setdefault(residue_id, {
            "residue_id": residue_id,
            "geometry_score": 0.0,
            "interaction_count": 0,
            "interaction_types": set(),
            "minimum_distance_A": distance,
            "ligand_atom_indices": set(),
        })
        entry["geometry_score"] = max(float(entry["geometry_score"]), score)
        entry["interaction_count"] = int(entry["interaction_count"]) + 1
        entry["interaction_types"].add(interaction_type)
        entry["minimum_distance_A"] = min(
            float(entry["minimum_distance_A"]), distance
        )
        ligand_atom_index = record.get("ligand_atom_index")
        if isinstance(ligand_atom_index, int):
            entry["ligand_atom_indices"].add(ligand_atom_index)
    ranked = sorted(
        grouped.values(),
        key=lambda item: (
            -float(item["geometry_score"]),
            -int(item["interaction_count"]),
            str(item["residue_id"]),
        ),
    )[:limit]
    output: list[dict[str, Any]] = []
    for index, entry in enumerate(ranked):
        if float(entry["geometry_score"]) < minimum_geometry_score:
            continue
        if strong_score_threshold is None:
            strong = index < 3
        else:
            strong = float(entry["geometry_score"]) >= strong_score_threshold
        output.append({
            **entry,
            "interaction_types": sorted(entry["interaction_types"]),
            "ligand_atom_indices": sorted(entry["ligand_atom_indices"]),
            "strong_geometric_support": strong,
            "strength_semantics": (
                "score_threshold_deterministic_geometry_not_energy"
                if strong_score_threshold is not None
                else "top3_deterministic_geometry_not_energy"
            ),
        })
    return tuple(output)


def build_allai_complex_context(
    protein_path: str | Path,
    reference_ligand_path: str | Path,
    *,
    pocket_id: str,
    cutoff: float = 10.0,
) -> AllAIComplexContext:
    """Build the complete-residue 10 Å context without Stage-1 model inference."""

    sample = build_stage1_sample(
        protein_path,
        reference_ligand_path,
        sample_id=pocket_id,
        cutoff=cutoff,
    )
    reference_mol = load_positioned_ligand(reference_ligand_path)
    return AllAIComplexContext(
        sample=sample,
        reference_mol=reference_mol,
        reference_snapshot=snapshot_from_positioned_mol(reference_mol),
        pocket_residues=_pocket_residues(sample),
        reference_interactions=aggregate_interactions(
            sample.get("interaction_pairs", []), limit=15
        ),
    )


def write_clipped_pocket_pdb(
    atom_metadata: Sequence[Mapping[str, Any]],
    output_path: str | Path,
) -> Path:
    """Write the already-selected complete pocket residues as a new PDB artifact."""

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for serial, atom in enumerate(atom_metadata, start=1):
        x, y, z = (float(value) for value in atom["coordinate"])
        atom_name = str(atom.get("atom_name", "X"))[:4]
        residue_name = str(atom.get("residue_name", "UNK"))[:3]
        chain = str(atom.get("chain_id", " "))[:1] or " "
        residue_number = int(atom.get("residue_number", 0))
        insertion = str(atom.get("insertion_code", " "))[:1] or " "
        element = str(atom.get("element", ""))[:2].upper()
        lines.append(
            f"ATOM  {serial:5d} {atom_name:>4s} {residue_name:>3s} {chain}"
            f"{residue_number:4d}{insertion}   {x:8.3f}{y:8.3f}{z:8.3f}"
            f"  1.00  0.00          {element:>2s}"
        )
    lines.extend(("TER", "END"))
    output.write_text("\n".join(lines) + "\n", encoding="ascii")
    return output
