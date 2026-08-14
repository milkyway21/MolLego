"""Native-complex interaction labels for the Interaction World Model.

The annotation code deliberately uses the experimental/native ligand pose as
the source of supervision.  It does not run docking and it does not silently
invent a ligand position when a ligand file is missing.  The resulting labels
are geometry-derived weak labels, not experimental mechanistic annotations.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import torch


INTERACTION_TYPES: tuple[str, ...] = (
    "hbond_donor",
    "hbond_acceptor",
    "hydrophobic",
    "pi_stacking",
    "ionic",
    "cation_pi",
    "metal_or_halogen",
)
NUM_INTERACTION_TYPES = len(INTERACTION_TYPES)
INTERACTION_TYPE_TO_INDEX = {
    name: index for index, name in enumerate(INTERACTION_TYPES)
}

_ELEMENT_TO_ATOM_TYPE: dict[str, int] = {
    "C": 0,
    "N": 1,
    "O": 2,
    "S": 3,
    "P": 4,
    "H": 5,
    "F": 6,
    "CL": 7,
    "BR": 8,
    "I": 9,
    "SE": 10,
    "ZN": 11,
    "MG": 12,
    "CA": 13,
    "FE": 14,
    "MN": 15,
    "CU": 16,
    "CO": 17,
    "NI": 18,
    "UNKNOWN": 19,
}

_METAL_ELEMENTS = {"ZN", "MG", "CA", "FE", "MN", "CU", "CO", "NI", "NA", "K"}
_HALOGEN_ELEMENTS = {"F", "CL", "BR", "I"}
_AROMATIC_RESIDUES = {"PHE", "TYR", "TRP", "HIS"}
_HYDROPHOBIC_RESIDUES = {
    "ALA",
    "VAL",
    "LEU",
    "ILE",
    "MET",
    "PRO",
    "PHE",
    "TRP",
    "TYR",
}


@dataclass(frozen=True)
class AtomRecord:
    """A protein or ligand atom with the chemistry needed for weak labels."""

    coordinate: tuple[float, float, float]
    element: str
    atom_name: str = ""
    residue_name: str = ""
    chain_id: str = ""
    residue_number: int = 0
    insertion_code: str = ""
    is_aromatic: bool = False
    is_hbond_donor: bool = False
    is_hbond_acceptor: bool = False
    is_hydrophobic: bool = False
    formal_charge: int = 0
    is_metal: bool = False
    is_halogen: bool = False

    @property
    def residue_key(self) -> str:
        """Return a stable human-readable residue identifier."""

        if not self.residue_name:
            return ""
        insertion = self.insertion_code.strip()
        return f"{self.chain_id}:{self.residue_name}{self.residue_number}{insertion}"


@dataclass(frozen=True)
class InteractionAnnotation:
    """Atom-level labels and auditable native-pose interaction pairs."""

    hotspot_labels: torch.Tensor
    interaction_labels: torch.Tensor
    intensity_labels: torch.Tensor
    confidence_labels: torch.Tensor
    pair_records: tuple[dict[str, object], ...]


def element_to_atom_type(element: str) -> int:
    """Map an element symbol to the stable model vocabulary."""

    normalized = element.strip().upper()
    return _ELEMENT_TO_ATOM_TYPE.get(normalized, _ELEMENT_TO_ATOM_TYPE["UNKNOWN"])


def atom_feature_vector(atom: AtomRecord) -> list[float]:
    """Build the six-dimensional protein atom feature vector."""

    polar = atom.element in {"N", "O", "S", "P"}
    charged = atom.formal_charge != 0
    return [
        float(atom.is_hydrophobic),
        float(atom.is_hbond_donor),
        float(atom.is_hbond_acceptor),
        float(atom.is_aromatic),
        float(charged),
        float(polar),
    ]


def annotate_native_interactions(
    protein_atoms: Sequence[AtomRecord],
    ligand_atoms: Sequence[AtomRecord],
) -> InteractionAnnotation:
    """Generate geometry-derived labels from a native complex.

    Labels are multi-label: one protein atom may participate in more than one
    interaction type.  A pair is retained in ``pair_records`` so downstream
    residue reports can cite the supporting ligand atom and distance.
    """

    atom_count = len(protein_atoms)
    interaction_labels = torch.zeros(
        atom_count, NUM_INTERACTION_TYPES, dtype=torch.float32
    )
    intensity_labels = torch.zeros(atom_count, dtype=torch.float32)
    confidence_labels = torch.zeros(atom_count, dtype=torch.float32)
    pair_records: list[dict[str, object]] = []

    if not protein_atoms or not ligand_atoms:
        return InteractionAnnotation(
            hotspot_labels=torch.zeros(atom_count, dtype=torch.float32),
            interaction_labels=interaction_labels,
            intensity_labels=intensity_labels,
            confidence_labels=confidence_labels,
            pair_records=tuple(),
        )

    cutoff_by_type = {
        "hbond_donor": 3.6,
        "hbond_acceptor": 3.6,
        "hydrophobic": 4.5,
        "pi_stacking": 5.5,
        "ionic": 5.0,
        "cation_pi": 6.0,
        "metal_or_halogen": 4.0,
    }
    confidence_by_type = {
        "hbond_donor": 1.0,
        "hbond_acceptor": 1.0,
        "hydrophobic": 0.75,
        "pi_stacking": 0.70,
        "ionic": 0.95,
        "cation_pi": 0.75,
        "metal_or_halogen": 0.60,
    }

    def add_pair(
        protein_index: int,
        ligand_index: int,
        interaction_type: str,
        distance: float,
    ) -> None:
        cutoff = cutoff_by_type[interaction_type]
        if distance > cutoff:
            return
        type_index = INTERACTION_TYPE_TO_INDEX[interaction_type]
        confidence = confidence_by_type[interaction_type]
        intensity = confidence * max(0.0, min(1.0, 1.0 - distance / cutoff))
        interaction_labels[protein_index, type_index] = 1.0
        intensity_labels[protein_index] = max(
            intensity_labels[protein_index], intensity
        )
        confidence_labels[protein_index] = max(
            confidence_labels[protein_index], confidence
        )
        pair_records.append(
            {
                "protein_atom_index": protein_index,
                "ligand_atom_index": ligand_index,
                "interaction_type": interaction_type,
                "distance": float(distance),
                "confidence": confidence,
                "protein_residue": protein_atoms[protein_index].residue_key,
            }
        )

    for protein_index, protein_atom in enumerate(protein_atoms):
        px, py, pz = protein_atom.coordinate
        for ligand_index, ligand_atom in enumerate(ligand_atoms):
            lx, ly, lz = ligand_atom.coordinate
            distance = ((px - lx) ** 2 + (py - ly) ** 2 + (pz - lz) ** 2) ** 0.5

            if protein_atom.is_hbond_donor and ligand_atom.is_hbond_acceptor:
                add_pair(protein_index, ligand_index, "hbond_donor", distance)
            if protein_atom.is_hbond_acceptor and ligand_atom.is_hbond_donor:
                add_pair(protein_index, ligand_index, "hbond_acceptor", distance)

            if protein_atom.is_hydrophobic and ligand_atom.is_hydrophobic:
                add_pair(protein_index, ligand_index, "hydrophobic", distance)

            opposite_charge = (
                protein_atom.formal_charge != 0
                and ligand_atom.formal_charge != 0
                and protein_atom.formal_charge * ligand_atom.formal_charge < 0
            )
            if opposite_charge:
                add_pair(protein_index, ligand_index, "ionic", distance)

            if protein_atom.is_aromatic and ligand_atom.is_aromatic:
                add_pair(protein_index, ligand_index, "pi_stacking", distance)

            protein_cation = protein_atom.formal_charge > 0
            ligand_cation = ligand_atom.formal_charge > 0
            if (protein_cation and ligand_atom.is_aromatic) or (
                protein_atom.is_aromatic and ligand_cation
            ):
                add_pair(protein_index, ligand_index, "cation_pi", distance)

            metal_or_halogen = (
                protein_atom.is_metal
                and (ligand_atom.is_hbond_donor or ligand_atom.is_hbond_acceptor)
            ) or (
                ligand_atom.is_halogen and protein_atom.is_hbond_acceptor
            )
            if metal_or_halogen:
                add_pair(protein_index, ligand_index, "metal_or_halogen", distance)

    hotspot_labels = (interaction_labels.sum(dim=-1) > 0).to(torch.float32)
    return InteractionAnnotation(
        hotspot_labels=hotspot_labels,
        interaction_labels=interaction_labels,
        intensity_labels=intensity_labels,
        confidence_labels=confidence_labels,
        pair_records=tuple(pair_records),
    )


def parse_protein_pdb(pdb_path: str | Path) -> list[AtomRecord]:
    """Parse protein atoms and retain residue-level metadata.

    Alternate locations other than blank/A are ignored.  Hydrogen atoms are
    skipped because the current pocket encoder operates on heavy atoms.
    """

    atoms: list[AtomRecord] = []
    with Path(pdb_path).open(encoding="ascii", errors="ignore") as handle:
        for line in handle:
            if not line.startswith(("ATOM  ", "HETATM")) or len(line) < 54:
                continue
            altloc = line[16:17].strip()
            if altloc not in {"", "A", "1"}:
                continue
            try:
                coordinate = (
                    float(line[30:38]),
                    float(line[38:46]),
                    float(line[46:54]),
                )
                residue_number = int(line[22:26].strip() or 0)
            except ValueError:
                continue

            atom_name = line[12:16].strip().upper()
            residue_name = line[17:20].strip().upper()
            if line.startswith("HETATM") and residue_name in {"HOH", "WAT", "DOD"}:
                continue
            chain_id = line[21:22].strip()
            insertion_code = line[26:27].strip()
            element = line[76:78].strip().upper()
            if not element:
                element = _infer_element(atom_name)
            if element == "H":
                continue

            atoms.append(
                _make_protein_atom(
                    coordinate=coordinate,
                    element=element,
                    atom_name=atom_name,
                    residue_name=residue_name,
                    chain_id=chain_id,
                    residue_number=residue_number,
                    insertion_code=insertion_code,
                )
            )
    return atoms


def parse_ligand_file(ligand_path: str | Path) -> list[AtomRecord]:
    """Parse a PDBbind ligand SDF or MOL2 file into atom records."""

    path = Path(ligand_path)
    if path.suffix.lower() == ".sdf":
        rdkit_records = _parse_sdf_with_rdkit(path)
        if rdkit_records:
            return rdkit_records
        raise ValueError(
            f"RDKit could not parse and sanitize ligand SDF: {path}; "
            "low-quality heuristic fallback is disabled"
        )
    if path.suffix.lower() == ".mol2":
        return _parse_mol2(path)
    raise ValueError(f"Unsupported ligand format: {path.suffix}")


def _make_protein_atom(
    *,
    coordinate: tuple[float, float, float],
    element: str,
    atom_name: str,
    residue_name: str,
    chain_id: str,
    residue_number: int,
    insertion_code: str,
) -> AtomRecord:
    element = element.upper()
    atom_name = atom_name.upper()
    aromatic = residue_name in _AROMATIC_RESIDUES and atom_name in _aromatic_atom_names(
        residue_name
    )
    donor = _protein_is_donor(residue_name, atom_name, element)
    acceptor = _protein_is_acceptor(residue_name, atom_name, element)
    formal_charge = _protein_formal_charge(residue_name, atom_name)
    hydrophobic = (
        residue_name in _HYDROPHOBIC_RESIDUES
        and element == "C"
        and atom_name not in {"C", "CA"}
    )
    return AtomRecord(
        coordinate=coordinate,
        element=element,
        atom_name=atom_name,
        residue_name=residue_name,
        chain_id=chain_id,
        residue_number=residue_number,
        insertion_code=insertion_code,
        is_aromatic=aromatic,
        is_hbond_donor=donor,
        is_hbond_acceptor=acceptor,
        is_hydrophobic=hydrophobic,
        formal_charge=formal_charge,
        is_metal=element in _METAL_ELEMENTS,
        is_halogen=element in _HALOGEN_ELEMENTS,
    )


def _aromatic_atom_names(residue_name: str) -> set[str]:
    return {
        "PHE": {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
        "TYR": {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
        "TRP": {"CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"},
        "HIS": {"CG", "ND1", "CD2", "CE1", "NE2"},
    }.get(residue_name, set())


def _protein_is_donor(residue_name: str, atom_name: str, element: str) -> bool:
    if element == "N":
        return not (residue_name == "PRO" and atom_name == "N")
    if element == "O":
        return atom_name in {"OG", "OG1", "OH", "OXT"}
    if element == "S":
        return atom_name in {"SG", "SD"}
    return False


def _protein_is_acceptor(residue_name: str, atom_name: str, element: str) -> bool:
    if element == "O":
        return True
    if element == "S":
        return True
    if element == "N":
        return atom_name in {"ND1", "NE2", "OD1", "OD2"} and residue_name == "HIS"
    return False


def _protein_formal_charge(residue_name: str, atom_name: str) -> int:
    if residue_name in {"ASP", "GLU"} and atom_name in {
        "OD1",
        "OD2",
        "OE1",
        "OE2",
    }:
        return -1
    if residue_name == "LYS" and atom_name == "NZ":
        return 1
    if residue_name == "ARG" and atom_name in {"NE", "NH1", "NH2"}:
        return 1
    return 0


def _infer_element(atom_name: str) -> str:
    letters = "".join(character for character in atom_name if character.isalpha())
    if not letters:
        return "UNKNOWN"
    if len(letters) >= 2 and letters[:2].upper() in {"CL", "BR"}:
        return letters[:2].upper()
    return letters[0].upper()


def _parse_sdf_with_rdkit(path: Path) -> list[AtomRecord]:
    try:
        from rdkit import Chem
    except ImportError:
        return []

    try:
        molecule = Chem.MolFromMolFile(str(path), removeHs=False, sanitize=True)
    except Exception:
        return []
    if molecule is None or molecule.GetNumConformers() == 0:
        return []

    def is_hbond_acceptor(atom: object, element: str) -> bool:
        """Apply a small atom-level HBA heuristic without rejecting amines."""

        if element not in {"N", "O", "S"} or int(atom.GetFormalCharge()) > 0:
            return False
        has_hydrogen = atom.GetTotalNumHs() > 0 or any(
            neighbour.GetSymbol() == "H" for neighbour in atom.GetNeighbors()
        )
        if element == "N":
            # Aromatic [nH] and amide-like nitrogens are not acceptors;
            # neutral aliphatic primary/secondary amines are acceptors.
            if atom.GetIsAromatic() and has_hydrogen:
                return False
            for neighbour in atom.GetNeighbors():
                if neighbour.GetSymbol() != "C":
                    continue
                for bond in neighbour.GetBonds():
                    other = bond.GetOtherAtom(neighbour)
                    if (
                        other.GetIdx() != atom.GetIdx()
                        and other.GetSymbol() == "O"
                        and bond.GetBondType() == Chem.BondType.DOUBLE
                    ):
                        return False
        if element == "O" and has_hydrogen:
            # Carboxylic-acid hydroxyl oxygen is conventionally not an HBA.
            for neighbour in atom.GetNeighbors():
                if neighbour.GetSymbol() != "C":
                    continue
                for bond in neighbour.GetBonds():
                    other = bond.GetOtherAtom(neighbour)
                    if (
                        other.GetIdx() != atom.GetIdx()
                        and other.GetSymbol() == "O"
                        and bond.GetBondType() == Chem.BondType.DOUBLE
                    ):
                        return False
        return True

    conformer = molecule.GetConformer()
    records: list[AtomRecord] = []
    for index, atom in enumerate(molecule.GetAtoms()):
        element = atom.GetSymbol().upper()
        if element == "H":
            continue
        position = conformer.GetAtomPosition(index)
        formal_charge = int(atom.GetFormalCharge())
        has_hydrogen = atom.GetTotalNumHs() > 0 or any(
            neighbour.GetSymbol() == "H" for neighbour in atom.GetNeighbors()
        )
        donor = element in {"N", "O", "S"} and has_hydrogen
        acceptor = is_hbond_acceptor(atom, element)
        records.append(
            AtomRecord(
                coordinate=(float(position.x), float(position.y), float(position.z)),
                element=element,
                atom_name=f"LIG{index}",
                is_aromatic=bool(atom.GetIsAromatic()),
                is_hbond_donor=donor,
                is_hbond_acceptor=acceptor,
                is_hydrophobic=element == "C" or bool(atom.GetIsAromatic()),
                formal_charge=formal_charge,
                is_metal=element in _METAL_ELEMENTS,
                is_halogen=element in _HALOGEN_ELEMENTS,
            )
        )
    return records


def _parse_sdf_fallback(path: Path) -> list[AtomRecord]:
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    if len(lines) < 4:
        return []
    try:
        counts = lines[3].split()
        atom_count = int(counts[0])
        bond_count = int(counts[1]) if len(counts) > 1 else 0
    except (IndexError, ValueError):
        return []

    records: list[AtomRecord] = []
    for index in range(atom_count):
        line_index = 4 + index
        if line_index >= len(lines):
            break
        fields = lines[line_index].split()
        if len(fields) < 4:
            continue
        try:
            coordinate = (float(fields[0]), float(fields[1]), float(fields[2]))
        except ValueError:
            continue
        element = fields[3].upper()
        if element == "H":
            continue
        records.append(_make_ligand_atom(coordinate, element, index, False, 0))

    aromatic_indices: set[int] = set()
    for index in range(bond_count):
        line_index = 4 + atom_count + index
        if line_index >= len(lines):
            break
        fields = lines[line_index].split()
        if len(fields) >= 4 and fields[3] == "4":
            try:
                aromatic_indices.update({int(fields[0]) - 1, int(fields[1]) - 1})
            except ValueError:
                continue
    if aromatic_indices:
        records = [
            AtomRecord(
                **{
                    **record.__dict__,
                    "is_aromatic": record_index in aromatic_indices,
                    "is_hydrophobic": record.is_hydrophobic
                    or record_index in aromatic_indices,
                }
            )
            for record_index, record in enumerate(records)
        ]
    return records


def _parse_mol2(path: Path) -> list[AtomRecord]:
    records: list[AtomRecord] = []
    in_atoms = False
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("@<TRIPOS>ATOM"):
            in_atoms = True
            continue
        if line.startswith("@<TRIPOS>") and in_atoms:
            break
        if not in_atoms:
            continue
        fields = line.split()
        if len(fields) < 6:
            continue
        try:
            index = int(fields[0])
            coordinate = (float(fields[2]), float(fields[3]), float(fields[4]))
        except ValueError:
            continue
        element = _infer_element(fields[5].split(".")[0])
        if element == "H":
            continue
        atom_type = fields[5].lower()
        formal_charge = 0
        if len(fields) >= 9:
            try:
                formal_charge = int(round(float(fields[8])))
            except ValueError:
                formal_charge = 0
        records.append(
            _make_ligand_atom(
                coordinate,
                element,
                index,
                ".ar" in atom_type,
                formal_charge,
            )
        )
    return records


def _make_ligand_atom(
    coordinate: tuple[float, float, float],
    element: str,
    index: int,
    is_aromatic: bool,
    formal_charge: int,
) -> AtomRecord:
    donor = element in {"N", "O", "S"}
    acceptor = element in {"N", "O", "S"} and formal_charge <= 0
    return AtomRecord(
        coordinate=coordinate,
        element=element,
        atom_name=f"LIG{index}",
        is_aromatic=is_aromatic,
        is_hbond_donor=donor,
        is_hbond_acceptor=acceptor,
        is_hydrophobic=element == "C" or is_aromatic,
        formal_charge=formal_charge,
        is_metal=element in _METAL_ELEMENTS,
        is_halogen=element in _HALOGEN_ELEMENTS,
    )
