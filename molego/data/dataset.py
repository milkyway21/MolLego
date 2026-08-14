"""Deterministic RDKit pseudo-trajectories for Stage-2 supervision."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from rdkit import Chem

from ..core.fragment_token import ChemicalAction


@dataclass(frozen=True)
class PseudoBond:
    existing_atom: int
    bond_type: str


@dataclass(frozen=True)
class PseudoGrowthStep:
    """One atom-growth label; this is not a claimed synthesis operation."""

    atomic_num: int
    formal_charge: int
    isotope: int
    explicit_hydrogens: int
    is_aromatic: bool
    bonds_to_existing: tuple[PseudoBond, ...]
    chemical_action: ChemicalAction


@dataclass(frozen=True)
class PseudoTrajectory:
    canonical_smiles: str
    steps: tuple[PseudoGrowthStep, ...]
    label_source: str = "rdkit_deterministic_pseudo"
    is_synthetic_route: bool = False
    schema_version: str = "1.0"


_BOND_TYPES = {
    "SINGLE": Chem.BondType.SINGLE,
    "DOUBLE": Chem.BondType.DOUBLE,
    "TRIPLE": Chem.BondType.TRIPLE,
    "AROMATIC": Chem.BondType.AROMATIC,
}


class PseudoTrajectoryBuilder:
    """Create deterministic, replayable graph-growth labels with RDKit.

    The labels are derived from final molecular graphs and are not claimed to be
    retrosynthetic or experimentally feasible routes. Stereo molecules are
    rejected until stereo-aware replay is implemented.
    """

    def build(self, smiles: str) -> PseudoTrajectory:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError("invalid SMILES")
        if len(Chem.GetMolFrags(mol)) != 1:
            raise ValueError("pseudo trajectory requires a single connected molecule")
        if any(atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for atom in mol.GetAtoms()) or any(
            bond.GetStereo() != Chem.BondStereo.STEREONONE for bond in mol.GetBonds()
        ):
            raise ValueError("stereochemistry is not supported by pseudo replay")
        if mol.GetNumAtoms() == 0:
            raise ValueError("molecule must contain at least one atom")

        canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=True))
        root = min(range(mol.GetNumAtoms()), key=lambda index: (ranks[index], index))
        order: list[int] = []
        queued = {root}
        queue = deque([root])
        while queue:
            atom_index = queue.popleft()
            order.append(atom_index)
            neighbors = sorted(
                (atom.GetIdx() for atom in mol.GetAtomWithIdx(atom_index).GetNeighbors()),
                key=lambda index: (ranks[index], index),
            )
            for neighbor in neighbors:
                if neighbor not in queued:
                    queued.add(neighbor)
                    queue.append(neighbor)

        output_index: dict[int, int] = {}
        steps: list[PseudoGrowthStep] = []
        for original_index in order:
            atom = mol.GetAtomWithIdx(original_index)
            bonds = []
            for neighbor in atom.GetNeighbors():
                neighbor_index = neighbor.GetIdx()
                if neighbor_index not in output_index:
                    continue
                bond = mol.GetBondBetweenAtoms(original_index, neighbor_index)
                bond_name = str(bond.GetBondType())
                if bond_name not in _BOND_TYPES:
                    raise ValueError(f"unsupported bond type in pseudo trajectory: {bond_name}")
                bonds.append(PseudoBond(output_index[neighbor_index], bond_name))
            bonds.sort(key=lambda item: item.existing_atom)
            steps.append(PseudoGrowthStep(
                atomic_num=atom.GetAtomicNum(),
                formal_charge=atom.GetFormalCharge(),
                isotope=atom.GetIsotope(),
                explicit_hydrogens=atom.GetNumExplicitHs(),
                is_aromatic=atom.GetIsAromatic(),
                bonds_to_existing=tuple(bonds),
                chemical_action=self._infer_action(atom, bonds, bool(steps)),
            ))
            output_index[original_index] = len(steps) - 1

        trajectory = PseudoTrajectory(canonical_smiles=canonical, steps=tuple(steps))
        if self.replay(trajectory) != canonical:
            raise ValueError("RDKit pseudo trajectory failed exact canonical replay")
        return trajectory

    @staticmethod
    def _infer_action(atom, bonds, has_scaffold):
        if not has_scaffold:
            return ChemicalAction.BRANCH
        if len(bonds) > 1:
            return ChemicalAction.CLOSE_RING
        if atom.GetIsAromatic():
            return ChemicalAction.ADD_AROMATIC
        if atom.GetAtomicNum() == 7:
            return ChemicalAction.ADD_DONOR
        if atom.GetAtomicNum() in {8, 15, 16}:
            return ChemicalAction.ADD_ACCEPTOR
        if atom.GetAtomicNum() in {9, 17, 35, 53}:
            return ChemicalAction.ADD_HYDROPHOBIC
        return ChemicalAction.EXTEND_LINKER

    @staticmethod
    def replay(trajectory: PseudoTrajectory) -> str:
        editable = Chem.RWMol()
        for output_index, step in enumerate(trajectory.steps):
            atom = Chem.Atom(step.atomic_num)
            atom.SetFormalCharge(step.formal_charge)
            atom.SetIsotope(step.isotope)
            atom.SetNumExplicitHs(step.explicit_hydrogens)
            atom.SetIsAromatic(step.is_aromatic)
            new_index = editable.AddAtom(atom)
            if new_index != output_index:
                raise ValueError("unexpected RDKit atom index during replay")
            for bond in step.bonds_to_existing:
                if bond.existing_atom >= output_index:
                    raise ValueError("pseudo bond must reference an existing atom")
                editable.AddBond(
                    bond.existing_atom, output_index, _BOND_TYPES[bond.bond_type]
                )
        result = editable.GetMol()
        try:
            Chem.SanitizeMol(result)
        except Exception as exc:
            raise ValueError("pseudo trajectory produced an invalid molecule") from exc
        return Chem.MolToSmiles(result, canonical=True, isomericSmiles=True)
