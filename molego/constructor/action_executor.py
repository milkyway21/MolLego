"""RDKit-backed execution of validated MoLego molecular actions."""

from __future__ import annotations

from dataclasses import replace

from rdkit import Chem
from rdkit.Chem import AllChem

from ..core.fragment_token import ChemicalAction
from ..design.protocol import (
    ActionObservation,
    BranchStatus,
    BuildStatus,
    DesignState,
    GraphOperation,
    MolecularAction,
    MoleculeSnapshot,
)


class ActionExecutionError(ValueError):
    """Expected action error safe to expose as structured feedback."""


class InvalidStructureError(ActionExecutionError):
    """The requested edit produced a molecule RDKit cannot sanitize."""


_BOND_TYPES = {
    1: Chem.BondType.SINGLE,
    2: Chem.BondType.DOUBLE,
    3: Chem.BondType.TRIPLE,
    4: Chem.BondType.AROMATIC,
}


def _mol_from_snapshot(snapshot: MoleculeSnapshot) -> Chem.Mol:
    smiles = snapshot.atom_mapped_smiles or snapshot.canonical_smiles
    if not smiles:
        raise ActionExecutionError("parent molecule is empty")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise InvalidStructureError("parent molecule cannot be parsed")
    if snapshot.atom_mapped_smiles:
        # Removing atom maps through a non-canonical SMILES round trip keeps
        # snapshot atom order while restoring ordinary implicit-H semantics.
        # Clearing explicit H counts directly would incorrectly turn aromatic
        # [nH] atoms into pyridine-like [n] atoms.
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
        unmapped_smiles = Chem.MolToSmiles(
            mol, canonical=False, isomericSmiles=True
        )
        mol = Chem.MolFromSmiles(unmapped_smiles)
        if mol is None:
            raise InvalidStructureError("parent atom mapping cannot be removed")
    try:
        Chem.SanitizeMol(mol)
    except Exception as exc:
        raise InvalidStructureError("parent molecule cannot be sanitized") from exc
    if mol.GetNumAtoms() != len(snapshot.atom_numbers):
        raise InvalidStructureError("parent molecule atom mapping is inconsistent")
    return mol


def _prepare_fragment(smiles: str, requested_atom: int) -> tuple[Chem.Mol, int]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ActionExecutionError("fragment_smiles cannot be parsed")

    dummy_atoms = [atom for atom in mol.GetAtoms() if atom.GetAtomicNum() == 0]
    if dummy_atoms:
        dummy = dummy_atoms[0]
        neighbors = list(dummy.GetNeighbors())
        if len(neighbors) != 1:
            raise ActionExecutionError("fragment dummy atom must have one neighbor")
        attachment_old = neighbors[0].GetIdx()
        rw = Chem.RWMol(mol)
        dummy_indices = sorted(
            (atom.GetIdx() for atom in dummy_atoms), reverse=True
        )
        for index in dummy_indices:
            rw.RemoveAtom(index)
        mol = rw.GetMol()
        attachment = attachment_old - sum(
            index < attachment_old for index in dummy_indices
        )
    else:
        attachment = requested_atom

    if attachment < 0 or attachment >= mol.GetNumAtoms():
        raise ActionExecutionError("fragment_atom index is out of range")
    try:
        Chem.SanitizeMol(mol)
    except Exception as exc:
        raise InvalidStructureError("fragment cannot be sanitized") from exc
    return mol, attachment


def _sanitize(mol: Chem.Mol) -> Chem.Mol:
    try:
        Chem.SanitizeMol(mol)
    except Exception as exc:
        raise InvalidStructureError("edited molecule cannot be sanitized") from exc
    return mol


def _embed_heavy_atoms(mol: Chem.Mol) -> tuple[tuple[float, float, float], ...]:
    work = Chem.AddHs(Chem.Mol(mol))
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    status = AllChem.EmbedMolecule(work, params)
    if status != 0:
        return ()
    try:
        AllChem.UFFOptimizeMolecule(work, maxIters=200)
    except Exception:
        # Coordinates remain usable as an unoptimized construction proposal.
        pass
    work = Chem.RemoveHs(work)
    conformer = work.GetConformer()
    return tuple(
        (
            float(conformer.GetAtomPosition(index).x),
            float(conformer.GetAtomPosition(index).y),
            float(conformer.GetAtomPosition(index).z),
        )
        for index in range(work.GetNumAtoms())
    )


def snapshot_from_mol(
    mol: Chem.Mol,
    properties: dict[str, float] | None = None,
) -> MoleculeSnapshot:
    """Create a stable, atom-index-preserving protocol snapshot."""
    mol = _sanitize(Chem.Mol(mol))
    canonical_smiles = Chem.MolToSmiles(mol, canonical=True)
    mapped = Chem.Mol(mol)
    for index, atom in enumerate(mapped.GetAtoms()):
        atom.SetAtomMapNum(index + 1)
    atom_mapped_smiles = Chem.MolToSmiles(mapped, canonical=False)
    bonds = []
    for bond in mol.GetBonds():
        order = 4 if bond.GetIsAromatic() else int(bond.GetBondTypeAsDouble())
        bonds.append((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), order))
    attachment_atoms = tuple(
        atom.GetIdx()
        for atom in mol.GetAtoms()
        if atom.GetAtomicNum() > 0 and atom.GetNumImplicitHs() > 0
    )
    return MoleculeSnapshot(
        canonical_smiles=canonical_smiles,
        atom_mapped_smiles=atom_mapped_smiles,
        atom_numbers=tuple(atom.GetAtomicNum() for atom in mol.GetAtoms()),
        bonds=tuple(bonds),
        coordinates=_embed_heavy_atoms(mol),
        attachment_atoms=attachment_atoms,
        properties=dict(properties or {}),
    )


def _merge_with_shared_atoms(
    parent: Chem.Mol,
    fragment: Chem.Mol,
    shared: dict[int, int],
) -> Chem.Mol:
    rw = Chem.RWMol(parent)
    mapping = dict(shared)
    for atom in fragment.GetAtoms():
        source = atom.GetIdx()
        if source not in mapping:
            mapping[source] = rw.AddAtom(Chem.Atom(atom))
    for bond in fragment.GetBonds():
        begin = mapping[bond.GetBeginAtomIdx()]
        end = mapping[bond.GetEndAtomIdx()]
        if begin == end or rw.GetBondBetweenAtoms(begin, end) is not None:
            continue
        rw.AddBond(begin, end, bond.GetBondType())
        added = rw.GetBondBetweenAtoms(begin, end)
        if added is not None:
            added.SetIsAromatic(bond.GetIsAromatic())
    return _sanitize(rw.GetMol())


class MolecularActionExecutor:
    """Execute one action without mutating its parent branch state."""

    def execute(
        self,
        parent_state: DesignState,
        action: MolecularAction,
        child_branch_id: str,
    ) -> ActionObservation:
        if action.branch_id != parent_state.branch_id:
            return self._failure(
                action, BuildStatus.INVALID_ACTION,
                "action branch_id does not match parent state",
            )

        if action.operation == GraphOperation.TERMINATE:
            child = replace(
                parent_state,
                branch_id=child_branch_id,
                parent_branch_id=parent_state.branch_id,
                step=parent_state.step + 1,
                status=BranchStatus.TERMINATED,
                history_summary=parent_state.history_summary
                + (f"{action.chemical_action.value}:{action.proposal_id}",),
                metadata=self._updated_metadata(parent_state, action),
            )
            return ActionObservation(
                proposal_id=action.proposal_id,
                parent_branch_id=parent_state.branch_id,
                child_branch_id=child_branch_id,
                build_status=BuildStatus.TERMINATED,
                child_state=child,
            )

        try:
            mol = self._execute_graph_edit(parent_state.molecule, action)
            child = DesignState(
                branch_id=child_branch_id,
                parent_branch_id=parent_state.branch_id,
                step=parent_state.step + 1,
                status=BranchStatus.ACTIVE,
                molecule=snapshot_from_mol(mol),
                pocket=parent_state.pocket,
                history_summary=parent_state.history_summary
                + (f"{action.chemical_action.value}:{action.proposal_id}",),
                metadata=self._updated_metadata(parent_state, action),
            )
            return ActionObservation(
                proposal_id=action.proposal_id,
                parent_branch_id=parent_state.branch_id,
                child_branch_id=child_branch_id,
                build_status=BuildStatus.SUCCESS,
                child_state=child,
            )
        except InvalidStructureError as exc:
            return self._failure(action, BuildStatus.INVALID_STRUCTURE, str(exc))
        except ActionExecutionError as exc:
            return self._failure(action, BuildStatus.INVALID_ACTION, str(exc))
        except Exception:
            return self._failure(
                action, BuildStatus.EXECUTION_ERROR, "action execution failed"
            )

    def _execute_graph_edit(
        self,
        snapshot: MoleculeSnapshot,
        action: MolecularAction,
    ) -> Chem.Mol:
        if action.operation == GraphOperation.ATTACH_FRAGMENT:
            fragment, fragment_atom = _prepare_fragment(
                action.fragment_smiles or "", action.fragment_atom
            )
            if snapshot.is_empty:
                return fragment
            parent = _mol_from_snapshot(snapshot)
            if action.parent_atom is None:
                raise ActionExecutionError(
                    "parent_atom is required for a non-empty molecule"
                )
            self._check_atom(parent, action.parent_atom, "parent_atom")
            combo = Chem.CombineMols(parent, fragment)
            rw = Chem.RWMol(combo)
            rw.AddBond(
                action.parent_atom,
                parent.GetNumAtoms() + fragment_atom,
                _BOND_TYPES[action.bond_type],
            )
            return _sanitize(rw.GetMol())

        parent = _mol_from_snapshot(snapshot)
        if action.operation == GraphOperation.CLOSE_RING:
            assert action.parent_atom is not None and action.secondary_atom is not None
            self._check_atom(parent, action.parent_atom, "parent_atom")
            self._check_atom(parent, action.secondary_atom, "secondary_atom")
            if parent.GetBondBetweenAtoms(action.parent_atom, action.secondary_atom):
                raise ActionExecutionError("ring closure bond already exists")
            rw = Chem.RWMol(parent)
            rw.AddBond(
                action.parent_atom,
                action.secondary_atom,
                _BOND_TYPES[action.bond_type],
            )
            return _sanitize(rw.GetMol())

        if action.operation == GraphOperation.REPLACE_ATOM:
            assert action.parent_atom is not None
            self._check_atom(parent, action.parent_atom, "parent_atom")
            assert action.replacement_atomic_num is not None
            if not 1 <= action.replacement_atomic_num <= 118:
                raise ActionExecutionError("replacement_atomic_num is out of range")
            rw = Chem.RWMol(parent)
            rw.ReplaceAtom(
                action.parent_atom, Chem.Atom(action.replacement_atomic_num)
            )
            return _sanitize(rw.GetMol())

        if action.operation == GraphOperation.FUSE_RING:
            target_a, target_b = action.target_ring_atoms
            self._check_atom(parent, target_a, "target_ring_atoms")
            self._check_atom(parent, target_b, "target_ring_atoms")
            if parent.GetBondBetweenAtoms(target_a, target_b) is None:
                raise ActionExecutionError("target_ring_atoms must share a bond")
            if action.fragment_ring_atoms:
                fragment = Chem.MolFromSmiles(action.fragment_smiles or "")
                if fragment is None:
                    raise ActionExecutionError("fragment_smiles cannot be parsed")
                anchor, neighbor = action.fragment_ring_atoms
                self._check_atom(fragment, anchor, "fragment_ring_atoms")
                self._check_atom(fragment, neighbor, "fragment_ring_atoms")
                if fragment.GetBondBetweenAtoms(anchor, neighbor) is None:
                    raise ActionExecutionError("fragment_ring_atoms must share a bond")
            else:
                fragment, anchor = _prepare_fragment(
                    action.fragment_smiles or "", action.fragment_atom
                )
                neighbors = [
                    atom.GetIdx()
                    for atom in fragment.GetAtomWithIdx(anchor).GetNeighbors()
                ]
                if not neighbors:
                    raise ActionExecutionError("fusion fragment anchor has no neighbor")
                neighbor = neighbors[0]
            return _merge_with_shared_atoms(
                parent, fragment, {anchor: target_a, neighbor: target_b}
            )

        if action.operation == GraphOperation.SPIRO_CONNECT:
            assert action.parent_atom is not None
            self._check_atom(parent, action.parent_atom, "parent_atom")
            fragment, anchor = _prepare_fragment(
                action.fragment_smiles or "", action.fragment_atom
            )
            return _merge_with_shared_atoms(
                parent, fragment, {anchor: action.parent_atom}
            )

        raise ActionExecutionError(f"unsupported graph operation: {action.operation}")

    @staticmethod
    def _check_atom(mol: Chem.Mol, index: int, field: str) -> None:
        if index < 0 or index >= mol.GetNumAtoms():
            raise ActionExecutionError(f"{field} index is out of range")

    @staticmethod
    def _failure(
        action: MolecularAction,
        status: BuildStatus,
        message: str,
    ) -> ActionObservation:
        return ActionObservation(
            proposal_id=action.proposal_id,
            parent_branch_id=action.branch_id,
            child_branch_id=None,
            build_status=status,
            child_state=None,
            errors=(message,),
        )

    @staticmethod
    def _updated_metadata(
        parent_state: DesignState,
        action: MolecularAction,
    ) -> dict:
        metadata = dict(parent_state.metadata)
        sequence = list(metadata.get("seq_tokens", [0]))
        if action.fragment_id is not None:
            try:
                sequence.append(int(action.fragment_id))
            except (TypeError, ValueError):
                pass
        metadata["seq_tokens"] = sequence
        metadata["prev_action_id"] = list(ChemicalAction).index(
            action.chemical_action
        )
        architect_step = action.metadata.get("architect_step")
        if isinstance(architect_step, dict) and set(architect_step) == {
            "operation", "chemical_action", "fragment_id"
        }:
            try:
                operation = GraphOperation(architect_step["operation"])
                chemical_action = ChemicalAction(
                    architect_step["chemical_action"]
                )
                fragment_id = architect_step["fragment_id"]
                normalized_fragment_id = (
                    None if fragment_id is None else int(fragment_id)
                )
                action_fragment_id = (
                    None if action.fragment_id is None else int(action.fragment_id)
                )
            except (TypeError, ValueError):
                pass
            else:
                if (
                    operation == action.operation
                    and chemical_action == action.chemical_action
                    and normalized_fragment_id == action_fragment_id
                ):
                    history = list(metadata.get("architect_history", []))
                    history.append({
                        "operation": operation.value,
                        "chemical_action": chemical_action.value,
                        "fragment_id": normalized_fragment_id,
                    })
                    metadata["architect_history"] = history
        return metadata
