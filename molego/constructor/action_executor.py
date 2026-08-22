"""RDKit-backed execution of validated MoLego molecular actions."""

from __future__ import annotations

from dataclasses import replace
import math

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
from .constraint_engine import BondGeometryValidator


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
        atom_maps = [atom.GetAtomMapNum() for atom in mol.GetAtoms()]
        expected_maps = list(range(1, mol.GetNumAtoms() + 1))
        if sorted(atom_maps) != expected_maps:
            raise InvalidStructureError(
                "parent atom mapping is not a complete 1-based permutation"
            )
        # SMILES branch traversal is not the snapshot atom order. Restore the
        # explicit 1-based atom-map order before pairing the graph with the
        # snapshot coordinates retained by AllAI Stage3.
        mol = Chem.RenumberAtoms(
            mol,
            sorted(range(mol.GetNumAtoms()), key=lambda index: atom_maps[index]),
        )
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
            is_aromatic_nh = (
                atom.GetIsAromatic()
                and atom.GetAtomicNum() == 7
                and atom.GetNumExplicitHs() > 0
            )
            if not is_aromatic_nh:
                atom.SetNumExplicitHs(0)
                atom.SetNoImplicit(False)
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


def _cross(
    left: tuple[float, float, float], right: tuple[float, float, float]
) -> tuple[float, float, float]:
    return (
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    )


def _dot(
    left: tuple[float, float, float], right: tuple[float, float, float]
) -> float:
    return sum(left[index] * right[index] for index in range(3))


def _unit(vector: tuple[float, float, float]) -> tuple[float, float, float]:
    norm = math.sqrt(_dot(vector, vector))
    if norm <= 1.0e-12:
        raise ValueError("cannot normalize a zero vector")
    return tuple(value / norm for value in vector)


def _rotate_axis_angle(
    vector: tuple[float, float, float],
    axis: tuple[float, float, float],
    cosine: float,
    sine: float,
) -> tuple[float, float, float]:
    cross = _cross(axis, vector)
    projection = _dot(axis, vector)
    return tuple(
        vector[index] * cosine
        + cross[index] * sine
        + axis[index] * projection * (1.0 - cosine)
        for index in range(3)
    )


def _rotate_from_to(
    vector: tuple[float, float, float],
    source: tuple[float, float, float],
    target: tuple[float, float, float],
) -> tuple[float, float, float]:
    source_unit = _unit(source)
    target_unit = _unit(target)
    cosine = max(-1.0, min(1.0, _dot(source_unit, target_unit)))
    cross = _cross(source_unit, target_unit)
    sine = math.sqrt(_dot(cross, cross))
    if sine > 1.0e-10:
        axis = tuple(value / sine for value in cross)
        return _rotate_axis_angle(vector, axis, cosine, sine)
    if cosine > 0.0:
        return vector
    trial = (1.0, 0.0, 0.0)
    if abs(source_unit[0]) > 0.9:
        trial = (0.0, 1.0, 0.0)
    axis = _unit(_cross(source_unit, trial))
    return _rotate_axis_angle(vector, axis, -1.0, 0.0)


def _orient_coordinates(
    coords: list[tuple[float, float, float]],
    *,
    anchor: int,
    movable: tuple[int, ...],
    direction: tuple[float, float, float],
    dihedral_deg: float | None,
) -> None:
    orientation_atom = next((index for index in movable if index != anchor), None)
    if orientation_atom is None:
        return
    origin = coords[anchor]
    source = tuple(
        coords[orientation_atom][axis] - origin[axis] for axis in range(3)
    )
    if math.sqrt(_dot(source, source)) <= 1.0e-10:
        return
    target = _unit(direction)
    angle = math.radians(float(dihedral_deg or 0.0))
    for index in movable:
        if index == anchor:
            continue
        relative = tuple(coords[index][axis] - origin[axis] for axis in range(3))
        rotated = _rotate_from_to(relative, source, target)
        if abs(angle) > 1.0e-12:
            rotated = _rotate_axis_angle(
                rotated, target, math.cos(angle), math.sin(angle)
            )
        coords[index] = tuple(origin[axis] + rotated[axis] for axis in range(3))


def snapshot_from_mol(
    mol: Chem.Mol,
    properties: dict[str, float] | None = None,
    coordinates: tuple[tuple[float, float, float], ...] | None = None,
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
        coordinates=(
            coordinates
            if coordinates is not None and len(coordinates) == mol.GetNumAtoms()
            else _embed_heavy_atoms(mol)
        ),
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
            coordinates = self._coordinates_after_edit(
                parent_state.molecule, action, mol
            )
            child = DesignState(
                branch_id=child_branch_id,
                parent_branch_id=parent_state.branch_id,
                step=parent_state.step + 1,
                status=BranchStatus.ACTIVE,
                molecule=snapshot_from_mol(mol, coordinates=coordinates),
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
    def _coordinates_after_edit(
        parent: MoleculeSnapshot,
        action: MolecularAction,
        edited: Chem.Mol,
    ) -> tuple[tuple[float, float, float], ...]:
        """Preserve parent coordinates and place only newly created atoms."""

        embedded = _embed_heavy_atoms(edited)
        if not embedded:
            return ()
        coords = [tuple(value) for value in embedded]
        hint = action.placement_hint
        if hint is None:
            # Preserve the established learned-planner behavior. Coordinate
            # preservation is activated by the schema-1.3 AllAI placement
            # contract, whose responses always require a placement hint.
            return tuple(coords)
        parent_count = len(parent.atom_numbers)
        has_parent_coordinates = (
            parent_count > 0 and len(parent.coordinates) == parent_count
        )
        if has_parent_coordinates:
            coords[:parent_count] = list(parent.coordinates)

        target = tuple(float(value) for value in hint.target_xyz)

        if parent_count == 0:
            if action.operation == GraphOperation.ATTACH_FRAGMENT:
                _, anchor = _prepare_fragment(
                    action.fragment_smiles or "", action.fragment_atom
                )
            else:
                anchor = min(max(action.fragment_atom, 0), len(coords) - 1)
            _orient_coordinates(
                coords,
                anchor=anchor,
                movable=tuple(range(len(coords))),
                direction=hint.direction,
                dihedral_deg=hint.dihedral_deg,
            )
            centroid = tuple(
                sum(coord[axis] for coord in coords) / len(coords)
                for axis in range(3)
            )
            delta = tuple(target[axis] - centroid[axis] for axis in range(3))
            coords = [
                tuple(coord[axis] + delta[axis] for axis in range(3))
                for coord in coords
            ]
            return tuple(coords)

        if len(coords) <= parent_count:
            return tuple(coords)
        if action.operation == GraphOperation.ATTACH_FRAGMENT:
            _, fragment_anchor = _prepare_fragment(
                action.fragment_smiles or "", action.fragment_atom
            )
            anchor = parent_count + fragment_anchor
            if action.parent_atom is None:
                return tuple(coords)
            parent_anchor = tuple(coords[action.parent_atom])
            toward_target = tuple(
                target[axis] - parent_anchor[axis] for axis in range(3)
            )
            if math.sqrt(_dot(toward_target, toward_target)) <= 1.0e-8:
                toward_target = tuple(float(value) for value in hint.direction)
            direction_to_target = _unit(toward_target)
            parent_atomic_num = edited.GetAtomWithIdx(
                action.parent_atom
            ).GetAtomicNum()
            fragment_atomic_num = edited.GetAtomWithIdx(anchor).GetAtomicNum()
            _, _, ideal_bond_length = (
                BondGeometryValidator.get_expected_bond_length(
                    parent_atomic_num,
                    fragment_atomic_num,
                    action.bond_type,
                )
            )
            target = tuple(
                parent_anchor[axis]
                + direction_to_target[axis] * ideal_bond_length
                for axis in range(3)
            )
        else:
            anchor = parent_count
        source = coords[anchor]
        delta = tuple(target[axis] - source[axis] for axis in range(3))
        for index in range(parent_count, len(coords)):
            coord = coords[index]
            coords[index] = tuple(
                coord[axis] + delta[axis] for axis in range(3)
            )
        coords[anchor] = target
        _orient_coordinates(
            coords,
            anchor=anchor,
            movable=tuple(range(parent_count, len(coords))),
            direction=hint.direction,
            dihedral_deg=hint.dihedral_deg,
        )
        return tuple(coords)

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
