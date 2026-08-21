"""RDKit-backed molecular action execution tests."""

from __future__ import annotations

import pytest
from rdkit import Chem

from molego.constructor.action_executor import (
    MolecularActionExecutor,
    snapshot_from_mol,
)
from molego.core.fragment_token import ChemicalAction
from molego.design.protocol import (
    BranchStatus,
    BuildStatus,
    DesignState,
    GraphOperation,
    MolecularAction,
    MoleculeSnapshot,
    PlacementHint,
    PlacementMode,
    PocketContext,
)


def _snapshot(smiles: str | None) -> MoleculeSnapshot:
    if smiles is None:
        return MoleculeSnapshot()
    mol = Chem.MolFromSmiles(smiles)
    return MoleculeSnapshot(
        canonical_smiles=Chem.MolToSmiles(mol),
        atom_numbers=tuple(atom.GetAtomicNum() for atom in mol.GetAtoms()),
        bonds=tuple(
            (
                bond.GetBeginAtomIdx(),
                bond.GetEndAtomIdx(),
                int(bond.GetBondTypeAsDouble())
                if not bond.GetIsAromatic() else 4,
            )
            for bond in mol.GetBonds()
        ),
    )


def _state(smiles: str | None = None) -> DesignState:
    return DesignState(
        branch_id="B00",
        step=0,
        molecule=_snapshot(smiles),
        pocket=PocketContext(pocket_id="P001"),
    )


def _assert_single_valid_molecule(smiles: str) -> None:
    assert "." not in smiles
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    Chem.SanitizeMol(mol)


class TestMolecularActionExecutor:
    def test_first_fragment_places_scaffold(self):
        action = MolecularAction(
            proposal_id="P00",
            branch_id="B00",
            chemical_action=ChemicalAction.ADD_AROMATIC,
            operation=GraphOperation.ATTACH_FRAGMENT,
            fragment_smiles="c1ccccc1",
        )

        observation = MolecularActionExecutor().execute(
            _state(), action, child_branch_id="B01"
        )

        assert observation.build_status == BuildStatus.SUCCESS
        assert observation.child_state.step == 1
        _assert_single_valid_molecule(
            observation.child_state.molecule.canonical_smiles
        )

    def test_attach_fragment_creates_real_bond_without_mutating_parent(self):
        parent = _state("CC")
        action = MolecularAction(
            proposal_id="P01",
            branch_id="B00",
            chemical_action=ChemicalAction.ADD_DONOR,
            operation=GraphOperation.ATTACH_FRAGMENT,
            parent_atom=1,
            fragment_smiles="N",
            fragment_atom=0,
        )

        observation = MolecularActionExecutor().execute(
            parent, action, child_branch_id="B01"
        )

        assert parent.molecule.canonical_smiles == "CC"
        assert observation.child_state.molecule.canonical_smiles == "CCN"
        assert len(observation.child_state.molecule.bonds) == 2

    def test_atom_mapping_does_not_erase_unedited_aromatic_nh(self):
        parent = DesignState(
            branch_id="B00",
            step=0,
            molecule=snapshot_from_mol(Chem.MolFromSmiles("c1cc[nH]c1")),
            pocket=PocketContext(pocket_id="P001"),
        )
        action = MolecularAction(
            proposal_id="P_NH",
            branch_id="B00",
            chemical_action=ChemicalAction.ADD_HYDROPHOBIC,
            operation=GraphOperation.ATTACH_FRAGMENT,
            parent_atom=0,
            fragment_smiles="C",
        )

        observation = MolecularActionExecutor().execute(
            parent, action, child_branch_id="B01"
        )

        assert observation.build_status == BuildStatus.SUCCESS
        product = Chem.MolFromSmiles(
            observation.child_state.molecule.canonical_smiles
        )
        aromatic_nitrogens = [
            atom for atom in product.GetAtoms()
            if atom.GetAtomicNum() == 7 and atom.GetIsAromatic()
        ]
        assert len(aromatic_nitrogens) == 1
        assert aromatic_nitrogens[0].GetTotalNumHs() == 1

    def test_invalid_parent_index_returns_structured_failure(self):
        action = MolecularAction(
            proposal_id="P02",
            branch_id="B00",
            chemical_action=ChemicalAction.ADD_DONOR,
            operation=GraphOperation.ATTACH_FRAGMENT,
            parent_atom=99,
            fragment_smiles="N",
        )

        observation = MolecularActionExecutor().execute(
            _state("CC"), action, child_branch_id="B01"
        )

        assert observation.build_status == BuildStatus.INVALID_ACTION
        assert observation.child_state is None
        assert observation.errors

    def test_close_ring(self):
        action = MolecularAction(
            proposal_id="P03",
            branch_id="B00",
            chemical_action=ChemicalAction.CLOSE_RING,
            operation=GraphOperation.CLOSE_RING,
            parent_atom=0,
            secondary_atom=3,
        )

        observation = MolecularActionExecutor().execute(
            _state("CCCC"), action, child_branch_id="B01"
        )

        assert observation.build_status == BuildStatus.SUCCESS
        mol = Chem.MolFromSmiles(observation.child_state.molecule.canonical_smiles)
        assert mol.GetRingInfo().NumRings() == 1

    def test_replace_atom(self):
        action = MolecularAction(
            proposal_id="P04",
            branch_id="B00",
            chemical_action=ChemicalAction.REPLACE_ATOM,
            operation=GraphOperation.REPLACE_ATOM,
            parent_atom=1,
            replacement_atomic_num=7,
        )

        observation = MolecularActionExecutor().execute(
            _state("CC"), action, child_branch_id="B01"
        )

        assert observation.build_status == BuildStatus.SUCCESS
        assert observation.child_state.molecule.canonical_smiles == "CN"

    def test_fuse_ring_shares_two_atoms(self):
        action = MolecularAction(
            proposal_id="P05",
            branch_id="B00",
            chemical_action=ChemicalAction.FUSE_RING,
            operation=GraphOperation.FUSE_RING,
            fragment_smiles="C1CCC1",
            target_ring_atoms=(0, 1),
            fragment_ring_atoms=(2, 3),
        )

        observation = MolecularActionExecutor().execute(
            _state("C1CCC1"), action, child_branch_id="B01"
        )

        assert observation.build_status == BuildStatus.SUCCESS
        mol = Chem.MolFromSmiles(observation.child_state.molecule.canonical_smiles)
        assert mol.GetRingInfo().NumRings() == 2

    def test_legacy_fusion_uses_fragment_atom_neighbor_fallback(self):
        action = MolecularAction(
            proposal_id="P05_OLD",
            branch_id="B00",
            chemical_action=ChemicalAction.FUSE_RING,
            operation=GraphOperation.FUSE_RING,
            fragment_smiles="C1CCC1",
            fragment_atom=0,
            target_ring_atoms=(0, 1),
            schema_version="1.0",
        )

        observation = MolecularActionExecutor().execute(
            _state("C1CCC1"), action, child_branch_id="B01"
        )

        assert observation.build_status == BuildStatus.SUCCESS

    def test_spiro_connect_shares_one_atom(self):
        action = MolecularAction(
            proposal_id="P06",
            branch_id="B00",
            chemical_action=ChemicalAction.SPIRO_CONNECT,
            operation=GraphOperation.SPIRO_CONNECT,
            parent_atom=0,
            fragment_smiles="C1CCC1",
            fragment_atom=0,
        )

        observation = MolecularActionExecutor().execute(
            _state("C1CCC1"), action, child_branch_id="B01"
        )

        assert observation.build_status == BuildStatus.SUCCESS
        mol = Chem.MolFromSmiles(observation.child_state.molecule.canonical_smiles)
        rings = mol.GetRingInfo().AtomRings()
        assert len(rings) == 2
        assert len(set(rings[0]).intersection(rings[1])) == 1

    def test_terminate_returns_terminal_child_without_graph_edit(self):
        action = MolecularAction(
            proposal_id="P07",
            branch_id="B00",
            chemical_action=ChemicalAction.TERMINATE,
            operation=GraphOperation.TERMINATE,
        )

        observation = MolecularActionExecutor().execute(
            _state("CC"), action, child_branch_id="B01"
        )

        assert observation.build_status == BuildStatus.TERMINATED
        assert observation.child_state.status == BranchStatus.TERMINATED
        assert observation.child_state.molecule.canonical_smiles == "CC"

    def test_allai_attach_preserves_parent_coordinates_and_places_new_atom(self):
        parent = _state("CC")
        parent = DesignState(
            branch_id=parent.branch_id,
            step=parent.step,
            molecule=MoleculeSnapshot(
                canonical_smiles="CC",
                atom_numbers=(6, 6),
                bonds=((0, 1, 1),),
                coordinates=((0.0, 0.0, 0.0), (1.5, 0.0, 0.0)),
            ),
            pocket=parent.pocket,
            schema_version="1.3",
        )
        action = MolecularAction(
            proposal_id="P08",
            branch_id="B00",
            chemical_action=ChemicalAction.ADD_HYDROPHOBIC,
            operation=GraphOperation.ATTACH_FRAGMENT,
            parent_atom=1,
            fragment_smiles="C",
            placement_mode=PlacementMode.HOTSPOT_ALIGNED,
            placement_hint=PlacementHint(
                target_residue_ids=("A:LEU1",),
                target_xyz=(3.0, 0.0, 0.0),
                direction=(1.0, 0.0, 0.0),
            ),
        )

        observation = MolecularActionExecutor().execute(
            parent, action, child_branch_id="B01"
        )

        assert observation.build_status == BuildStatus.SUCCESS
        coords = observation.child_state.molecule.coordinates
        assert coords[:2] == parent.molecule.coordinates
        assert coords[2] == (3.0, 0.0, 0.0)

    def test_allai_first_fragment_is_translated_to_requested_target(self):
        action = MolecularAction(
            proposal_id="P09",
            branch_id="B00",
            chemical_action=ChemicalAction.ADD_HYDROPHOBIC,
            operation=GraphOperation.ATTACH_FRAGMENT,
            fragment_smiles="C",
            placement_mode=PlacementMode.HOTSPOT_ALIGNED,
            placement_hint=PlacementHint(
                target_residue_ids=("A:LEU1",),
                target_xyz=(4.0, 5.0, 6.0),
                direction=(1.0, 0.0, 0.0),
            ),
        )

        observation = MolecularActionExecutor().execute(
            _state(None), action, child_branch_id="B01"
        )

        assert observation.child_state.molecule.coordinates == ((4.0, 5.0, 6.0),)

    def test_allai_first_fragment_orientation_uses_requested_direction(self):
        action = MolecularAction(
            proposal_id="P10",
            branch_id="B00",
            chemical_action=ChemicalAction.ADD_HYDROPHOBIC,
            operation=GraphOperation.ATTACH_FRAGMENT,
            fragment_smiles="CC",
            placement_mode=PlacementMode.HOTSPOT_ALIGNED,
            placement_hint=PlacementHint(
                target_residue_ids=("A:LEU1",),
                target_xyz=(4.0, 5.0, 6.0),
                direction=(0.0, 1.0, 0.0),
            ),
        )

        observation = MolecularActionExecutor().execute(
            _state(None), action, child_branch_id="B01"
        )

        first, second = observation.child_state.molecule.coordinates
        assert first == (4.0, 5.0, 6.0)
        assert second[0] == pytest.approx(first[0], abs=1.0e-6)
        assert second[1] > first[1]
        assert second[2] == pytest.approx(first[2], abs=1.0e-6)
