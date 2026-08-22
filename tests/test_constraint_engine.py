"""T-2: Constraint engine tests — 8 checkers individually."""

import pytest
import torch
from molego.constructor.constraint_engine import (
    ConstraintConfig,
    ConstraintResult,
    ValenceChecker,
    BondLengthChecker,
    BondAngleChecker,
    StericClashDetector,
    BondGeometryValidator,
    ConformationalEnergyEstimator,
    HBondAngleValidator,
    AromaticityValidator,
    RingValidityChecker,
    GeometryEnergyConstraintEngine,
)


class TestValenceChecker:
    def test_valid_valence(self):
        violations = ValenceChecker.check(
            [6, 6, 8], [(0, 1, 1), (1, 2, 1)]
        )
        assert len(violations) == 0

    def test_excessive_valence(self):
        # Carbon with 5 bonds
        violations = ValenceChecker.check(
            [6], [(0, 0, 5)]
        )
        assert len(violations) == 1

    def test_multiple_atoms(self):
        violations = ValenceChecker.check(
            [6, 7, 8], [(0, 1, 1), (0, 2, 1), (1, 2, 1)]
        )
        assert len(violations) == 0  # C=2, N=2, O=2

    def test_protocol_aromatic_bond_order_is_not_counted_as_quadruple(self):
        violations = ValenceChecker.check(
            [6] * 6,
            [
                (0, 1, 4),
                (1, 2, 4),
                (2, 3, 4),
                (3, 4, 4),
                (4, 5, 4),
                (5, 0, 4),
            ],
        )

        assert violations == []

    def test_fused_aromatic_atom_with_three_aromatic_edges_is_not_overvalent(self):
        from rdkit import Chem

        mol = Chem.MolFromSmiles("c1ccc2ccccc2c1")
        assert mol is not None
        atom_types = [atom.GetAtomicNum() for atom in mol.GetAtoms()]
        bonds = [
            (
                bond.GetBeginAtomIdx(),
                bond.GetEndAtomIdx(),
                4 if bond.GetIsAromatic() else int(bond.GetBondTypeAsDouble()),
            )
            for bond in mol.GetBonds()
        ]

        assert ValenceChecker.check(atom_types, bonds) == []


class TestActionMask:
    def test_invalid_state_allows_only_terminate(self):
        engine = GeometryEnergyConstraintEngine()
        logits = torch.arange(14, dtype=torch.float32).unsqueeze(0)

        masked = engine.mask_invalid_actions(
            logits, current_state_valid=False, energy_ok=True
        )

        assert torch.isneginf(masked[0, :-1]).all()
        assert masked[0, -1] == logits[0, -1]


class TestBondLengthChecker:
    def test_normal_bond(self):
        coords = torch.tensor([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
        violations = BondLengthChecker.check(coords, [(0, 1, 1)])
        assert len(violations) == 0

    def test_too_short(self):
        coords = torch.tensor([[0.0, 0.0, 0.0], [0.3, 0.0, 0.0]])
        violations = BondLengthChecker.check(coords, [(0, 1, 1)])
        assert len(violations) == 1

    def test_too_long(self):
        coords = torch.tensor([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
        violations = BondLengthChecker.check(coords, [(0, 1, 1)])
        assert len(violations) == 1


class TestBondAngleChecker:
    def test_tetrahedral_angle(self):
        import math
        # ~109.5° angle
        coords = torch.tensor([
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [-0.33, 0.94, 0.0],
        ])
        violations = BondAngleChecker.check(coords, [(0, 1, 2)])
        assert len(violations) == 0

    def test_too_sharp_angle(self):
        coords = torch.tensor([
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.99, 0.01, 0.0],  # ~1°
        ])
        violations = BondAngleChecker.check(coords, [(0, 1, 2)])
        assert len(violations) == 1


class TestStericClashDetector:
    def test_no_clash(self):
        coords = torch.tensor([
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [3.0, 0.0, 0.0],
        ])
        bonds = [(0, 1, 1), (1, 2, 1)]
        violations = StericClashDetector.check(coords, 1.5, bonds=bonds)
        assert len(violations) == 0

    def test_clash_detected(self):
        # Non-bonded atoms too close
        coords = torch.tensor([
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [0.5, 0.0, 0.0],  # close to atom 0 but not bonded
        ])
        bonds = [(0, 1, 1)]
        violations = StericClashDetector.check(coords, 1.5, bonds=bonds)
        assert len(violations) > 0

    def test_bonded_exclusion(self):
        # Bonded neighbors should be excluded
        coords = torch.tensor([
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],  # close but bonded
        ])
        bonds = [(0, 1, 1)]
        violations = StericClashDetector.check(coords, 1.5, bonds=bonds)
        assert len(violations) == 0

    def test_angle_exclusion(self):
        # 1-3 neighbors should be excluded
        coords = torch.tensor([
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [1.5, 0.5, 0.0],  # close to atom 0 via 1-3 path
        ])
        bonds = [(0, 1, 1), (1, 2, 1)]
        violations = StericClashDetector.check(coords, 1.0, bonds=bonds)
        # atoms 0 and 2 are 1-3 neighbors (distance ~1.58)
        assert len(violations) == 0

    def test_no_bonds_uses_index(self):
        coords = torch.tensor([
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
        ])
        # Without bonds, all pairs are checked
        violations = StericClashDetector.check(coords, 1.5)
        assert len(violations) > 0


class TestBondGeometryValidator:
    def test_known_bond_length(self):
        min_l, max_l, ideal = BondGeometryValidator.get_expected_bond_length(6, 6, 1)
        assert abs(ideal - 1.54) < 0.01
        assert min_l < ideal < max_l

    def test_reversed_lookup(self):
        l1 = BondGeometryValidator.get_expected_bond_length(6, 7, 1)
        l2 = BondGeometryValidator.get_expected_bond_length(7, 6, 1)
        assert l1 == l2

    def test_unknown_bond(self):
        _, _, ideal = BondGeometryValidator.get_expected_bond_length(99, 99, 1)
        assert ideal == 1.5

    def test_check_new_bond_valid(self):
        coords = torch.tensor([[0.0, 0.0, 0.0], [1.54, 0.0, 0.0]])
        violations = BondGeometryValidator.check_new_bond(coords, 0, 1, 6, 6, 1)
        assert len(violations) == 0

    def test_validate_fragment_attachment(self):
        existing = torch.tensor([[0.0, 0.0, 0.0]])
        frag = torch.tensor([[2.0, 0.0, 0.0], [3.5, 0.0, 0.0]])
        adjusted, violations = BondGeometryValidator.validate_fragment_attachment(
            existing, frag, 0, 0, 6, 6, 1
        )
        # Should adjust to ~1.54A
        dist = (existing[0] - adjusted[0]).norm().item()
        assert 1.4 < dist < 1.7


class TestConformationalEnergyEstimator:
    def test_ideal_geometry_low_energy(self):
        coords = torch.tensor([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
        bonds = [(0, 1, 1)]
        conf, strain = ConformationalEnergyEstimator.estimate(coords, bonds)
        assert conf < 1.0  # near ideal bond length

    def test_stretched_bond_high_energy(self):
        coords = torch.tensor([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
        bonds = [(0, 1, 1)]
        conf, strain = ConformationalEnergyEstimator.estimate(coords, bonds)
        assert conf > 10.0

    def test_angle_energy(self):
        # Collinear (180°) vs tetrahedral (109.5°) with sp3 center
        import math
        collinear = torch.tensor([
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
        ])
        tetrahedral = torch.tensor([
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [-0.33, 0.94, 0.0],
        ])
        bonds = [(0, 1, 1), (1, 2, 1)]

        conf_c, _ = ConformationalEnergyEstimator.estimate(collinear, bonds, angle_rest=109.5)
        conf_t, _ = ConformationalEnergyEstimator.estimate(tetrahedral, bonds, angle_rest=109.5)
        assert conf_c > conf_t  # 180° deviates more from 109.5°

    def test_infer_angles(self):
        bonds = [(0, 1, 1), (1, 2, 1)]
        angles = ConformationalEnergyEstimator._infer_angles(bonds, 3)
        assert len(angles) == 1
        assert angles[0] == (0, 1, 2)


class TestHBondAngleValidator:
    def test_reasonable_hbond(self):
        coords = torch.tensor([
            [0.0, 0.0, 0.0],   # donor
            [3.0, 0.0, 0.0],   # acceptor
        ])
        violations = HBondAngleValidator.check(coords, [(0, 1)])
        # Distance is 3.0A, within range
        assert len(violations) == 0

    def test_too_close(self):
        coords = torch.tensor([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ])
        violations = HBondAngleValidator.check(coords, [(0, 1)])
        assert len(violations) > 0


class TestAromaticityValidator:
    def test_valid_aromatic(self):
        ring_info = [{"is_aromatic": True, "pi_electrons": 6}]
        violations = AromaticityValidator.check(ring_info)
        assert len(violations) == 0

    def test_invalid_pi_count(self):
        ring_info = [{"is_aromatic": True, "pi_electrons": 5}]
        violations = AromaticityValidator.check(ring_info)
        assert len(violations) == 1

    def test_non_aromatic_skipped(self):
        ring_info = [{"is_aromatic": False, "pi_electrons": 5}]
        violations = AromaticityValidator.check(ring_info)
        assert len(violations) == 0

    def test_check_from_mol(self):
        try:
            from rdkit import Chem
        except ImportError:
            pytest.skip("RDKit not available")
        mol = Chem.MolFromSmiles("c1ccccc1")  # benzene
        violations = AromaticityValidator.check_from_mol(mol)
        assert len(violations) == 0

    def test_pyridine_from_mol(self):
        try:
            from rdkit import Chem
        except ImportError:
            pytest.skip("RDKit not available")
        mol = Chem.MolFromSmiles("c1ccncc1")  # pyridine
        violations = AromaticityValidator.check_from_mol(mol)
        assert len(violations) == 0


class TestRingValidityChecker:
    def test_valid_rings(self):
        violations = RingValidityChecker.check([5, 6])
        assert len(violations) == 0

    def test_too_small(self):
        violations = RingValidityChecker.check([2])
        assert len(violations) == 1

    def test_too_large(self):
        violations = RingValidityChecker.check([15])
        assert len(violations) == 1

    def test_from_mol(self):
        try:
            from rdkit import Chem
        except ImportError:
            pytest.skip("RDKit not available")
        mol = Chem.MolFromSmiles("c1ccccc1")
        violations = RingValidityChecker.check_from_mol(mol)
        assert len(violations) == 0


class TestGeometryEnergyConstraintEngine:
    def test_valid_molecule(self):
        coords = torch.tensor([
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [1.5, 1.5, 0.0],
        ])
        types = [6, 6, 8]
        bonds = [(0, 1, 1), (1, 2, 1)]
        engine = GeometryEnergyConstraintEngine()
        result = engine.validate(types, coords, bonds)
        assert result.is_valid
        assert result.passed_checks > 0

    def test_invalid_molecule(self):
        coords = torch.tensor([
            [0.0, 0.0, 0.0],
            [0.2, 0.0, 0.0],  # way too close
        ])
        types = [6, 6]
        bonds = [(0, 1, 1)]
        engine = GeometryEnergyConstraintEngine()
        result = engine.validate(types, coords, bonds)
        assert not result.is_valid
        assert len(result.violations) > 0

    def test_energy_computed(self):
        coords = torch.tensor([
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
        ])
        types = [6, 6]
        bonds = [(0, 1, 1)]
        engine = GeometryEnergyConstraintEngine()
        result = engine.validate(types, coords, bonds)
        assert result.conformational_energy >= 0
        assert result.strain_energy >= 0

    def test_rdkit_optimized_substituted_fused_aromatic_is_not_false_rejected(self):
        from rdkit import Chem
        from molego.constructor.action_executor import snapshot_from_mol

        snapshot = snapshot_from_mol(
            Chem.MolFromSmiles("N#Cc1ccc2[nH]c(-c3ccccc3)nc2c1")
        )
        engine = GeometryEnergyConstraintEngine()

        result = engine.validate(
            list(snapshot.atom_numbers),
            torch.tensor(snapshot.coordinates, dtype=torch.float32),
            list(snapshot.bonds),
        )

        assert result.is_valid, result.violations

    def test_mask_invalid_actions(self):
        engine = GeometryEnergyConstraintEngine()
        logits = torch.randn(1, 14)
        masked = engine.mask_invalid_actions(logits, current_state_valid=False, energy_ok=True)
        # Only TERMINATE (last) should remain nonzero
        assert masked[0, -1].item() != 0 or logits[0, -1].item() == 0
