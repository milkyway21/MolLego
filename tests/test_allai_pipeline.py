from __future__ import annotations

import pytest
from rdkit import Chem

from molego.affinity.meeko_prep import PreparationResult, PreparationStatus
from molego.core.fragment_token import ChemicalAction
from molego.constructor.structure_refiner import PocketGeometry
from molego.design.protocol import (
    DesignState,
    GraphOperation,
    MolecularAction,
    MoleculeSnapshot,
    PlacementHint,
    PlacementMode,
    PocketContext,
)
from molego.inference.allai_pipeline import (
    AllAIDesignConfig,
    AllAIDesignPipeline,
    DeterministicAllAIMockTransport,
    _write_evaluated_sdf,
)
from molego.planner.allai_prompt import AllAIPromptRenderer, allai_proposal_schema


class _UnusedTransport:
    def request_structured(self, phase, prompt, schema, schema_name):
        raise AssertionError("transport must not be called")


class _ForbiddenRefiner:
    def refine(self, snapshot):
        raise AssertionError("Stage 4 must not run after a Stage 3 rejection")


class _RejectingRefinement:
    accepted = False

    def to_dict(self):
        return {"accepted": False, "rejection_reasons": ["stage4 fixture"]}


class _RejectingRefiner:
    def __init__(self):
        self.calls = 0

    def refine(self, snapshot):
        self.calls += 1
        return _RejectingRefinement()


class _FailingLigandPreparer:
    def prepare(self, snapshot, output_path):
        return PreparationResult(
            status=PreparationStatus.FAILED,
            output_path=None,
            tool="fixture",
            tool_version="test",
            duration_ms=0.0,
            error_code="FIXTURE_STOP_AFTER_STAGE4",
        )


class _AcceptedGrowthRepair:
    def __init__(self, snapshot):
        self.accepted = True
        self.refined_snapshot = snapshot

    def to_dict(self):
        return {
            "status": "growth_repaired",
            "accepted": True,
            "metrics": {"parent_coordinates_preserved": True},
        }


class _RecordingGrowthRepairer:
    def __init__(self):
        self.calls = []

    def repair_growth(self, snapshot, *, fixed_atom_count):
        self.calls.append((snapshot, fixed_atom_count))
        return _AcceptedGrowthRepair(snapshot)


def test_evaluated_sdf_contains_structured_allai_metrics(tmp_path):
    molecule = Chem.MolFromSmiles("CCO")
    assert molecule is not None
    molecule = Chem.AddHs(molecule)
    conformer = Chem.Conformer(molecule.GetNumAtoms())
    for atom_index in range(molecule.GetNumAtoms()):
        conformer.SetAtomPosition(atom_index, (float(atom_index), 0.0, 0.0))
    molecule.AddConformer(conformer, assignId=True)
    report = {
        "full_structure": {
            "canonical_isomeric_smiles": "CCO",
        },
        "qed": 0.73,
        "sa": {
            "raw_1_to_10_lower_better": 2.1,
            "normalized_0_to_1_higher_better": 0.79,
        },
        "fixed_pose_vina": {
            "status": "SUCCESS",
            "score": -7.2,
            "reference_score": -6.5,
            "delta_vs_reference": -0.7,
            "raw_components": [-7.2, -8.0, 0.0],
        },
        "residue_interactions": [{"residue_id": "A:SER1", "geometry_score": 0.22}],
        "fragment_interactions": [],
        "structure_energy": {"energy": 12.3, "strain": 1.4},
        "pains": {"alert_count": 0},
        "lipinski": {"violation_count": 0},
        "lilly": {"status": "SUCCESS", "demerit_total": 0.0},
        "stage3": {"status": "PASSED"},
        "stage3_repair": {"status": "growth_repaired"},
        "refinement": {"status": "SKIPPED"},
        "pocket_ingress": {"status": "SKIPPED", "reason_code": None},
        "pocket_clash": {"clash_count": 0, "min_vdw_ratio": 0.92},
        "terminal_gate": {
            "eligible": True,
            "composite_score": 0.68,
            "failure_codes": [],
        },
    }

    output = tmp_path / "evaluated.sdf"
    _write_evaluated_sdf(output, molecule, report)

    loaded = Chem.SDMolSupplier(str(output), removeHs=False, sanitize=True)[0]
    assert loaded is not None
    assert loaded.GetProp("MOLEGO_PROPERTY_SCHEMA_VERSION") == "1"
    assert loaded.GetProp("MOLEGO_QED") == "0.73"
    assert loaded.GetProp("MOLEGO_SA_NORMALIZED") == "0.79"
    assert loaded.GetProp("MOLEGO_VINA_SCORE") == "-7.2"
    assert loaded.GetProp("MOLEGO_VINA_REFERENCE_SCORE") == "-6.5"
    assert loaded.GetProp("MOLEGO_VINA_DELTA_VS_REFERENCE") == "-0.7"
    assert loaded.GetProp("MOLEGO_STAGE3_STATUS") == "PASSED"
    assert loaded.GetProp("MOLEGO_TERMINAL_GATE_ELIGIBLE") == "true"
    assert loaded.GetProp("MOLEGO_COMPOSITE_SCORE") == "0.68"
    assert "A:SER1" in loaded.GetProp("MOLEGO_RESIDUE_INTERACTIONS_JSON")


def _stage3_parent() -> DesignState:
    return DesignState(
        branch_id="B0000",
        step=0,
        molecule=MoleculeSnapshot(
            canonical_smiles="C",
            atom_numbers=(6,),
            coordinates=((0.0, 0.0, 0.0),),
            attachment_atoms=(0,),
        ),
        pocket=PocketContext(pocket_id="fixture"),
        schema_version="1.3",
    )


def _stage3_action(target_x: float = 1.5, *, phase: str | None = None) -> MolecularAction:
    return MolecularAction(
        proposal_id="R01-P0",
        branch_id="B0000",
        chemical_action=ChemicalAction.ADD_HYDROPHOBIC,
        operation=GraphOperation.ATTACH_FRAGMENT,
        parent_atom=0,
        fragment_smiles="C",
        placement_mode=PlacementMode.HOTSPOT_ALIGNED,
        placement_hint=PlacementHint(
            target_residue_ids=("A:LEU1",),
            target_xyz=(target_x, 0.0, 0.0),
            direction=(1.0, 0.0, 0.0),
        ),
        metadata={"phase": phase} if phase is not None else {},
        schema_version="1.3",
    )


def test_allai_config_validates_bounded_rounds_and_retry_policy():
    with pytest.raises(ValueError, match="round limits"):
        AllAIDesignConfig(min_rounds=5, max_rounds=4)
    with pytest.raises(ValueError, match="response_retries"):
        AllAIDesignConfig(response_retries=2)


def test_pipeline_rejects_unsafe_episode_id_before_creating_output(tmp_path):
    pipeline = AllAIDesignPipeline(
        transport=_UnusedTransport(),
        config=AllAIDesignConfig(scoring_backend="glide_sp"),
    )

    with pytest.raises(ValueError, match="path-safe"):
        pipeline.run(
            protein_pdb=tmp_path / "missing.pdb",
            reference_ligand=tmp_path / "missing.sdf",
            episode_id="../escape",
            output_dir=tmp_path / "output",
            objective={},
            fragment_guidance="",
        )

    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize(
    ("objective", "fragment_guidance", "message"),
    [
        ({}, "x" * 20_001, "fragment_guidance"),
        ({}, "allowed\x00blocked", "NUL"),
        ({"description": "x" * 50_001}, "", "objective"),
    ],
)
def test_pipeline_bounds_external_prompt_inputs_before_creating_output(
    tmp_path, objective, fragment_guidance, message
):
    pipeline = AllAIDesignPipeline(
        transport=_UnusedTransport(),
        config=AllAIDesignConfig(scoring_backend="glide_sp"),
    )

    with pytest.raises(ValueError, match=message):
        pipeline.run(
            protein_pdb=tmp_path / "missing.pdb",
            reference_ligand=tmp_path / "missing.sdf",
            episode_id="safe-episode",
            output_dir=tmp_path / "output",
            objective=objective,
            fragment_guidance=fragment_guidance,
        )

    assert not (tmp_path / "output").exists()


def test_stage3_rejects_unrepairable_parent_geometry_before_stage4(tmp_path):
    parent = DesignState(
        branch_id="B0000",
        step=0,
        molecule=MoleculeSnapshot(
            canonical_smiles="CC",
            atom_numbers=(6, 6),
            bonds=((0, 1, 1),),
            coordinates=((0.0, 0.0, 0.0), (5.0, 0.0, 0.0)),
            attachment_atoms=(1,),
        ),
        pocket=PocketContext(pocket_id="fixture"),
        schema_version="1.3",
    )
    pipeline = AllAIDesignPipeline(
        transport=_UnusedTransport(),
        config=AllAIDesignConfig(scoring_backend="glide_sp"),
    )

    candidate = pipeline._evaluate_candidate(
        state=parent,
        action=MolecularAction(
            proposal_id="R01-P0",
            branch_id="B0000",
            chemical_action=ChemicalAction.ADD_HYDROPHOBIC,
            operation=GraphOperation.ATTACH_FRAGMENT,
            parent_atom=1,
            fragment_smiles="C",
            placement_mode=PlacementMode.HOTSPOT_ALIGNED,
            placement_hint=PlacementHint(
                target_residue_ids=("A:LEU1",),
                target_xyz=(8.0, 0.0, 0.0),
                direction=(1.0, 0.0, 0.0),
            ),
            schema_version="1.3",
        ),
        round_index=1,
        output=tmp_path,
        refiner=_ForbiddenRefiner(),
        reference_mol=Chem.MolFromSmiles("CCC"),
        reference_score=-1.0,
        receptor_path=tmp_path / "unused.pdbqt",
        box=None,
        clipped_pdb=tmp_path / "unused.pdb",
    )

    assert not candidate.accepted
    assert candidate.rejection_codes == ("STAGE3_HARD_CONSTRAINT_REJECTED",)
    assert candidate.report["stage3"]["status"] == "REJECTED"
    geometry = next(
        item
        for item in candidate.report["stage3"]["tool_results"]
        if item["tool_name"] == "geometry_constraints"
    )
    assert geometry["rejection_code"] == "GEOMETRY_CONSTRAINT_VIOLATION"
    assert geometry["details"]["violations"]
    assert not (tmp_path / "round_01" / "R01-P0" / "candidate.sdf").exists()


def test_pocket_clash_hard_gate_runs_after_internal_stage3_geometry(tmp_path):
    pipeline = AllAIDesignPipeline(
        transport=_UnusedTransport(),
        config=AllAIDesignConfig(scoring_backend="glide_sp"),
    )

    candidate = pipeline._evaluate_candidate(
        state=_stage3_parent(),
        action=_stage3_action(target_x=1.5),
        round_index=1,
        output=tmp_path,
        refiner=None,
        reference_mol=Chem.MolFromSmiles("CCC"),
        reference_score=-1.0,
        receptor_path=tmp_path / "unused.pdbqt",
        box=None,
        clipped_pdb=tmp_path / "unused.pdb",
        pocket_geometry=PocketGeometry(
            atom_numbers=(6,),
            coordinates=((1.54, 0.0, 0.0),),
        ),
    )

    assert candidate.accepted is False
    assert candidate.rejection_codes == ("POCKET_CLASH_HARD_REJECTED",)
    assert candidate.report["stage3"]["status"] == "PASSED"
    assert candidate.report["pocket_clash"]["clash_count"] > 0


def test_sidechain_ingress_gate_rejects_when_pocket_geometry_is_unavailable(tmp_path):
    pipeline = AllAIDesignPipeline(
        transport=_UnusedTransport(),
        config=AllAIDesignConfig(scoring_backend="glide_sp"),
    )

    candidate = pipeline._evaluate_candidate(
        state=_stage3_parent(),
        action=_stage3_action(phase="SIDECHAIN"),
        round_index=1,
        output=tmp_path,
        refiner=None,
        reference_mol=Chem.MolFromSmiles("CCC"),
        reference_score=-1.0,
        receptor_path=tmp_path / "unused.pdbqt",
        box=None,
        clipped_pdb=tmp_path / "unused.pdb",
        pocket_geometry=None,
    )

    assert not candidate.accepted
    assert candidate.rejection_codes == (
        "SIDECHAIN_INGRESS_GEOMETRY_UNAVAILABLE",
    )
    assert candidate.report["stage3"]["status"] == "PASSED"
    assert candidate.report["pocket_ingress"]["status"] == "REJECT"


def test_stage3_pass_skips_stage4_when_disabled(tmp_path):
    parent = _stage3_parent()
    pipeline = AllAIDesignPipeline(
        transport=_UnusedTransport(),
        config=AllAIDesignConfig(scoring_backend="glide_sp", stage4_enabled=False),
    )
    refiner = _RejectingRefiner()
    pipeline.ligand_preparer = _FailingLigandPreparer()

    candidate = pipeline._evaluate_candidate(
        state=parent,
        action=_stage3_action(),
        round_index=1,
        output=tmp_path,
        refiner=refiner,
        reference_mol=Chem.MolFromSmiles("CCC"),
        reference_score=-1.0,
        receptor_path=tmp_path / "unused.pdbqt",
        box=None,
        clipped_pdb=tmp_path / "unused.pdb",
    )

    assert not candidate.accepted
    assert candidate.rejection_codes == ("MEEKO_PREPARATION_FAILED",)
    assert refiner.calls == 0
    assert candidate.report["stage3"]["status"] == "PASSED"
    assert candidate.report["refinement"] == {
        "status": "SKIPPED",
        "reason": "disabled_by_run_policy",
        "called": False,
        "coordinate_source": "stage3",
    }
    assert all(
        item["candidate_accepted"]
        for item in candidate.report["stage3"]["tool_results"]
    )
    failed_sdf = tmp_path / "round_01" / "R01-P0" / "candidate.sdf"
    loaded = Chem.SDMolSupplier(str(failed_sdf), removeHs=False, sanitize=True)[0]
    assert loaded is not None
    assert loaded.GetProp("MOLEGO_STAGE3_STATUS") == "PASSED"
    assert loaded.GetProp("MOLEGO_VINA_SCORE") == ""


def test_growth_repair_runs_before_stage3_and_records_parent_boundary(tmp_path):
    pipeline = AllAIDesignPipeline(
        transport=_UnusedTransport(),
        config=AllAIDesignConfig(scoring_backend="glide_sp", stage4_enabled=False),
    )
    pipeline.ligand_preparer = _FailingLigandPreparer()
    repairer = _RecordingGrowthRepairer()

    candidate = pipeline._evaluate_candidate(
        state=_stage3_parent(),
        action=_stage3_action(),
        round_index=1,
        output=tmp_path,
        refiner=None,
        growth_repairer=repairer,
        reference_mol=Chem.MolFromSmiles("CCC"),
        reference_score=-1.0,
        receptor_path=tmp_path / "unused.pdbqt",
        box=None,
        clipped_pdb=tmp_path / "unused.pdb",
    )

    assert len(repairer.calls) == 1
    assert repairer.calls[0][1] == len(_stage3_parent().molecule.atom_numbers)
    assert candidate.report["stage3_repair"]["status"] == "growth_repaired"
    assert candidate.report["stage3"]["status"] == "PASSED"


def test_legacy_stage4_branch_remains_available_when_explicitly_enabled(tmp_path):
    pipeline = AllAIDesignPipeline(
        transport=_UnusedTransport(),
        config=AllAIDesignConfig(scoring_backend="glide_sp", stage4_enabled=True),
    )
    refiner = _RejectingRefiner()

    candidate = pipeline._evaluate_candidate(
        state=_stage3_parent(),
        action=_stage3_action(),
        round_index=1,
        output=tmp_path,
        refiner=refiner,
        reference_mol=Chem.MolFromSmiles("CCC"),
        reference_score=-1.0,
        receptor_path=tmp_path / "unused.pdbqt",
        box=None,
        clipped_pdb=tmp_path / "unused.pdb",
    )

    assert candidate.rejection_codes == ("GEOMETRY_REFINEMENT_REJECTED",)
    assert refiner.calls == 1


def test_mock_places_fragment_in_cavity_frame_not_on_residue_centroid():
    state = DesignState(
        branch_id="B0000",
        step=0,
        molecule=MoleculeSnapshot(),
        pocket=PocketContext(pocket_id="fixture"),
        schema_version="1.3",
    )
    prompt = AllAIPromptRenderer().render_proposal({
        "round_index": 1,
        "objective": {},
        "reference": {"coordinates": [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]},
        "reference_interactions": [],
        "current_state": state.to_dict(),
        "fragment_guidance": "",
        "pocket_residues": [{
            "residue_id": "A:LEU1",
            "centroid": [20.0, 20.0, 20.0],
            "atoms": [],
        }],
        "branch_history": [],
    })

    response = DeterministicAllAIMockTransport().request_structured(
        "propose", prompt, allai_proposal_schema(), "fixture"
    )

    targets = [action["placement_hint"]["target_xyz"] for action in response["actions"]]
    assert targets[0] == [2.5, 0.0, 0.0]
    assert all(target != [20.0, 20.0, 20.0] for target in targets)
