from __future__ import annotations

import pytest
from rdkit import Chem

from molego.affinity.meeko_prep import PreparationResult, PreparationStatus
from molego.core.fragment_token import ChemicalAction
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


def _stage3_action(target_x: float = 1.5) -> MolecularAction:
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


def test_stage3_rejects_invalid_fragment_geometry_before_stage4(tmp_path):
    parent = _stage3_parent()
    pipeline = AllAIDesignPipeline(
        transport=_UnusedTransport(),
        config=AllAIDesignConfig(scoring_backend="glide_sp"),
    )

    candidate = pipeline._evaluate_candidate(
        state=parent,
        action=_stage3_action(target_x=5.0),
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
