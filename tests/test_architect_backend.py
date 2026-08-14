"""Architect multi-candidate backend tests."""

from __future__ import annotations

import torch
from rdkit import Chem

from molego.constructor.action_executor import MolecularActionExecutor, snapshot_from_mol
from molego.core.fragment_token import ChemicalAction
from molego.design.protocol import (
    DesignState,
    GraphOperation,
    InteractionStateDelta,
    PocketContext,
)
from molego.planner.architect import ArchitectCandidate
from molego.planner.architect_backend import ArchitectPlannerBackend
from molego.planner.architect_vocab import ArchitectVocabulary
from molego.planner.fragment_database import build_comprehensive_vocab
from molego.planner.fragment_vocab import FragmentVocabulary


class _CandidatePlanner:
    def __init__(self, candidates):
        self.candidates = candidates
        self.calls = 0

    def propose_candidates(self, **kwargs):
        self.calls += 1
        return self.candidates[: kwargs["num_candidates"]]


def _vocab() -> ArchitectVocabulary:
    source = FragmentVocabulary()
    build_comprehensive_vocab(source, generate_conformers=False)
    return ArchitectVocabulary.from_fragment_vocabulary(source)


def test_architect_backend_requests_top_k_once_and_preserves_scores() -> None:
    vocab = _vocab()
    carbon = vocab.id_for_smiles("C")
    nitrogen = vocab.id_for_smiles("N")
    planner = _CandidatePlanner((
        ArchitectCandidate(
            chemical_action=ChemicalAction.ADD_HYDROPHOBIC,
            operation=GraphOperation.ATTACH_FRAGMENT,
            fragment_id=carbon,
            fragment_smiles="C",
            parent_atom=0,
            fragment_atom=0,
            model_score=2.0,
        ),
        ArchitectCandidate(
            chemical_action=ChemicalAction.ADD_DONOR,
            operation=GraphOperation.ATTACH_FRAGMENT,
            fragment_id=nitrogen,
            fragment_smiles="N",
            parent_atom=0,
            fragment_atom=0,
            model_score=1.0,
        ),
    ))
    backend = ArchitectPlannerBackend(
        planner=planner,
        vocabulary=vocab,
        runtime_context_provider=lambda state: {"memory": torch.zeros(1, 3, 8)},
        max_keep=2,
    )
    state = DesignState(
        branch_id="B00",
        step=0,
        molecule=snapshot_from_mol(Chem.MolFromSmiles("CC")),
        pocket=PocketContext(pocket_id="P001"),
    )

    actions = backend.propose(state, history=(), num_proposals=2)

    assert planner.calls == 1
    assert len(actions) == 2
    assert len({action.proposal_id for action in actions}) == 2
    assert actions[0].metadata["architecture"] == "architect"
    assert actions[0].metadata["model_score"] == 2.0
    assert actions[0].metadata["vocabulary_hash"] == vocab.vocabulary_hash


def test_architect_action_appends_typed_history_without_mutating_parent() -> None:
    vocab = _vocab()
    carbon = vocab.id_for_smiles("C")
    planner = _CandidatePlanner((ArchitectCandidate(
        chemical_action=ChemicalAction.ADD_HYDROPHOBIC,
        operation=GraphOperation.ATTACH_FRAGMENT,
        fragment_id=carbon,
        fragment_smiles="C",
        parent_atom=0,
        fragment_atom=0,
        model_score=2.0,
    ),))
    backend = ArchitectPlannerBackend(
        planner=planner,
        vocabulary=vocab,
        runtime_context_provider=lambda state: {"memory": torch.zeros(1, 3, 8)},
    )
    state = DesignState(
        branch_id="B00",
        step=0,
        molecule=snapshot_from_mol(Chem.MolFromSmiles("CC")),
        pocket=PocketContext(pocket_id="P001"),
    )

    action = backend.propose(state, history=(), num_proposals=1)[0]
    observation = MolecularActionExecutor().execute(state, action, "B01")

    assert "architect_history" not in state.metadata
    assert action.metadata["architect_step"] == {
        "operation": GraphOperation.ATTACH_FRAGMENT.value,
        "chemical_action": "add_hydrophobic",
        "fragment_id": carbon,
    }
    assert observation.child_state is not None
    assert observation.child_state.metadata["architect_history"] == [
        action.metadata["architect_step"]
    ]


def test_architect_candidate_preserves_typed_opportunity_and_interaction_delta() -> None:
    vocab = _vocab()
    carbon = vocab.id_for_smiles("C")
    delta = InteractionStateDelta(
        formed_interaction_ids=("event:new",),
        preserved_interaction_ids=("event:old",),
        expected_score_delta=-0.8,
        score_semantics="GLIDE_SCORE_DELTA",
        uncertainty=0.2,
    )
    planner = _CandidatePlanner((ArchitectCandidate(
        chemical_action=ChemicalAction.ADD_HYDROPHOBIC,
        operation=GraphOperation.ATTACH_FRAGMENT,
        fragment_id=carbon,
        fragment_smiles="C",
        parent_atom=0,
        target_opportunity_ids=("opp:hydrophobic:1",),
        expected_interaction_delta=delta,
    ),))
    backend = ArchitectPlannerBackend(
        planner=planner,
        vocabulary=vocab,
        runtime_context_provider=lambda state: {"memory": torch.zeros(1, 3, 8)},
    )
    state = DesignState(
        branch_id="B00",
        step=0,
        molecule=snapshot_from_mol(Chem.MolFromSmiles("CC")),
        pocket=PocketContext(pocket_id="P001"),
    )

    action = backend.propose(state, history=(), num_proposals=1)[0]

    assert action.target_opportunity_ids == ("opp:hydrophobic:1",)
    assert action.expected_interaction_delta == delta
