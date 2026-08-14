"""Architect model and executable candidate tests."""

from __future__ import annotations

import pytest
import torch
from rdkit import Chem

from molego.constructor.action_executor import MolecularActionExecutor, snapshot_from_mol
from molego.design.protocol import (
    BuildStatus,
    DesignState,
    GraphOperation,
    MoleculeSnapshot,
    PocketContext,
)
from molego.planner.architect import (
    ARCHITECT_OPERATIONS,
    ArchitectCandidateEnumerator,
    ArchitectPlanner,
    load_architect_backbone,
)
from molego.planner.architect_vocab import ArchitectVocabulary
from molego.planner.fragment_database import build_comprehensive_vocab
from molego.planner.fragment_vocab import FragmentVocabulary


def _vocab() -> ArchitectVocabulary:
    source = FragmentVocabulary()
    build_comprehensive_vocab(source, generate_conformers=False)
    return ArchitectVocabulary.from_fragment_vocabulary(source)


def _state(smiles: str | None) -> DesignState:
    molecule = snapshot_from_mol(Chem.MolFromSmiles(smiles)) if smiles else None
    return DesignState(
        branch_id="B00",
        step=0,
        molecule=molecule or snapshot_from_mol(Chem.MolFromSmiles("C")),
        pocket=PocketContext(pocket_id="P001"),
    ) if smiles else DesignState(
        branch_id="B00",
        step=0,
        molecule=MoleculeSnapshot(),
        pocket=PocketContext(pocket_id="P001"),
    )


def test_architect_forward_shapes_and_frozen_backbone_stays_in_eval() -> None:
    model = ArchitectPlanner(
        stage1_dim=32,
        memory_dim=16,
        decoder_dim=64,
        vocab_size=20,
        num_layers=2,
        num_heads=4,
        ffn_dim=128,
        num_hotspot_types=8,
        replacement_atomic_nums=(6, 7, 8),
    )
    model.train()

    output = model(
        memory=torch.randn(2, 5, 32),
        fragment_tokens=torch.tensor([[1, 2, 3], [1, 4, 0]]),
        operation_tokens=torch.tensor([[6, 0, 1], [6, 0, 6]]),
        intent_tokens=torch.tensor([[9, 0, 1], [9, 2, 9]]),
        hotspot_type=torch.tensor([0, 2]),
        hotspot_intensity=torch.tensor([0.2, 0.8]),
        memory_key_padding_mask=torch.tensor([
            [False, False, False, False, False],
            [False, False, False, True, True],
        ]),
    )

    assert output["operation_logits"].shape == (2, 3, len(ARCHITECT_OPERATIONS))
    assert output["fragment_logits"].shape == (2, 3, 20)
    assert output["replacement_logits"].shape == (2, 3, 3)
    assert output["decoded_features"].shape == (2, 3, 64)
    assert not model.backbone.training
    assert all(not parameter.requires_grad for parameter in model.backbone.parameters())
    assert any(parameter.requires_grad for parameter in model.memory_adapter.parameters())


def test_architect_loads_official_decoder_keys_without_unfreezing_backbone() -> None:
    model = ArchitectPlanner(
        stage1_dim=16,
        memory_dim=8,
        decoder_dim=32,
        vocab_size=20,
        num_layers=1,
        num_heads=4,
        ffn_dim=128,
    )
    source = {
        "decoder.layers.0.self_attn.in_proj_weight": torch.randn(96, 32),
        "decoder.layers.0.encoder_attn.k_proj_weight": torch.randn(32, 8),
        "decoder.layers.0.final_layer_norm.weight": torch.randn(32),
    }

    report = load_architect_backbone(model, {"model": source})

    assert set(report.loaded_source_keys) == set(source)
    assert torch.equal(
        model.backbone[0].cross_attn.k_proj_weight,
        source["decoder.layers.0.encoder_attn.k_proj_weight"],
    )
    assert all(not parameter.requires_grad for parameter in model.backbone.parameters())


@pytest.mark.parametrize(
    ("smiles", "operation", "fragment_smiles"),
    [
        (None, GraphOperation.ATTACH_FRAGMENT, "C"),
        ("CC", GraphOperation.ATTACH_FRAGMENT, "N"),
        ("CCCC", GraphOperation.CLOSE_RING, None),
        ("CC", GraphOperation.REPLACE_ATOM, None),
        ("C1CCC1", GraphOperation.FUSE_RING, "C1CCC1"),
        ("C1CCC1", GraphOperation.SPIRO_CONNECT, "C1CCC1"),
        ("CC", GraphOperation.TERMINATE, None),
    ],
)
def test_candidate_enumerator_only_emits_executable_actions(
    smiles: str | None,
    operation: GraphOperation,
    fragment_smiles: str | None,
) -> None:
    vocab = _vocab()
    fragment_ids = (
        (vocab.id_for_smiles(fragment_smiles),) if fragment_smiles else ()
    )
    candidates = ArchitectCandidateEnumerator(vocab).enumerate_candidates(
        _state(smiles),
        operations=(operation,),
        fragment_ids=fragment_ids,
        bond_types=(1,),
        replacement_atomic_nums=(7,),
        max_candidates=64,
    )

    assert candidates
    action = candidates[0].to_action("P_TEST", "B00")
    observation = MolecularActionExecutor().execute(
        action=action,
        parent_state=_state(smiles),
        child_branch_id="B01",
    )
    assert observation.build_status in {BuildStatus.SUCCESS, BuildStatus.TERMINATED}
    if operation == GraphOperation.FUSE_RING:
        assert len(action.target_ring_atoms) == 2
        assert len(action.fragment_ring_atoms) == 2


def test_candidate_enumerator_rejects_non_ring_fragment_for_fusion() -> None:
    vocab = _vocab()
    candidates = ArchitectCandidateEnumerator(vocab).enumerate_candidates(
        _state("C1CCC1"),
        operations=(GraphOperation.FUSE_RING,),
        fragment_ids=(vocab.id_for_smiles("C"),),
        bond_types=(1,),
        replacement_atomic_nums=(7,),
        max_candidates=64,
    )

    assert candidates == ()


def test_candidate_enumerator_deduplicates_equivalent_child_molecules() -> None:
    vocab = _vocab()
    state = _state("C1CCC1")
    candidates = ArchitectCandidateEnumerator(vocab).enumerate_candidates(
        state,
        operations=(GraphOperation.CLOSE_RING,),
        fragment_ids=(),
        bond_types=(1,),
        replacement_atomic_nums=(7,),
        max_candidates=64,
    )
    executor = MolecularActionExecutor()
    smiles = [
        executor.execute(
            state,
            candidate.to_action(f"P_{index}", state.branch_id),
            f"B_{index}",
        ).child_state.molecule.canonical_smiles
        for index, candidate in enumerate(candidates)
    ]

    assert len(smiles) == len(set(smiles))
