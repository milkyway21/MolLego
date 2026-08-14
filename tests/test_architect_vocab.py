"""Architect fragment vocabulary contract tests."""

from __future__ import annotations

from molego.planner.architect_vocab import ArchitectVocabulary
from molego.planner.fragment_database import build_comprehensive_vocab
from molego.planner.fragment_vocab import FragmentVocabulary


def _architect_vocab() -> ArchitectVocabulary:
    fragments = FragmentVocabulary()
    build_comprehensive_vocab(fragments, generate_conformers=False)
    return ArchitectVocabulary.from_fragment_vocabulary(fragments)


def test_architect_vocab_reserves_distinct_pad_and_bos_ids() -> None:
    vocab = _architect_vocab()

    assert vocab.pad_id == 0
    assert vocab.bos_id == 1
    assert vocab.fragment_ids == tuple(range(2, len(vocab)))
    assert vocab.resolve_smiles(vocab.pad_id) is None
    assert vocab.resolve_smiles(vocab.bos_id) is None


def test_architect_vocab_manifest_round_trip_preserves_hash_and_topology() -> None:
    vocab = _architect_vocab()
    benzene_id = vocab.id_for_smiles("c1ccccc1")
    benzene = vocab.token(benzene_id)

    restored = ArchitectVocabulary.from_manifest(vocab.to_manifest())

    assert restored.vocabulary_hash == vocab.vocabulary_hash
    assert restored.token(benzene_id) == benzene
    assert benzene.attachment_atoms
    assert benzene.fusion_edges


def test_architect_vocab_is_stable_across_rebuilds() -> None:
    first = _architect_vocab()
    second = _architect_vocab()

    assert first.to_manifest() == second.to_manifest()
    assert first.vocabulary_hash == second.vocabulary_hash
