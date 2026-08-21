from __future__ import annotations

import json
from pathlib import Path

import pytest

from molego.design.allai_episode import AllAIEpisodeResult
from molego.design.protocol import BranchStatus, DesignState, MoleculeSnapshot, PocketContext
from molego.inference.allai_batch import (
    AllAIBatchConfig,
    AllAIBatchRunner,
    AllAIBatchStatus,
    AllAIEpisodeOutcome,
)
from molego.planner.openai_transport import ProviderTransportError


def _outcome(smiles: str, *, eligible: bool = True) -> AllAIEpisodeOutcome:
    gate = {"eligible": eligible, "failure_codes": [] if eligible else ["QED_BELOW_GATE"]}
    state = DesignState(
        branch_id="B0000",
        step=4,
        molecule=MoleculeSnapshot(canonical_smiles=smiles, atom_numbers=(6,)),
        pocket=PocketContext(pocket_id="fixture"),
        status=BranchStatus.TERMINATED if eligible else BranchStatus.FAILED,
        metadata={"allai_terminal_gate": gate},
        schema_version="1.3",
    )
    return AllAIEpisodeOutcome(
        result=AllAIEpisodeResult(
            final_state=state,
            rounds=(),
            status="TERMINATED_SELECTED" if eligible else "NO_TERMINAL_ELIGIBLE_CANDIDATE",
        ),
        canonical_isomeric_smiles=smiles,
        terminal_gate=gate,
    )


def test_batch_collects_unique_terminal_molecules_and_passes_avoid_list(tmp_path: Path) -> None:
    proposed = iter((_outcome("CCO"), _outcome("CCO"), _outcome("CCN")))
    calls: list[tuple[str, tuple[str, ...]]] = []

    def factory(episode_id, episode_dir, avoid_smiles, batch_seed, episode_ordinal):
        calls.append((episode_id, avoid_smiles))
        return next(proposed)

    result = AllAIBatchRunner(
        config=AllAIBatchConfig(
            target_count=2,
            batch_seed=42,
            max_episodes=5,
            max_provider_calls=240,
            max_wall_seconds=60,
        ),
        output_dir=tmp_path / "batch",
        episode_id_prefix="test0-s42",
        input_provenance={"receptor_sha256": "a" * 64},
        episode_factory=factory,
        provider_attempts=lambda: 0,
    ).run()

    assert result.status is AllAIBatchStatus.COMPLETED
    assert [item.canonical_isomeric_smiles for item in result.accepted] == ["CCO", "CCN"]
    assert [item.status for item in result.attempts] == [
        "ACCEPTED", "DUPLICATE_FINAL_STRUCTURE", "ACCEPTED"
    ]
    assert calls == [
        ("test0-s42-e001", ()),
        ("test0-s42-e002", ("CCO",)),
        ("test0-s42-e003", ("CCO",)),
    ]
    manifest = json.loads((tmp_path / "batch" / "batch_manifest.json").read_text())
    assert manifest["status"] == "COMPLETED"
    assert not (tmp_path / "batch" / "batch_manifest.json.tmp").exists()


def test_batch_exhausts_episode_budget_without_counting_ineligible_results(tmp_path: Path) -> None:
    result = AllAIBatchRunner(
        config=AllAIBatchConfig(
            target_count=1,
            batch_seed=43,
            max_episodes=2,
            max_provider_calls=240,
            max_wall_seconds=60,
        ),
        output_dir=tmp_path / "batch",
        episode_id_prefix="test0-s43",
        input_provenance={"ligand_sha256": "b" * 64},
        episode_factory=lambda *_args: _outcome("C", eligible=False),
        provider_attempts=lambda: 0,
    ).run()

    assert result.status is AllAIBatchStatus.BUDGET_EXHAUSTED
    assert result.accepted == ()
    assert len(result.attempts) == 2
    assert all(item.status == "TERMINAL_INELIGIBLE" for item in result.attempts)


def test_provider_failure_is_resumable_without_reusing_episode_directory(tmp_path: Path) -> None:
    output = tmp_path / "batch"

    def fail_provider(*_args):
        raise ProviderTransportError("private provider detail must not be persisted")

    first = AllAIBatchRunner(
        config=AllAIBatchConfig(target_count=1, batch_seed=42, max_wall_seconds=60),
        output_dir=output,
        episode_id_prefix="resume",
        input_provenance={"input": "stable"},
        episode_factory=fail_provider,
        provider_attempts=lambda: 1,
    ).run()
    assert first.status is AllAIBatchStatus.PROVIDER_FAILED

    calls: list[str] = []

    def succeed(episode_id, *_args):
        calls.append(episode_id)
        return _outcome("CCF")

    resumed = AllAIBatchRunner(
        config=AllAIBatchConfig(target_count=1, batch_seed=42, max_wall_seconds=60),
        output_dir=output,
        episode_id_prefix="resume",
        input_provenance={"input": "stable"},
        episode_factory=succeed,
        provider_attempts=lambda: 1,
    ).run()

    assert resumed.status is AllAIBatchStatus.COMPLETED
    assert calls == ["resume-e002"]
    serialized = (output / "batch_manifest.json").read_text()
    assert "private provider detail" not in serialized


def test_resume_rejects_changed_input_provenance(tmp_path: Path) -> None:
    output = tmp_path / "batch"
    config = AllAIBatchConfig(target_count=1, batch_seed=42, max_wall_seconds=60)
    AllAIBatchRunner(
        config=config,
        output_dir=output,
        episode_id_prefix="resume",
        input_provenance={"input": "original"},
        episode_factory=lambda *_args: _outcome("CCO"),
        provider_attempts=lambda: 0,
    ).run()

    with pytest.raises(ValueError, match="provenance fingerprint"):
        AllAIBatchRunner(
            config=config,
            output_dir=output,
            episode_id_prefix="resume",
            input_provenance={"input": "changed"},
            episode_factory=lambda *_args: _outcome("CCN"),
            provider_attempts=lambda: 0,
        ).run()
