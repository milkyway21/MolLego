"""Tests for versioned, non-destructive Stage 1 preprocessing."""

from __future__ import annotations

import json

import pytest

from molego.data.pdbbind_dataset import PDBbindDataset
from molego.data.stage1_preprocess import (
    PocketBudgetBatchSampler,
    ProcessedStage1Dataset,
    Stage1Preprocessor,
)
from tests.test_pdbbind_dataset import _write_fixture_complex


def test_preprocessor_writes_manifest_shards_and_split_without_touching_raw(tmp_path) -> None:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    _write_fixture_complex(raw_dir)
    raw_protein = raw_dir / "1abc" / "1abc_protein.pdb"
    before = raw_protein.read_bytes()

    summary = Stage1Preprocessor(
        PDBbindDataset(raw_dir, max_atoms=32, max_query_points=64),
        processed_dir,
        shard_size=1,
    ).run()

    assert summary["valid_samples"] == 1
    assert summary["excluded_samples"] == 0
    assert (processed_dir / "shards" / "shard_00000.pt").exists()
    manifest = [json.loads(line) for line in (processed_dir / "manifest.jsonl").read_text().splitlines()]
    assert manifest[0]["sample_id"] == "1abc"
    assert manifest[0]["pocket_selection"] == "pocket2mol_residue10"
    assert manifest[0]["pocket_cutoff"] == 10.0
    assert manifest[0]["pocket_atom_count"] == 3
    assert manifest[0]["pocket_residue_count"] == 3
    assert manifest[0]["query_point_count"] > 0
    schema = json.loads((processed_dir / "label_schema.json").read_text())
    assert schema["schema_version"] == "stage1-cavity-v3-pocket2mol10"
    assert schema["pocket_definition"]["selection_unit"] == "complete_residue"
    assert summary["pocket_statistics"]["atom_count"]["max"] == 3
    assert (processed_dir / "split_manifest.csv").exists()
    assert raw_protein.read_bytes() == before

    processed = ProcessedStage1Dataset(processed_dir)
    assert len(processed) == 1
    assert processed[0]["sample_id"] == "1abc"

    schema_path = processed_dir / "label_schema.json"
    schema = json.loads(schema_path.read_text())
    schema["schema_version"] = "stage1-cavity-v2"
    schema_path.write_text(json.dumps(schema))
    with pytest.raises(ValueError, match="incompatible Stage 1 schema"):
        ProcessedStage1Dataset(processed_dir)

    with pytest.raises(FileExistsError):
        Stage1Preprocessor(PDBbindDataset(raw_dir), processed_dir).run()


def test_preprocessor_resume_reuses_existing_shards_without_duplicates(tmp_path) -> None:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    _write_fixture_complex(raw_dir)
    dataset = PDBbindDataset(raw_dir, max_atoms=32, max_query_points=64)

    first = Stage1Preprocessor(dataset, processed_dir, shard_size=1).run()
    resumed = Stage1Preprocessor(dataset, processed_dir, shard_size=1).run(
        resume=True
    )

    assert first["valid_samples"] == resumed["valid_samples"] == 1
    assert resumed["shards"] == 1
    manifest = [
        json.loads(line)
        for line in (processed_dir / "manifest.jsonl").read_text().splitlines()
    ]
    assert [entry["sample_id"] for entry in manifest] == ["1abc"]


def test_pocket_budget_batch_sampler_respects_atom_and_query_limits() -> None:
    class ManifestOnlyDataset:
        entries = [
            {"pocket_atom_count": 900, "query_point_count": 2000},
            {"pocket_atom_count": 900, "query_point_count": 2000},
            {"pocket_atom_count": 500, "query_point_count": 2000},
            {"pocket_atom_count": 1700, "query_point_count": 7000},
        ]

    sampler = PocketBudgetBatchSampler(
        ManifestOnlyDataset(),
        max_samples=4,
        max_atoms=2048,
        max_queries=8192,
        shuffle=False,
    )

    assert list(sampler) == [[0, 1], [2], [3]]
    assert len(sampler) == 3


def test_pocket_budget_batch_sampler_rejects_single_oversized_entry() -> None:
    class ManifestOnlyDataset:
        entries = [{"pocket_atom_count": 2049, "query_point_count": 100}]

    sampler = PocketBudgetBatchSampler(
        ManifestOnlyDataset(),
        max_samples=4,
        max_atoms=2048,
        max_queries=8192,
        shuffle=False,
    )

    with pytest.raises(ValueError, match="cannot fit in a batch budget"):
        list(sampler)


def test_pocket_budget_batch_sampler_accounts_for_padding_cost() -> None:
    class ManifestOnlyDataset:
        entries = [
            {"pocket_atom_count": 1200, "query_point_count": 1000},
            {"pocket_atom_count": 800, "query_point_count": 1000},
        ]

    sampler = PocketBudgetBatchSampler(
        ManifestOnlyDataset(),
        max_samples=4,
        max_atoms=2048,
        max_queries=8192,
        shuffle=False,
    )

    assert list(sampler) == [[0], [1]]


def test_pocket_budget_batch_sampler_shuffle_preserves_shard_locality() -> None:
    class ManifestOnlyDataset:
        entries = [
            {
                "shard": f"shard_{index // 3:05d}.pt",
                "pocket_atom_count": 100,
                "query_point_count": 100,
            }
            for index in range(9)
        ]

    sampler = PocketBudgetBatchSampler(
        ManifestOnlyDataset(),
        max_samples=1,
        max_atoms=2048,
        max_queries=8192,
        shuffle=True,
        seed=7,
    )

    first_epoch = [batch[0] for batch in sampler]
    second_epoch = [batch[0] for batch in sampler]
    first_shards = [index // 3 for index in first_epoch]

    assert sorted(first_epoch) == list(range(9))
    assert first_epoch != second_epoch
    assert all(
        positions == list(range(min(positions), max(positions) + 1))
        for shard in set(first_shards)
        if (positions := [
            position
            for position, observed_shard in enumerate(first_shards)
            if observed_shard == shard
        ])
    )
