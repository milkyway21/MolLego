"""Versioned, non-destructive preprocessing for Stage 1 PDBbind samples."""

from __future__ import annotations

import csv
import json
import random
import statistics
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset, Sampler

from .pdbbind_dataset import PDBbindDataset
from .pocket_geometry import CAVITY_INTERACTION_TYPES, CAVITY_SCHEMA_VERSION


class PocketBudgetBatchSampler(Sampler[list[int]]):
    """Greedily batch processed pockets under sample, atom and query budgets."""

    def __init__(
        self,
        dataset: Dataset,
        *,
        max_samples: int,
        max_atoms: int,
        max_queries: int,
        shuffle: bool,
        seed: int = 42,
    ) -> None:
        if min(max_samples, max_atoms, max_queries) < 1:
            raise ValueError("batch budgets must be positive")
        entries = getattr(dataset, "entries", None)
        if entries is None:
            raise TypeError("PocketBudgetBatchSampler requires dataset.entries")
        self.entries = entries
        self.max_samples = int(max_samples)
        self.max_atoms = int(max_atoms)
        self.max_queries = int(max_queries)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.epoch = 0

    def _order(self) -> list[int]:
        order = list(range(len(self.entries)))
        if self.shuffle:
            rng = random.Random(self.seed + self.epoch)
            # Processed samples are stored in comparatively large torch
            # shards.  A global item-level shuffle defeats the dataset's
            # one-shard cache and can reload a multi-megabyte file for nearly
            # every sample.  Shuffle shard blocks and the items within each
            # block instead: epochs remain stochastic while disk access stays
            # sequential enough for WSL/NTFS training.
            if all("shard" in entry for entry in self.entries):
                by_shard: dict[str, list[int]] = {}
                for index, entry in enumerate(self.entries):
                    by_shard.setdefault(str(entry["shard"]), []).append(index)
                shard_names = list(by_shard)
                rng.shuffle(shard_names)
                order = []
                for shard_name in shard_names:
                    shard_indices = by_shard[shard_name]
                    rng.shuffle(shard_indices)
                    order.extend(shard_indices)
            else:
                rng.shuffle(order)
        return order

    def _build_batches(self, order: list[int]) -> list[list[int]]:
        batches: list[list[int]] = []
        current: list[int] = []
        current_max_atoms = 0
        current_max_queries = 0
        for index in order:
            entry = self.entries[index]
            atoms = int(entry["pocket_atom_count"])
            queries = int(entry["query_point_count"])
            if atoms > self.max_atoms or queries > self.max_queries:
                raise ValueError(
                    f"Processed sample index {index} cannot fit in a batch budget: "
                    f"atoms={atoms}/{self.max_atoms}, queries={queries}/{self.max_queries}"
                )
            prospective_size = len(current) + 1
            padded_atoms = prospective_size * max(current_max_atoms, atoms)
            padded_queries = prospective_size * max(current_max_queries, queries)
            would_overflow = current and (
                len(current) >= self.max_samples
                or padded_atoms > self.max_atoms
                or padded_queries > self.max_queries
            )
            if would_overflow:
                batches.append(current)
                current = []
                current_max_atoms = 0
                current_max_queries = 0
            current.append(index)
            current_max_atoms = max(current_max_atoms, atoms)
            current_max_queries = max(current_max_queries, queries)
        if current:
            batches.append(current)
        return batches

    def __iter__(self) -> Iterator[list[int]]:
        batches = self._build_batches(self._order())
        self.epoch += 1
        yield from batches

    def __len__(self) -> int:
        return len(self._build_batches(self._order()))


class ProcessedStage1Dataset(Dataset):
    """Read versioned Stage 1 shards, optionally restricted to one split."""

    def __init__(self, data_dir: str | Path, split: str | None = None) -> None:
        self.data_dir = Path(data_dir)
        schema_path = self.data_dir / "label_schema.json"
        if not schema_path.is_file():
            raise FileNotFoundError(f"Stage 1 label schema not found: {schema_path}")
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        observed_schema = schema.get("schema_version")
        if observed_schema != CAVITY_SCHEMA_VERSION:
            raise ValueError(
                f"incompatible Stage 1 schema {observed_schema!r}; "
                f"expected {CAVITY_SCHEMA_VERSION!r}"
            )
        manifest_path = self.data_dir / "manifest.jsonl"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Stage 1 manifest not found: {manifest_path}")
        allowed_ids: set[str] | None = None
        if split is not None:
            allowed_ids = set()
            with (self.data_dir / "split_manifest.csv").open(
                newline="", encoding="utf-8"
            ) as handle:
                for row in csv.DictReader(handle):
                    if row["split"] == split:
                        allowed_ids.add(row["sample_id"])
        self.entries = [
            json.loads(line)
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if allowed_ids is not None:
            self.entries = [
                entry for entry in self.entries if entry["sample_id"] in allowed_ids
            ]
        self._cached_shard_name: str | None = None
        self._cached_shard: list[dict[str, object]] = []

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> dict[str, object]:
        entry = self.entries[index]
        shard_name = str(entry["shard"])
        if shard_name != self._cached_shard_name:
            self._cached_shard = torch.load(
                self.data_dir / "shards" / shard_name,
                map_location="cpu",
                weights_only=False,
            )
            self._cached_shard_name = shard_name
        return self._cached_shard[int(entry["offset"])]


class Stage1Preprocessor:
    """Materialize validated samples into deterministic PyTorch shards."""

    def __init__(
        self,
        dataset: PDBbindDataset,
        output_dir: str | Path,
        *,
        shard_size: int = 128,
    ) -> None:
        if shard_size < 1:
            raise ValueError("shard_size must be positive")
        self.dataset = dataset
        self.output_dir = Path(output_dir)
        self.shard_size = shard_size

    def run(self, *, resume: bool = False) -> dict[str, Any]:
        """Materialize the dataset, optionally resuming validated shard output.

        A resumed run only appends samples whose IDs are absent from the
        existing shards (and existing exclusions, when present).  Every
        existing shard is loaded before processing continues so a corrupted or
        inconsistent partial output fails loudly instead of being silently
        duplicated or ignored.
        """

        if self.output_dir.exists() and any(self.output_dir.iterdir()) and not resume:
            raise FileExistsError(
                f"Processed dataset already exists and will not be overwritten: "
                f"{self.output_dir}"
            )
        shard_dir = self.output_dir / "shards"
        shard_dir.mkdir(parents=True, exist_ok=True)
        valid_entries: list[dict[str, Any]] = []
        excluded_entries: list[dict[str, Any]] = self._read_jsonl(
            self.output_dir / "excluded.jsonl"
        ) if resume else []
        pending: list[dict[str, object]] = []
        shard_index = 0
        completed_ids: set[str] = set()

        if resume:
            valid_entries, completed_ids, shard_index = self._load_existing_shards(
                shard_dir
            )
            completed_ids.update(
                str(entry["sample_id"])
                for entry in excluded_entries
                if "sample_id" in entry
            )

        def flush() -> None:
            nonlocal shard_index, pending
            if not pending:
                return
            shard_name = f"shard_{shard_index:05d}.pt"
            torch.save(pending, shard_dir / shard_name)
            start = len(valid_entries) - len(pending)
            for offset, sample in enumerate(pending):
                valid_entries[start + offset]["shard"] = shard_name
                valid_entries[start + offset]["offset"] = offset
            shard_index += 1
            pending = []

        for index in range(len(self.dataset)):
            pdb_id = self.dataset._pdb_ids[index]
            if str(pdb_id) in completed_ids:
                continue
            try:
                sample = self.dataset[index]
                entry = self._entry_from_sample(sample)
                sample_id = str(entry["sample_id"])
                if sample_id in completed_ids:
                    continue
                valid_entries.append(entry)
                completed_ids.add(sample_id)
                pending.append(sample)
                if len(pending) >= self.shard_size:
                    flush()
            except Exception as error:
                reason_code = (
                    "oversized_pocket"
                    if type(error).__name__ == "OversizedPocketError"
                    else type(error).__name__
                )
                excluded_entries.append(
                    {
                        "sample_id": pdb_id,
                        "error_type": type(error).__name__,
                        "reason_code": reason_code,
                        "reason": str(error),
                    }
                )
        flush()

        self._write_jsonl(self.output_dir / "manifest.jsonl", valid_entries)
        self._write_jsonl(self.output_dir / "excluded.jsonl", excluded_entries)
        self._write_splits(valid_entries)
        (self.output_dir / "label_schema.json").write_text(
            json.dumps(
                {
                    "schema_version": CAVITY_SCHEMA_VERSION,
                    "interaction_types": CAVITY_INTERACTION_TYPES,
                    "label_semantics": "required ligand feature at a cavity query point",
                    "pocket_definition": {
                        "name": "pocket2mol_residue10",
                        "selection_unit": "complete_residue",
                        "distance": "minimum heavy-atom distance to any reference-ligand heavy atom",
                        "cutoff_angstrom": self.dataset.cutoff,
                        "oversized_policy": "exclude_complete_sample_without_truncation",
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        summary = {
            "schema_version": CAVITY_SCHEMA_VERSION,
            "source_root": str(self.dataset.data_dir.resolve()),
            "raw_index_entries": int(
                getattr(self.dataset, "index_statistics", {}).get(
                    "raw_entries", len(self.dataset)
                )
            ),
            "indexed_samples": len(self.dataset),
            "index_filtered_samples": int(
                getattr(self.dataset, "index_statistics", {}).get(
                    "filtered_entries", 0
                )
            ),
            "index_filter_policy": "exclude index annotations containing covalent or incomplete ligand",
            "index_filter_reasons": {
                key: int(value)
                for key, value in getattr(self.dataset, "index_statistics", {}).items()
                if key in {"covalent_entries", "incomplete_ligand_entries"}
            },
            "valid_samples": len(valid_entries),
            "excluded_samples": len(excluded_entries),
            "shards": shard_index,
            "pocket_statistics": {
                "atom_count": self._numeric_summary(
                    [entry["pocket_atom_count"] for entry in valid_entries]
                ),
                "residue_count": self._numeric_summary(
                    [entry["pocket_residue_count"] for entry in valid_entries]
                ),
                "query_count": self._numeric_summary(
                    [entry["query_point_count"] for entry in valid_entries]
                ),
            },
            "exclusion_reasons": dict(
                sorted(Counter(entry["reason_code"] for entry in excluded_entries).items())
            ),
        }
        (self.output_dir / "dataset_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        return summary

    @staticmethod
    def _numeric_summary(values: list[int]) -> dict[str, float | int | None]:
        if not values:
            return {"min": None, "max": None, "mean": None, "median": None}
        return {
            "min": min(values),
            "max": max(values),
            "mean": statistics.fmean(values),
            "median": statistics.median(values),
        }

    @staticmethod
    def _entry_from_sample(sample: dict[str, object]) -> dict[str, Any]:
        """Extract the manifest fields shared by fresh and resumed samples."""

        return {
            "sample_id": str(sample["sample_id"]),
            "protein_sequence_hash": str(sample["protein_sequence_hash"]),
            "pocket_selection": str(sample["pocket_selection"]),
            "pocket_cutoff": float(sample["pocket_cutoff"]),
            "pocket_atom_count": int(sample["pocket_atom_count"]),
            "pocket_residue_count": int(sample["pocket_residue_count"]),
            "query_point_count": int(sample["query_coords"].shape[0]),
        }

    def _load_existing_shards(
        self, shard_dir: Path
    ) -> tuple[list[dict[str, Any]], set[str], int]:
        """Load and validate existing shards before a resumable run."""

        paths = sorted(shard_dir.glob("shard_*.pt"))
        if not paths:
            return [], set(), 0
        expected_names = [f"shard_{index:05d}.pt" for index in range(len(paths))]
        observed_names = [path.name for path in paths]
        if observed_names != expected_names:
            raise ValueError(
                "Cannot resume Stage 1 preprocessing: shard files are not "
                f"contiguous from shard_00000.pt: {observed_names[:3]}"
            )

        entries: list[dict[str, Any]] = []
        completed_ids: set[str] = set()
        for shard_index, path in enumerate(paths):
            shard = torch.load(path, map_location="cpu", weights_only=False)
            if not isinstance(shard, list) or not shard:
                raise ValueError(
                    f"Cannot resume Stage 1 preprocessing: invalid shard {path}"
                )
            for offset, sample in enumerate(shard):
                if not isinstance(sample, dict):
                    raise ValueError(
                        f"Cannot resume Stage 1 preprocessing: invalid sample "
                        f"at {path.name}[{offset}]"
                    )
                entry = self._entry_from_sample(sample)
                sample_id = str(entry["sample_id"])
                if sample_id in completed_ids:
                    raise ValueError(
                        "Cannot resume Stage 1 preprocessing: duplicate sample "
                        f"ID {sample_id!r} in existing shards"
                    )
                entry["shard"] = path.name
                entry["offset"] = offset
                entries.append(entry)
                completed_ids.add(sample_id)
        return entries, completed_ids, len(paths)

    @staticmethod
    def _write_jsonl(path: Path, entries: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as handle:
            for entry in entries:
                handle.write(json.dumps(entry, sort_keys=True) + "\n")

    @staticmethod
    def _read_jsonl(path: Path) -> list[dict[str, Any]]:
        """Read an optional JSONL sidecar used by resumable preprocessing."""

        if not path.is_file():
            return []
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def _write_splits(self, entries: list[dict[str, Any]]) -> None:
        with (self.output_dir / "split_manifest.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(
                handle, fieldnames=("sample_id", "protein_sequence_hash", "split")
            )
            writer.writeheader()
            for entry in entries:
                bucket = int(entry["protein_sequence_hash"][:8], 16) % 10
                split = "test" if bucket == 0 else "validation" if bucket == 1 else "train"
                writer.writerow(
                    {
                        "sample_id": entry["sample_id"],
                        "protein_sequence_hash": entry["protein_sequence_hash"],
                        "split": split,
                    }
                )
