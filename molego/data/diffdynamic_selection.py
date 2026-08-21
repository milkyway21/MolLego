"""Safe, read-only selection of a DiffDynamic CrossDocked pocket."""

from __future__ import annotations

import hashlib
import io
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lmdb
import torch


_DEFAULT_RAW_ROOT = "crossdocked_v1.1_rmsd1.0_pocket10"
_DEFAULT_LMDB = "crossdocked_v1.1_rmsd1.0_pocket10_processed_final.lmdb"
_DEFAULT_SPLIT = Path("crossdocked") / "crossdocked_pocket10_pose_split.pt"
_DEFAULT_INDEX = Path("crossdocked") / "index.pkl"
_MAX_INDEX_BYTES = 128 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class DiffDynamicPocketSelection:
    """Resolved files and provenance for one logical DiffDynamic split item."""

    data_root: Path
    split: str
    pocket_index: int
    dataset_position: int
    lmdb_key: str
    raw_index_position: int
    receptor_path: Path
    ligand_path: Path
    receptor_sha256: str
    ligand_sha256: str
    split_sha256: str
    index_sha256: str
    lmdb_keys_sha256: str


class _PrimitiveOnlyUnpickler(pickle.Unpickler):
    """Unpickler that refuses every importable global/class."""

    def find_class(self, module: str, name: str) -> Any:
        raise pickle.UnpicklingError(f"forbidden global in DiffDynamic index: {module}.{name}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_primitive_index(path: Path) -> list[Any]:
    size = path.stat().st_size
    if size > _MAX_INDEX_BYTES:
        raise ValueError(
            f"DiffDynamic index is unexpectedly large ({size} bytes; limit {_MAX_INDEX_BYTES})"
        )
    payload = path.read_bytes()
    value = _PrimitiveOnlyUnpickler(io.BytesIO(payload)).load()
    if not isinstance(value, list):
        raise ValueError("DiffDynamic index must be a list")
    return value


def _resolve_dataset_file(raw_root: Path, relative_path: str, suffix: str) -> Path:
    if not isinstance(relative_path, str) or not relative_path.strip():
        raise ValueError("DiffDynamic raw index contains an invalid path")
    root = raw_root.resolve(strict=True)
    candidate = (root / relative_path).resolve(strict=False)
    if not candidate.is_relative_to(root):
        raise ValueError(f"DiffDynamic path escapes the raw dataset root: {relative_path!r}")
    resolved = candidate.resolve(strict=True)
    if not resolved.is_relative_to(root):
        raise ValueError(f"DiffDynamic path escapes the raw dataset root: {relative_path!r}")
    if resolved.suffix.lower() != suffix:
        raise ValueError(
            f"DiffDynamic file {relative_path!r} must have the {suffix} extension"
        )
    if not resolved.is_file():
        raise ValueError(f"DiffDynamic path is not a regular file: {relative_path!r}")
    return resolved


def _read_lmdb_keys(path: Path) -> list[bytes]:
    environment = lmdb.open(
        str(path),
        subdir=False,
        readonly=True,
        lock=False,
        readahead=False,
        meminit=False,
        max_readers=1,
    )
    try:
        with environment.begin(write=False, buffers=False) as transaction:
            # Reading keys only is intentional: LMDB values may contain Python pickles.
            return list(transaction.cursor().iternext(keys=True, values=False))
    finally:
        environment.close()


def _keys_sha256(keys: list[bytes]) -> str:
    digest = hashlib.sha256()
    for key in keys:
        digest.update(len(key).to_bytes(8, byteorder="big", signed=False))
        digest.update(key)
    return digest.hexdigest()


def _as_int(value: object, *, label: str) -> int:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(f"{label} must be a scalar")
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")
    return value


def resolve_diffdynamic_pocket(
    *,
    data_root: str | Path,
    split: str = "test",
    pocket_index: int = 0,
) -> DiffDynamicPocketSelection:
    """Resolve one split-local pocket without deserializing LMDB values.

    DiffDynamic applies a split index to the LMDB cursor order. The resulting
    cursor key is then the integer position in the raw ``index.pkl`` file.
    This function reproduces that mapping and returns immutable provenance.
    """

    if isinstance(pocket_index, bool) or not isinstance(pocket_index, int):
        raise ValueError("pocket_index must be an integer")
    if pocket_index < 0:
        raise ValueError("pocket_index must be non-negative")

    root = Path(data_root).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"DiffDynamic data root is not a directory: {root}")
    split_path = (root / _DEFAULT_SPLIT).resolve(strict=True)
    index_path = (root / _DEFAULT_INDEX).resolve(strict=True)
    lmdb_path = (root / _DEFAULT_LMDB).resolve(strict=True)
    raw_root = (root / _DEFAULT_RAW_ROOT).resolve(strict=True)

    split_payload = torch.load(split_path, map_location="cpu", weights_only=True)
    if not isinstance(split_payload, dict) or split not in split_payload:
        available = sorted(str(key) for key in split_payload) if isinstance(split_payload, dict) else []
        raise KeyError(f"Unknown DiffDynamic split {split!r}; available={available}")
    split_positions = split_payload[split]
    if not hasattr(split_positions, "__len__"):
        raise ValueError(f"DiffDynamic split {split!r} must be a sequence")
    if pocket_index >= len(split_positions):
        raise IndexError(
            f"pocket_index {pocket_index} is outside split {split!r} "
            f"with {len(split_positions)} entries"
        )
    dataset_position = _as_int(
        split_positions[pocket_index],
        label=f"DiffDynamic {split}[{pocket_index}]",
    )
    if dataset_position < 0:
        raise ValueError("DiffDynamic dataset position must be non-negative")

    lmdb_keys = _read_lmdb_keys(lmdb_path)
    if dataset_position >= len(lmdb_keys):
        raise IndexError(
            f"DiffDynamic dataset position {dataset_position} exceeds "
            f"the LMDB cursor length {len(lmdb_keys)}"
        )
    key_bytes = lmdb_keys[dataset_position]
    try:
        lmdb_key = key_bytes.decode("ascii")
        raw_index_position = int(lmdb_key)
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"DiffDynamic LMDB key is not an ASCII integer: {key_bytes!r}") from exc
    if str(raw_index_position) != lmdb_key or raw_index_position < 0:
        raise ValueError(f"DiffDynamic LMDB key is not a canonical non-negative integer: {lmdb_key!r}")

    raw_index = _load_primitive_index(index_path)
    if raw_index_position >= len(raw_index):
        raise IndexError(
            f"DiffDynamic LMDB key {lmdb_key} exceeds raw index length {len(raw_index)}"
        )
    entry = raw_index[raw_index_position]
    if not isinstance(entry, (tuple, list)) or len(entry) < 2:
        raise ValueError(f"DiffDynamic raw index entry {raw_index_position} is invalid")
    receptor_path = _resolve_dataset_file(raw_root, entry[0], ".pdb")
    ligand_path = _resolve_dataset_file(raw_root, entry[1], ".sdf")

    return DiffDynamicPocketSelection(
        data_root=root,
        split=split,
        pocket_index=pocket_index,
        dataset_position=dataset_position,
        lmdb_key=lmdb_key,
        raw_index_position=raw_index_position,
        receptor_path=receptor_path,
        ligand_path=ligand_path,
        receptor_sha256=_sha256(receptor_path),
        ligand_sha256=_sha256(ligand_path),
        split_sha256=_sha256(split_path),
        index_sha256=_sha256(index_path),
        lmdb_keys_sha256=_keys_sha256(lmdb_keys),
    )
