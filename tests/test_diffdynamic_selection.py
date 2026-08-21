from __future__ import annotations

import pickle
from pathlib import Path

import lmdb
import pytest
import torch

from molego.data.diffdynamic_selection import (
    DiffDynamicPocketSelection,
    resolve_diffdynamic_pocket,
)


def _build_fixture(root: Path, *, raw_entry: tuple[str, str] | None = None) -> Path:
    data_root = root / "data"
    raw_root = data_root / "crossdocked_v1.1_rmsd1.0_pocket10"
    split_dir = data_root / "crossdocked"
    raw_root.mkdir(parents=True)
    split_dir.mkdir(parents=True)

    receptor_rel = "target/example_rec.pdb"
    ligand_rel = "target/example_lig.sdf"
    receptor = raw_root / receptor_rel
    ligand = raw_root / ligand_rel
    receptor.parent.mkdir(parents=True)
    receptor.write_text("ATOM\n", encoding="utf-8")
    ligand.write_text("$$$$\n", encoding="utf-8")

    entries: list[tuple[str, str] | None] = [None] * 12
    entries[10] = raw_entry or (receptor_rel, ligand_rel)
    with (split_dir / "index.pkl").open("wb") as handle:
        pickle.dump(entries, handle)

    torch.save(
        {
            "train": torch.tensor([0], dtype=torch.long),
            "val": torch.tensor([1], dtype=torch.long),
            "test": torch.tensor([2], dtype=torch.long),
        },
        split_dir / "crossdocked_pocket10_pose_split.pt",
    )

    lmdb_path = data_root / "crossdocked_v1.1_rmsd1.0_pocket10_processed_final.lmdb"
    environment = lmdb.open(str(lmdb_path), map_size=1 << 20, subdir=False)
    try:
        with environment.begin(write=True) as transaction:
            # LMDB sorts these byte keys lexicographically: 0, 1, 10, 2.
            for key in (b"0", b"1", b"10", b"2"):
                transaction.put(key, b"not-deserialized")
    finally:
        environment.close()
    return data_root


def test_resolve_diffdynamic_test_zero_uses_lmdb_cursor_order(tmp_path: Path) -> None:
    data_root = _build_fixture(tmp_path)

    selection = resolve_diffdynamic_pocket(
        data_root=data_root,
        split="test",
        pocket_index=0,
    )

    assert isinstance(selection, DiffDynamicPocketSelection)
    assert selection.split == "test"
    assert selection.pocket_index == 0
    assert selection.dataset_position == 2
    assert selection.lmdb_key == "10"
    assert selection.raw_index_position == 10
    assert selection.receptor_path.name == "example_rec.pdb"
    assert selection.ligand_path.name == "example_lig.sdf"
    assert len(selection.receptor_sha256) == 64
    assert len(selection.ligand_sha256) == 64
    assert len(selection.lmdb_keys_sha256) == 64


def test_resolver_never_deserializes_lmdb_values(tmp_path: Path) -> None:
    data_root = _build_fixture(tmp_path)
    selection = resolve_diffdynamic_pocket(data_root=data_root, split="test", pocket_index=0)
    assert selection.lmdb_key == "10"


def test_resolver_rejects_raw_path_traversal(tmp_path: Path) -> None:
    data_root = _build_fixture(
        tmp_path,
        raw_entry=("../outside.pdb", "target/example_lig.sdf"),
    )

    with pytest.raises(ValueError, match="escapes the raw dataset root"):
        resolve_diffdynamic_pocket(data_root=data_root, split="test", pocket_index=0)


def test_resolver_rejects_pickle_globals(tmp_path: Path) -> None:
    data_root = _build_fixture(tmp_path)
    with (data_root / "crossdocked" / "index.pkl").open("wb") as handle:
        pickle.dump(Path("not-a-primitive-index"), handle)

    with pytest.raises(pickle.UnpicklingError, match="forbidden global"):
        resolve_diffdynamic_pocket(data_root=data_root, split="test", pocket_index=0)


@pytest.mark.parametrize(
    ("split", "pocket_index", "message"),
    [
        ("unknown", 0, "Unknown DiffDynamic split"),
        ("test", -1, "non-negative"),
        ("test", 1, "outside split"),
    ],
)
def test_resolver_rejects_invalid_selection(
    tmp_path: Path,
    split: str,
    pocket_index: int,
    message: str,
) -> None:
    data_root = _build_fixture(tmp_path)
    with pytest.raises((KeyError, IndexError, ValueError), match=message):
        resolve_diffdynamic_pocket(
            data_root=data_root,
            split=split,
            pocket_index=pocket_index,
        )
