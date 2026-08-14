"""Tests for safe, read-only-capable PDBbind setup verification."""

from __future__ import annotations

import pytest

from scripts.setup_pdbbind import _safe_member_path, verify_structure
from tests.test_pdbbind_dataset import _write_fixture_complex


def test_archive_member_cannot_escape_destination(tmp_path) -> None:
    with pytest.raises(ValueError, match="Unsafe archive member"):
        _safe_member_path(tmp_path, "../outside.txt")


def test_verify_structure_supports_nested_release_layout(tmp_path) -> None:
    release = tmp_path / "P-L" / "P-L" / "1981-2000"
    _write_fixture_complex(release)
    complex_dir = release / "1abc"
    (complex_dir / "1abc_pocket.pdb").write_bytes(
        (complex_dir / "1abc_protein.pdb").read_bytes()
    )

    summary = verify_structure(tmp_path)

    assert summary["index_entries"] == 1
    assert summary["complete_complexes"] == 1
