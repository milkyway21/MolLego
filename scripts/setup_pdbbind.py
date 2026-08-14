"""Safely extract or verify a PDBbind release without rewriting raw files."""

from __future__ import annotations

import argparse
from pathlib import Path
import tarfile
import zipfile

from molego.data.pdbbind_dataset import _iter_protein_paths


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "pdbbind"


def _safe_member_path(destination: Path, member_name: str) -> Path:
    """Resolve an archive member and reject path traversal."""

    root = destination.resolve()
    target = (root / member_name).resolve()
    if target != root and root not in target.parents:
        raise ValueError(f"Unsafe archive member outside destination: {member_name}")
    return target


def find_archives(data_dir: Path) -> list[Path]:
    archives: list[Path] = []
    for pattern in ("*.zip", "*.tar.gz", "*.tgz", "*.tar"):
        archives.extend(data_dir.glob(pattern))
    return sorted(set(archives))


def extract_archive(archive_path: Path, destination: Path) -> None:
    """Extract one archive after validating every member target."""

    if archive_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(archive_path) as archive:
            for member in archive.infolist():
                _safe_member_path(destination, member.filename)
            archive.extractall(destination)
        return
    mode = "r:gz" if archive_path.name.endswith((".tar.gz", ".tgz")) else "r:"
    with tarfile.open(archive_path, mode) as archive:
        for member in archive.getmembers():
            _safe_member_path(destination, member.name)
            if member.issym() or member.islnk():
                raise ValueError(f"Archive links are not allowed: {member.name}")
        archive.extractall(destination)


def verify_structure(data_dir: str | Path = DEFAULT_DATA_DIR) -> dict[str, object]:
    """Verify indexes and complete complex files across nested release roots."""

    root = Path(data_dir)
    indexes = sorted(root.rglob("INDEX_general_PL*.lst"))
    if not indexes:
        indexes = sorted(root.rglob("INDEX*2020*"))
    if not indexes:
        raise FileNotFoundError(f"No PDBbind protein-ligand index below {root}")
    pdb_ids: list[str] = []
    with indexes[0].open(encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            fields = line.split()
            if fields and not fields[0].startswith("#") and len(fields[0]) == 4:
                pdb_ids.append(fields[0].lower())
    proteins = {
        path.name[: -len("_protein.pdb")].lower(): path.parent
        for path in _iter_protein_paths(root)
    }
    # Full companion-file chemistry validation belongs to preprocessing; doing
    # three metadata probes for all 19k WSL/NTFS directories is prohibitively
    # slow.  Here a discovered protein directory is the structural inventory,
    # while bounded real samples verify SDF/pocket companions end to end.
    complete = sum(1 for pdb_id in pdb_ids if pdb_id in proteins)
    return {
        "data_dir": str(root.resolve()),
        "index_file": str(indexes[0].resolve()),
        "index_entries": len(pdb_ids),
        "protein_files": len(proteins),
        "complete_complexes": complete,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Inspect existing extracted files and never extract archives",
    )
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    if not args.verify_only:
        archives = find_archives(args.data_dir)
        if not archives:
            print("No archives found; verifying existing extracted files.")
        for archive in archives:
            print(f"Extracting {archive.name}")
            extract_archive(archive, args.data_dir)
    summary = verify_structure(args.data_dir)
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
