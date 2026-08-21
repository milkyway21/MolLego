"""Meeko-only PDBQT preparation for the AllAI fixed-pose pathway."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
from pathlib import Path
import shutil
import subprocess
import time
from typing import Sequence

from rdkit import Chem

from ..design.protocol import MoleculeSnapshot


class PreparationStatus(str, Enum):
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    BACKEND_UNAVAILABLE = "BACKEND_UNAVAILABLE"


@dataclass(frozen=True)
class PreparationResult:
    status: PreparationStatus
    output_path: Path | None
    tool: str
    tool_version: str
    duration_ms: float
    sha256: str | None = None
    error_code: str | None = None
    error_message: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status.value,
            "output_path": str(self.output_path) if self.output_path else None,
            "tool": self.tool,
            "tool_version": self.tool_version,
            "duration_ms": self.duration_ms,
            "sha256": self.sha256,
            "error_code": self.error_code,
            "error_message": self.error_message,
        }


def molecule_from_snapshot(snapshot: MoleculeSnapshot) -> Chem.Mol:
    """Rebuild an RDKit molecule with the snapshot atom order and coordinates."""

    smiles = snapshot.atom_mapped_smiles or snapshot.canonical_smiles
    if not smiles:
        raise ValueError("snapshot has no molecular graph")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("snapshot SMILES cannot be parsed")
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    if mol.GetNumAtoms() != len(snapshot.atom_numbers):
        raise ValueError("snapshot graph and atom count disagree")
    if len(snapshot.coordinates) != mol.GetNumAtoms():
        raise ValueError("snapshot has no complete fixed-pose coordinates")
    conformer = Chem.Conformer(mol.GetNumAtoms())
    for index, coord in enumerate(snapshot.coordinates):
        conformer.SetAtomPosition(index, tuple(float(value) for value in coord))
    mol.RemoveAllConformers()
    mol.AddConformer(conformer, assignId=True)
    Chem.SanitizeMol(mol)
    Chem.AssignStereochemistryFrom3D(mol)
    return mol


def _version(distribution: str) -> str:
    try:
        from importlib.metadata import version

        return version(distribution)
    except Exception:
        return "unknown"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class MeekoLigandPreparer:
    """Generate ligand PDBQT from a coordinate-bearing snapshot."""

    def prepare(
        self,
        snapshot: MoleculeSnapshot,
        output_path: str | Path,
    ) -> PreparationResult:
        started = time.perf_counter()
        output = Path(output_path)
        try:
            from meeko import MoleculePreparation, PDBQTWriterLegacy
        except (ImportError, ModuleNotFoundError) as exc:
            return PreparationResult(
                status=PreparationStatus.BACKEND_UNAVAILABLE,
                output_path=None,
                tool="meeko_ligand",
                tool_version="unavailable",
                duration_ms=(time.perf_counter() - started) * 1_000.0,
                error_code="BACKEND_UNAVAILABLE",
                error_message=str(exc),
            )
        try:
            mol = molecule_from_snapshot(snapshot)
            # Meeko requires explicit hydrogens. ``addCoords=True`` preserves
            # every heavy-atom coordinate from the fixed pose and places only
            # the newly added hydrogens.
            mol = Chem.AddHs(mol, addCoords=True)
            setups = MoleculePreparation().prepare(mol)
            if len(setups) != 1:
                raise RuntimeError(
                    f"expected one Meeko setup, received {len(setups)}"
                )
            written = PDBQTWriterLegacy.write_string(setups[0])
            if not isinstance(written, tuple) or len(written) < 2:
                raise RuntimeError("unexpected Meeko writer response")
            pdbqt = written[0]
            is_ok = bool(written[1])
            error = str(written[2]) if len(written) > 2 else ""
            if not is_ok or not pdbqt:
                raise RuntimeError(error or "Meeko rejected ligand preparation")
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(pdbqt, encoding="utf-8")
            return PreparationResult(
                status=PreparationStatus.SUCCESS,
                output_path=output,
                tool="meeko_ligand",
                tool_version=_version("meeko"),
                duration_ms=(time.perf_counter() - started) * 1_000.0,
                sha256=_sha256(output),
            )
        except Exception as exc:
            return PreparationResult(
                status=PreparationStatus.FAILED,
                output_path=None,
                tool="meeko_ligand",
                tool_version=_version("meeko"),
                duration_ms=(time.perf_counter() - started) * 1_000.0,
                error_code="LIGAND_PREPARATION_FAILED",
                error_message=str(exc)[:1_000],
            )


class MeekoReceptorPreparer:
    """Prepare a clipped receptor through Meeko's supported CLI."""

    def __init__(
        self,
        executable: str | None = None,
        timeout_seconds: float = 120.0,
    ) -> None:
        self.executable = executable or shutil.which("mk_prepare_receptor.py")
        self.timeout_seconds = timeout_seconds

    def prepare(
        self,
        pocket_pdb: str | Path,
        output_path: str | Path,
    ) -> PreparationResult:
        started = time.perf_counter()
        source = Path(pocket_pdb)
        output = Path(output_path)
        if not self.executable:
            return PreparationResult(
                status=PreparationStatus.BACKEND_UNAVAILABLE,
                output_path=None,
                tool="meeko_receptor",
                tool_version="unavailable",
                duration_ms=(time.perf_counter() - started) * 1_000.0,
                error_code="BACKEND_UNAVAILABLE",
                error_message="mk_prepare_receptor.py was not found",
            )
        if not source.is_file():
            return PreparationResult(
                status=PreparationStatus.FAILED,
                output_path=None,
                tool="meeko_receptor",
                tool_version=_version("meeko"),
                duration_ms=(time.perf_counter() - started) * 1_000.0,
                error_code="POCKET_PDB_MISSING",
                error_message=str(source),
            )
        try:
            output.parent.mkdir(parents=True, exist_ok=True)
            completed = subprocess.run(
                [
                    self.executable,
                    "--read_pdb", str(source.resolve()),
                    "-p", str(output.resolve()),
                ],
                cwd=output.parent,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                check=False,
            )
            if completed.returncode != 0 or not output.is_file():
                message = (completed.stderr or completed.stdout or "").strip()
                raise RuntimeError(message or "Meeko receptor preparation failed")
            return PreparationResult(
                status=PreparationStatus.SUCCESS,
                output_path=output,
                tool="meeko_receptor",
                tool_version=_version("meeko"),
                duration_ms=(time.perf_counter() - started) * 1_000.0,
                sha256=_sha256(output),
            )
        except Exception as exc:
            return PreparationResult(
                status=PreparationStatus.FAILED,
                output_path=None,
                tool="meeko_receptor",
                tool_version=_version("meeko"),
                duration_ms=(time.perf_counter() - started) * 1_000.0,
                error_code="RECEPTOR_PREPARATION_FAILED",
                error_message=str(exc)[:1_000],
            )


def _pdbqt_coordinates(path: Path) -> tuple[tuple[float, float, float], ...]:
    coordinates: list[tuple[float, float, float]] = []
    with path.open(encoding="ascii", errors="ignore") as handle:
        for line in handle:
            if not line.startswith(("ATOM  ", "HETATM")) or len(line) < 54:
                continue
            try:
                coordinates.append(
                    (float(line[30:38]), float(line[38:46]), float(line[46:54]))
                )
            except ValueError:
                continue
    return tuple(coordinates)


def receptor_contains_pocket_frame(
    receptor_pdbqt: str | Path,
    pocket_coordinates: Sequence[Sequence[float]],
    *,
    tolerance: float = 2.0,
) -> bool:
    """Check that the supplied receptor bounding box contains the clipped pocket."""

    receptor = _pdbqt_coordinates(Path(receptor_pdbqt))
    if not receptor or not pocket_coordinates:
        return False
    for axis in range(3):
        rec_min = min(coord[axis] for coord in receptor) - tolerance
        rec_max = max(coord[axis] for coord in receptor) + tolerance
        if any(
            not rec_min <= float(coord[axis]) <= rec_max
            for coord in pocket_coordinates
        ):
            return False
    return True
