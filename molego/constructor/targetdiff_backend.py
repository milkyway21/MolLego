"""Validated adapter for DiffDynamic's TargetDiff-base refinement API.

The adapter intentionally does not deserialize checkpoints.  Callers must build
the model from a trusted source, then provide the checkpoint path and its
independently recorded SHA-256 digest.  This keeps pickle-based ``torch.load``
outside the normal Stage 4 inference path.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from .structure_refiner import PocketGeometry, Stage4RefinementConfig


_BASIC_ATOM_INDEX = {1: 0, 6: 1, 7: 2, 8: 3, 9: 4, 15: 5, 16: 6, 17: 7}
_AROMATIC_ATOM_INDEX = {
    (1, False): 0,
    (6, False): 1,
    (6, True): 2,
    (7, False): 3,
    (7, True): 4,
    (8, False): 5,
    (8, True): 6,
    (9, False): 7,
    (15, False): 8,
    (15, True): 9,
    (16, False): 10,
    (16, True): 11,
    (17, False): 12,
}


class DiffDynamicTargetDiffBackend:
    """Call ``sample_diffusion_refinement`` on a hash-validated model."""

    name = "diffdynamic_targetdiff_base"
    supported_atomic_numbers = frozenset({6, 7, 8, 9, 15, 16, 17})

    def __init__(
        self,
        *,
        model: torch.nn.Module,
        checkpoint_path: str | Path,
        expected_sha256: str,
        device: str | torch.device,
        ligand_atom_mode: str = "add_aromatic",
    ) -> None:
        if ligand_atom_mode not in {"basic", "add_aromatic"}:
            raise ValueError("ligand_atom_mode must be basic or add_aromatic")
        expected = expected_sha256.strip().lower()
        if len(expected) != 64 or any(character not in "0123456789abcdef" for character in expected):
            raise ValueError("expected_sha256 must be a 64-character hex digest")
        path = Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        actual = self._sha256(path)
        if actual != expected:
            raise ValueError("TargetDiff checkpoint SHA-256 does not match")

        self.checkpoint_path = path
        self.checkpoint_sha256 = actual
        self.validated_checkpoint = True
        self.device = torch.device(device)
        self.ligand_atom_mode = ligand_atom_mode
        self.model = model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def refine_positions(
        self,
        *,
        ligand_atom_numbers: Sequence[int],
        ligand_positions: np.ndarray,
        ligand_bonds: Sequence[tuple[int, int, int]],
        pocket: PocketGeometry | None,
        pos_only: bool,
        config: Stage4RefinementConfig,
    ) -> np.ndarray:
        if not pos_only:
            raise ValueError("Stage 4 TargetDiff adapter only permits pos_only=True")
        if pocket is None or not pocket.atom_numbers:
            raise ValueError("TargetDiff refinement requires pocket atoms")
        if not pocket.features or len(pocket.features[0]) != 27:
            raise ValueError("TargetDiff refinement requires 27-dimensional protein features")

        ligand_categories = self._ligand_categories(
            ligand_atom_numbers, ligand_bonds
        )
        protein_pos = torch.as_tensor(
            pocket.coordinates, dtype=torch.float32, device=self.device
        )
        protein_v = torch.as_tensor(
            pocket.features, dtype=torch.float32, device=self.device
        )
        ligand_pos = torch.as_tensor(
            ligand_positions, dtype=torch.float32, device=self.device
        )
        ligand_v = torch.as_tensor(
            ligand_categories, dtype=torch.long, device=self.device
        )
        batch_protein = torch.zeros(
            protein_pos.shape[0], dtype=torch.long, device=self.device
        )
        batch_ligand = torch.zeros(
            ligand_pos.shape[0], dtype=torch.long, device=self.device
        )

        output: Any = self.model.sample_diffusion_refinement(
            protein_pos=protein_pos,
            protein_v=protein_v,
            batch_protein=batch_protein,
            init_ligand_pos=ligand_pos,
            init_ligand_v=ligand_v,
            batch_ligand=batch_ligand,
            pos_only=True,
            time_upper=config.targetdiff_time_upper,
            time_lower=config.targetdiff_time_lower,
            num_cycles=config.targetdiff_cycles,
        )
        if not isinstance(output, dict) or "pos" not in output:
            raise ValueError("TargetDiff backend returned no coordinates")
        positions = output["pos"]
        if hasattr(positions, "detach"):
            positions = positions.detach().cpu().numpy()
        result = np.asarray(positions, dtype=float)
        if result.shape != np.asarray(ligand_positions).shape:
            raise ValueError("TargetDiff coordinate shape changed")
        if not np.isfinite(result).all():
            raise ValueError("TargetDiff returned non-finite coordinates")
        return result

    def _ligand_categories(
        self,
        atom_numbers: Sequence[int],
        bonds: Sequence[tuple[int, int, int]],
    ) -> list[int]:
        if self.ligand_atom_mode == "basic":
            try:
                return [_BASIC_ATOM_INDEX[int(number)] for number in atom_numbers]
            except KeyError as exc:
                raise ValueError("unsupported TargetDiff ligand element") from exc

        aromatic_atoms = {
            atom_index
            for begin, end, order in bonds
            if order == 4
            for atom_index in (begin, end)
        }
        try:
            return [
                _AROMATIC_ATOM_INDEX[(int(number), index in aromatic_atoms)]
                for index, number in enumerate(atom_numbers)
            ]
        except KeyError as exc:
            raise ValueError("unsupported TargetDiff ligand atom category") from exc

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()


__all__ = ["DiffDynamicTargetDiffBackend"]
