from __future__ import annotations

from pathlib import Path

from molego.affinity.pose_scoring import (
    GlideSPBackend,
    PoseScoringRequest,
    ScoringMode,
    ScoringStatus,
    VinaFixedPoseBackend,
)


class _FakeVina:
    def __init__(self, **kwargs):
        self.calls = []

    def set_receptor(self, path):
        self.calls.append(("set_receptor", path))

    def compute_vina_maps(self, center, box_size):
        self.calls.append(("compute_vina_maps", center, box_size))

    def set_ligand_from_file(self, path):
        self.calls.append(("set_ligand_from_file", path))

    def score(self):
        self.calls.append(("score",))
        return [-7.25, -0.1]

    def dock(self, *args, **kwargs):  # pragma: no cover - must never run
        raise AssertionError("dock must not be called")

    def optimize(self, *args, **kwargs):  # pragma: no cover - must never run
        raise AssertionError("optimize must not be called")


def _request(tmp_path: Path) -> PoseScoringRequest:
    receptor = tmp_path / "receptor.pdbqt"
    ligand = tmp_path / "ligand.pdbqt"
    receptor.write_text("RECEPTOR", encoding="ascii")
    ligand.write_text("LIGAND", encoding="ascii")
    return PoseScoringRequest(
        receptor_pdbqt=receptor,
        ligand_pdbqt=ligand,
        center=(0.0, 0.0, 0.0),
        size=(20.0, 20.0, 20.0),
        ligand_coordinates=((1.0, 2.0, 3.0),),
        mode=ScoringMode.FIXED_SCORE,
    )


def test_vina_backend_calls_score_only(tmp_path):
    created = []

    def factory(**kwargs):
        instance = _FakeVina(**kwargs)
        created.append(instance)
        return instance

    result = VinaFixedPoseBackend(vina_factory=factory).score(_request(tmp_path))

    assert result.status == ScoringStatus.SUCCESS
    assert result.score == -7.25
    assert [call[0] for call in created[0].calls] == [
        "set_receptor", "compute_vina_maps", "set_ligand_from_file", "score"
    ]


def test_outside_frozen_box_is_rejected(tmp_path):
    request = _request(tmp_path)
    request = PoseScoringRequest(
        receptor_pdbqt=request.receptor_pdbqt,
        ligand_pdbqt=request.ligand_pdbqt,
        center=request.center,
        size=request.size,
        ligand_coordinates=((11.0, 0.0, 0.0),),
    )

    result = VinaFixedPoseBackend(vina_factory=_FakeVina).score(request)

    assert result.status == ScoringStatus.FAILED
    assert result.error_code == "POSE_OUTSIDE_FROZEN_BOX"


def test_glide_placeholder_never_falls_back_to_vina(tmp_path):
    result = GlideSPBackend().score(_request(tmp_path))

    assert result.status == ScoringStatus.BACKEND_UNAVAILABLE
    assert result.error_code == "BACKEND_UNAVAILABLE"

