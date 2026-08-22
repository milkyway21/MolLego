"""Bounded, resumable collection of unique MoLego-AllAI molecules."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from enum import Enum
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any

from ..design.allai_episode import AllAIEpisodeResult
from ..planner.openai_transport import ProviderTransportError


_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_MANIFEST_SCHEMA = "molego-allai-batch-v1"


class AllAIBatchStatus(str, Enum):
    """Terminal status of a bounded AllAI collection run."""

    COMPLETED = "COMPLETED"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"
    FAILED_PRECONDITION = "FAILED_PRECONDITION"
    PROVIDER_FAILED = "PROVIDER_FAILED"


@dataclass(frozen=True, slots=True)
class AllAIBatchConfig:
    """Resource and diversity limits for independent AllAI episodes."""

    target_count: int = 1
    batch_seed: int = 42
    max_episodes: int = 20
    max_provider_calls: int = 240
    max_wall_seconds: float = 8 * 60 * 60

    def __post_init__(self) -> None:
        if not 1 <= self.target_count <= 100:
            raise ValueError("target_count must be within [1, 100]")
        if not 1 <= self.max_episodes <= 10_000:
            raise ValueError("max_episodes must be within [1, 10000]")
        if self.max_episodes < self.target_count:
            raise ValueError("max_episodes cannot be smaller than target_count")
        if not 1 <= self.max_provider_calls <= 1_000_000:
            raise ValueError("max_provider_calls must be within [1, 1000000]")
        if not 0 < self.max_wall_seconds <= 7 * 24 * 60 * 60:
            raise ValueError("max_wall_seconds must be within (0, 7 days]")


@dataclass(frozen=True, slots=True)
class AllAIEpisodeOutcome:
    """Minimal terminal evidence returned by one independent episode."""

    result: AllAIEpisodeResult
    canonical_isomeric_smiles: str
    terminal_gate: Mapping[str, Any]
    artifacts: Mapping[str, Path] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class AllAIBatchAttempt:
    episode_ordinal: int
    episode_id: str
    status: str
    provider_attempts_before: int
    provider_attempts_after: int
    canonical_isomeric_smiles: str | None = None
    failure_codes: tuple[str, ...] = ()
    error_type: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["failure_codes"] = list(self.failure_codes)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> AllAIBatchAttempt:
        return cls(
            episode_ordinal=int(payload["episode_ordinal"]),
            episode_id=str(payload["episode_id"]),
            status=str(payload["status"]),
            provider_attempts_before=int(payload["provider_attempts_before"]),
            provider_attempts_after=int(payload["provider_attempts_after"]),
            canonical_isomeric_smiles=(
                str(payload["canonical_isomeric_smiles"])
                if payload.get("canonical_isomeric_smiles") is not None
                else None
            ),
            failure_codes=tuple(str(item) for item in payload.get("failure_codes", [])),
            error_type=(
                str(payload["error_type"])
                if payload.get("error_type") is not None
                else None
            ),
        )


@dataclass(frozen=True, slots=True)
class AllAIAcceptedMolecule:
    ordinal: int
    episode_id: str
    canonical_isomeric_smiles: str
    terminal_gate: Mapping[str, Any]
    artifacts: Mapping[str, str]
    artifact_sha256: Mapping[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ordinal": self.ordinal,
            "episode_id": self.episode_id,
            "canonical_isomeric_smiles": self.canonical_isomeric_smiles,
            "terminal_gate": dict(self.terminal_gate),
            "artifacts": dict(self.artifacts),
            "artifact_sha256": dict(self.artifact_sha256),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> AllAIAcceptedMolecule:
        return cls(
            ordinal=int(payload["ordinal"]),
            episode_id=str(payload["episode_id"]),
            canonical_isomeric_smiles=str(payload["canonical_isomeric_smiles"]),
            terminal_gate=dict(payload.get("terminal_gate", {})),
            artifacts={str(key): str(value) for key, value in dict(payload.get("artifacts", {})).items()},
            artifact_sha256={
                str(key): str(value)
                for key, value in dict(payload.get("artifact_sha256", {})).items()
            },
        )


@dataclass(frozen=True, slots=True)
class AllAIBatchResult:
    status: AllAIBatchStatus
    accepted: tuple[AllAIAcceptedMolecule, ...]
    attempts: tuple[AllAIBatchAttempt, ...]
    provider_attempts: int
    elapsed_seconds: float
    manifest_path: Path


EpisodeFactory = Callable[
    [str, Path, tuple[str, ...], int, int],
    AllAIEpisodeOutcome,
]


class AllAIBatchRunner:
    """Collect unique eligible molecules with atomic checkpoint manifests."""

    def __init__(
        self,
        *,
        config: AllAIBatchConfig,
        output_dir: str | Path,
        episode_id_prefix: str,
        input_provenance: Mapping[str, Any],
        episode_factory: EpisodeFactory,
        provider_attempts: Callable[[], int],
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not _SAFE_ID.fullmatch(episode_id_prefix):
            raise ValueError("episode_id_prefix must be path-safe and at most 128 characters")
        json.dumps(input_provenance, ensure_ascii=False, sort_keys=True)
        self.config = config
        self.output_dir = Path(output_dir)
        self.episode_id_prefix = episode_id_prefix
        self.input_provenance = dict(input_provenance)
        self.episode_factory = episode_factory
        self.provider_attempts = provider_attempts
        self.clock = clock
        self.manifest_path = self.output_dir / "batch_manifest.json"

    def run(self) -> AllAIBatchResult:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "episodes").mkdir(exist_ok=True)
        manifest = self._load_or_initialize_manifest()
        accepted = [
            AllAIAcceptedMolecule.from_dict(item)
            for item in manifest.get("accepted", [])
        ]
        attempts = [
            AllAIBatchAttempt.from_dict(item)
            for item in manifest.get("attempts", [])
        ]
        base_elapsed = float(manifest.get("elapsed_seconds", 0.0))
        session_started = self.clock()

        def elapsed() -> float:
            return base_elapsed + max(0.0, self.clock() - session_started)

        if len(accepted) >= self.config.target_count:
            return self._result(
                AllAIBatchStatus.COMPLETED, accepted, attempts, elapsed(), manifest
            )

        while len(accepted) < self.config.target_count:
            provider_count = self._provider_count(manifest)
            if (
                len(attempts) >= self.config.max_episodes
                or provider_count >= self.config.max_provider_calls
                or elapsed() >= self.config.max_wall_seconds
            ):
                return self._finalize(
                    AllAIBatchStatus.BUDGET_EXHAUSTED,
                    accepted,
                    attempts,
                    elapsed(),
                    manifest,
                )

            ordinal = len(attempts) + 1
            episode_id = f"{self.episode_id_prefix}-e{ordinal:03d}"
            if not _SAFE_ID.fullmatch(episode_id):
                return self._finalize(
                    AllAIBatchStatus.FAILED_PRECONDITION,
                    accepted,
                    attempts,
                    elapsed(),
                    manifest,
                )
            episode_dir = self.output_dir / "episodes" / episode_id
            if episode_dir.exists():
                raise FileExistsError(
                    f"immutable AllAI episode directory already exists: {episode_dir}"
                )
            before = provider_count
            running = AllAIBatchAttempt(
                episode_ordinal=ordinal,
                episode_id=episode_id,
                status="RUNNING",
                provider_attempts_before=before,
                provider_attempts_after=before,
            )
            attempts.append(running)
            self._write_manifest(
                manifest, "RUNNING", accepted, attempts, elapsed()
            )
            avoid = tuple(item.canonical_isomeric_smiles for item in accepted)

            try:
                outcome = self.episode_factory(
                    episode_id,
                    episode_dir,
                    avoid,
                    self.config.batch_seed,
                    ordinal,
                )
            except ProviderTransportError as exc:
                after = self._provider_count(manifest)
                attempts[-1] = AllAIBatchAttempt(
                    episode_ordinal=ordinal,
                    episode_id=episode_id,
                    status="PROVIDER_FAILED",
                    provider_attempts_before=before,
                    provider_attempts_after=after,
                    failure_codes=("PROVIDER_FAILED",),
                    error_type=type(exc).__name__,
                )
                return self._finalize(
                    AllAIBatchStatus.PROVIDER_FAILED,
                    accepted,
                    attempts,
                    elapsed(),
                    manifest,
                )
            except Exception as exc:
                after = self._provider_count(manifest)
                attempts[-1] = AllAIBatchAttempt(
                    episode_ordinal=ordinal,
                    episode_id=episode_id,
                    status="EPISODE_FAILED",
                    provider_attempts_before=before,
                    provider_attempts_after=after,
                    failure_codes=("EPISODE_EXECUTION_FAILED",),
                    error_type=type(exc).__name__,
                )
                self._write_manifest(
                    manifest, "RUNNING", accepted, attempts, elapsed()
                )
                continue

            after = self._provider_count(manifest)
            raw_smiles = outcome.canonical_isomeric_smiles
            smiles = raw_smiles.strip() if isinstance(raw_smiles, str) else ""
            gate = dict(outcome.terminal_gate)
            gate_eligible = gate.get("eligible") is True
            failure_codes = tuple(
                str(item) for item in gate.get("failure_codes", [])
            )
            if not smiles:
                status = "TERMINAL_INELIGIBLE"
                failure_codes = tuple(dict.fromkeys((*failure_codes, "EMPTY_FINAL_MOLECULE")))
            elif not gate_eligible:
                status = "TERMINAL_INELIGIBLE"
            elif smiles in {item.canonical_isomeric_smiles for item in accepted}:
                status = "DUPLICATE_FINAL_STRUCTURE"
                failure_codes = ("DUPLICATE_FINAL_STRUCTURE",)
            else:
                artifact_paths, artifact_hashes = self._copy_artifacts(
                    outcome.artifacts,
                    episode_dir=episode_dir,
                    accepted_ordinal=len(accepted) + 1,
                )
                accepted.append(AllAIAcceptedMolecule(
                    ordinal=len(accepted) + 1,
                    episode_id=episode_id,
                    canonical_isomeric_smiles=smiles,
                    terminal_gate=gate,
                    artifacts=artifact_paths,
                    artifact_sha256=artifact_hashes,
                ))
                status = "ACCEPTED"
                failure_codes = ()

            attempts[-1] = AllAIBatchAttempt(
                episode_ordinal=ordinal,
                episode_id=episode_id,
                status=status,
                provider_attempts_before=before,
                provider_attempts_after=after,
                canonical_isomeric_smiles=smiles or None,
                failure_codes=failure_codes,
            )
            current_status = (
                AllAIBatchStatus.COMPLETED.value
                if len(accepted) >= self.config.target_count
                else "RUNNING"
            )
            self._write_manifest(
                manifest, current_status, accepted, attempts, elapsed()
            )

        return self._result(
            AllAIBatchStatus.COMPLETED, accepted, attempts, elapsed(), manifest
        )

    def _load_or_initialize_manifest(self) -> dict[str, Any]:
        config_payload = asdict(self.config)
        config_fingerprint = _fingerprint(config_payload)
        provenance_fingerprint = _fingerprint(self.input_provenance)
        if self.manifest_path.exists():
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if manifest.get("schema_version") != _MANIFEST_SCHEMA:
                raise ValueError("unsupported AllAI batch manifest schema")
            if manifest.get("config_fingerprint") != config_fingerprint:
                raise ValueError("AllAI batch config fingerprint changed on resume")
            if manifest.get("provenance_fingerprint") != provenance_fingerprint:
                raise ValueError("AllAI input provenance fingerprint changed on resume")
            if manifest.get("episode_id_prefix") != self.episode_id_prefix:
                raise ValueError("AllAI episode prefix changed on resume")
            interrupted = False
            for item in manifest.get("attempts", []):
                if item.get("status") == "RUNNING":
                    item["status"] = "INTERRUPTED"
                    item["failure_codes"] = ["INTERRUPTED_EPISODE"]
                    interrupted = True
            if interrupted:
                self._atomic_write(manifest)
            return manifest
        manifest = {
            "schema_version": _MANIFEST_SCHEMA,
            "status": "RUNNING",
            "episode_id_prefix": self.episode_id_prefix,
            "config": config_payload,
            "config_fingerprint": config_fingerprint,
            "input_provenance": self.input_provenance,
            "provenance_fingerprint": provenance_fingerprint,
            "elapsed_seconds": 0.0,
            "provider_attempts": int(self.provider_attempts()),
            "attempts": [],
            "accepted": [],
        }
        self._atomic_write(manifest)
        return manifest

    def _provider_count(self, manifest: Mapping[str, Any]) -> int:
        observed = int(self.provider_attempts())
        persisted = int(manifest.get("provider_attempts", 0))
        count = max(observed, persisted)
        if count < 0:
            raise ValueError("provider_attempts cannot be negative")
        return count

    def _write_manifest(
        self,
        manifest: dict[str, Any],
        status: str,
        accepted: Sequence[AllAIAcceptedMolecule],
        attempts: Sequence[AllAIBatchAttempt],
        elapsed_seconds: float,
    ) -> None:
        manifest.update({
            "status": status,
            "elapsed_seconds": elapsed_seconds,
            "provider_attempts": self._provider_count(manifest),
            "attempts": [item.to_dict() for item in attempts],
            "accepted": [item.to_dict() for item in accepted],
        })
        self._atomic_write(manifest)

    def _atomic_write(self, manifest: Mapping[str, Any]) -> None:
        temporary = self.manifest_path.with_name(self.manifest_path.name + ".tmp")
        temporary.write_text(
            json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self.manifest_path)

    def _finalize(
        self,
        status: AllAIBatchStatus,
        accepted: list[AllAIAcceptedMolecule],
        attempts: list[AllAIBatchAttempt],
        elapsed_seconds: float,
        manifest: dict[str, Any],
    ) -> AllAIBatchResult:
        self._write_manifest(
            manifest, status.value, accepted, attempts, elapsed_seconds
        )
        return self._result(status, accepted, attempts, elapsed_seconds, manifest)

    def _result(
        self,
        status: AllAIBatchStatus,
        accepted: Sequence[AllAIAcceptedMolecule],
        attempts: Sequence[AllAIBatchAttempt],
        elapsed_seconds: float,
        manifest: Mapping[str, Any],
    ) -> AllAIBatchResult:
        return AllAIBatchResult(
            status=status,
            accepted=tuple(accepted),
            attempts=tuple(attempts),
            provider_attempts=self._provider_count(manifest),
            elapsed_seconds=elapsed_seconds,
            manifest_path=self.manifest_path,
        )

    def _copy_artifacts(
        self,
        artifacts: Mapping[str, Path],
        *,
        episode_dir: Path,
        accepted_ordinal: int,
    ) -> tuple[dict[str, str], dict[str, str]]:
        if not artifacts:
            return {}, {}
        accepted_dir = self.output_dir / "accepted"
        accepted_dir.mkdir(exist_ok=True)
        resolved_episode = episode_dir.resolve(strict=True)
        paths: dict[str, str] = {}
        hashes: dict[str, str] = {}
        for name, source_value in sorted(artifacts.items()):
            if not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", name):
                raise ValueError(f"unsafe artifact name: {name!r}")
            source = Path(source_value).resolve(strict=True)
            if not source.is_file() or not source.is_relative_to(resolved_episode):
                raise ValueError("episode artifact must be a file inside its episode directory")
            destination = accepted_dir / f"molecule_{accepted_ordinal:02d}{source.suffix.lower()}"
            source_hash = _sha256(source)
            if destination.exists():
                if _sha256(destination) != source_hash:
                    raise FileExistsError(f"accepted artifact collision: {destination}")
            else:
                shutil.copy2(source, destination)
            paths[name] = str(destination.relative_to(self.output_dir))
            hashes[name] = source_hash
        return paths, hashes


def episode_outcome_from_result(
    result: AllAIEpisodeResult,
    episode_dir: str | Path,
) -> AllAIEpisodeOutcome:
    """Locate the final candidate artifacts for a completed pipeline episode."""

    root = Path(episode_dir)
    smiles = result.final_state.molecule.canonical_smiles
    gate_value = result.final_state.metadata.get("allai_terminal_gate", {})
    gate = dict(gate_value) if isinstance(gate_value, Mapping) else {}
    artifacts: dict[str, Path] = {}
    for round_record in reversed(result.rounds):
        for candidate in reversed(round_record.candidates):
            if (
                candidate.accepted
                and candidate.state is not None
                and candidate.state.molecule.canonical_smiles == smiles
            ):
                candidate_dir = (
                    root
                    / f"round_{round_record.round_index:02d}"
                    / candidate.proposal_id
                )
                for name, filename in (("sdf", "candidate.sdf"), ("pdbqt", "candidate.pdbqt")):
                    path = candidate_dir / filename
                    if path.is_file():
                        artifacts[name] = path
                break
        if artifacts:
            break
    if gate.get("eligible") is True and set(artifacts) != {"sdf", "pdbqt"}:
        raise ValueError("terminal-eligible episode is missing final SDF/PDBQT artifacts")
    return AllAIEpisodeOutcome(
        result=result,
        canonical_isomeric_smiles=smiles,
        terminal_gate=gate,
        artifacts=artifacts,
    )


def _fingerprint(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
