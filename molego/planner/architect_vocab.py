"""Stable fragment vocabulary used by the Architect Stage-2 model."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Any, Mapping

from rdkit import Chem

from .fragment_vocab import FragmentVocabulary


ARCHITECT_VOCAB_SCHEMA_VERSION = "1.0"


@dataclass(frozen=True)
class ArchitectFragmentToken:
    """One immutable fragment token and its executable attachment topology."""

    token_id: int
    name: str
    smiles: str
    attachment_atoms: tuple[int, ...]
    fusion_edges: tuple[tuple[int, int], ...]


class ArchitectVocabulary:
    """Versioned, hash-addressed vocabulary with dedicated PAD and BOS IDs."""

    pad_id = 0
    bos_id = 1

    def __init__(self, tokens: tuple[ArchitectFragmentToken, ...]) -> None:
        expected_ids = tuple(range(2, len(tokens) + 2))
        actual_ids = tuple(token.token_id for token in tokens)
        if actual_ids != expected_ids:
            raise ValueError("Architect fragment token IDs must be contiguous from 2")
        if len({token.smiles for token in tokens}) != len(tokens):
            raise ValueError("Architect fragment SMILES must be unique")
        self._tokens = tokens
        self._by_id = {token.token_id: token for token in tokens}
        self._by_smiles = {token.smiles: token.token_id for token in tokens}
        self._hash = self._compute_hash(self._manifest_without_hash())

    @classmethod
    def from_fragment_vocabulary(
        cls, vocabulary: FragmentVocabulary
    ) -> "ArchitectVocabulary":
        ordered = sorted(vocabulary.tokens.values(), key=lambda token: token.token_id)
        tokens: list[ArchitectFragmentToken] = []
        for index, source in enumerate(ordered, start=2):
            mol = Chem.MolFromSmiles(source.smiles)
            if mol is None:
                raise ValueError(f"invalid fragment SMILES: {source.smiles}")
            smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
            attachment_atoms = tuple(
                atom.GetIdx()
                for atom in mol.GetAtoms()
                if atom.GetAtomicNum() > 0 and atom.GetNumImplicitHs() > 0
            )
            if not attachment_atoms and mol.GetNumAtoms():
                attachment_atoms = (0,)
            fusion_edges = tuple(sorted(
                tuple(sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())))
                for bond in mol.GetBonds()
                if bond.IsInRing()
            ))
            tokens.append(ArchitectFragmentToken(
                token_id=index,
                name=source.name,
                smiles=smiles,
                attachment_atoms=attachment_atoms,
                fusion_edges=fusion_edges,
            ))
        return cls(tuple(tokens))

    @classmethod
    def from_manifest(cls, manifest: Mapping[str, Any]) -> "ArchitectVocabulary":
        allowed = {"schema_version", "special_tokens", "tokens", "vocabulary_hash"}
        unknown = set(manifest) - allowed
        if unknown:
            raise ValueError(f"unknown Architect vocabulary fields: {sorted(unknown)}")
        if manifest.get("schema_version") != ARCHITECT_VOCAB_SCHEMA_VERSION:
            raise ValueError("unsupported Architect vocabulary schema")
        if manifest.get("special_tokens") != {"PAD": 0, "BOS": 1}:
            raise ValueError("Architect special token IDs are incompatible")
        raw_tokens = manifest.get("tokens")
        if not isinstance(raw_tokens, list):
            raise ValueError("Architect vocabulary tokens must be a list")
        tokens = tuple(
            ArchitectFragmentToken(
                token_id=int(item["token_id"]),
                name=str(item["name"]),
                smiles=str(item["smiles"]),
                attachment_atoms=tuple(int(value) for value in item["attachment_atoms"]),
                fusion_edges=tuple(
                    (int(edge[0]), int(edge[1])) for edge in item["fusion_edges"]
                ),
            )
            for item in raw_tokens
        )
        vocabulary = cls(tokens)
        if manifest.get("vocabulary_hash") != vocabulary.vocabulary_hash:
            raise ValueError("Architect vocabulary hash mismatch")
        return vocabulary

    def __len__(self) -> int:
        return len(self._tokens) + 2

    @property
    def fragment_ids(self) -> tuple[int, ...]:
        return tuple(token.token_id for token in self._tokens)

    @property
    def vocabulary_hash(self) -> str:
        return self._hash

    def token(self, token_id: int) -> ArchitectFragmentToken:
        try:
            return self._by_id[token_id]
        except KeyError as exc:
            raise KeyError(f"unknown Architect fragment token ID: {token_id}") from exc

    def resolve_smiles(self, token_id: int) -> str | None:
        token = self._by_id.get(token_id)
        return token.smiles if token is not None else None

    def id_for_smiles(self, smiles: str) -> int:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError("invalid fragment SMILES")
        canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        try:
            return self._by_smiles[canonical]
        except KeyError as exc:
            raise KeyError(f"fragment is absent from Architect vocabulary: {canonical}") from exc

    def _manifest_without_hash(self) -> dict[str, Any]:
        return {
            "schema_version": ARCHITECT_VOCAB_SCHEMA_VERSION,
            "special_tokens": {"PAD": self.pad_id, "BOS": self.bos_id},
            "tokens": [asdict(token) for token in self._tokens],
        }

    def to_manifest(self) -> dict[str, Any]:
        manifest = self._manifest_without_hash()
        manifest["vocabulary_hash"] = self.vocabulary_hash
        return manifest

    @staticmethod
    def _compute_hash(payload: Mapping[str, Any]) -> str:
        encoded = json.dumps(
            payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()
