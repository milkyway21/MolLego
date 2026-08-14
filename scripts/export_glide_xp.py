"""Build and validate normalized Glide XP v1 training packages.

Run ``schema`` in ordinary Python to obtain the exact row contract.  A
Schrodinger-licensed extractor should preserve its MAEGZ/Pose Viewer files and
emit one JSON object per row into ``<table>.jsonl``.  ``pack`` validates those
rows and writes the Parquet package without overwriting existing evidence.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from molego.data.glide_xp import (
    GLIDE_XP_SCHEMA_VERSION,
    GlideXPPackage,
    PoseMode,
    required_table_columns,
    required_table_names,
)


def build_schema_document() -> dict[str, Any]:
    """Return the machine-readable contract given to Glide export jobs."""

    required = required_table_names()
    return {
        "schema_version": GLIDE_XP_SCHEMA_VERSION,
        "frame_semantics": "receptor_conformation",
        "coordinate_units": "angstrom",
        "time_units": "ps",
        "direction_convention": "SITE_TO_SUPPORTING_PROTEIN",
        "delta_gscore_semantics": "CHILD_MINUS_PARENT",
        "local_utility_semantics": "NEGATIVE_LOCAL_SCORE_ATTRIBUTION",
        "pose_rank_semantics": "rank_within_receptor_frame_and_ligand_state",
        "pose_policy": {
            "native": PoseMode.NATIVE_SCORE_IN_PLACE.value,
            "trajectory": PoseMode.TRAJECTORY_SCORE_IN_PLACE.value,
            "redocked": PoseMode.XP_REDOCK.value,
            "default_top_k": 5,
        },
        "score_semantics": {
            "gscore_scope": "POSE",
            "pair_energy_inference_forbidden": True,
            "missing_geometry": None,
        },
        "tables": {
            name: {
                "required": name in required,
                "columns": list(columns),
                "jsonl_filename": f"{name}.jsonl",
                "parquet_filename": f"{name}.parquet",
            }
            for name, columns in required_table_columns().items()
        },
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: each row must be a JSON object")
            rows.append(row)
    return rows


def _write_json(value: Any, output: str | None) -> None:
    encoded = json.dumps(value, indent=2, sort_keys=True) + "\n"
    if output is None:
        print(encoded, end="")
        return
    path = Path(output)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(encoded, encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    """Build the standalone Glide XP package CLI parser."""

    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    schema = subparsers.add_parser("schema", help="print the JSON export contract")
    schema.add_argument("--output", help="write to a new file instead of stdout")

    pack = subparsers.add_parser(
        "pack", help="validate normalized JSONL rows and write Parquet tables"
    )
    pack.add_argument("--manifest", required=True, help="Glide XP v1 manifest JSON")
    pack.add_argument(
        "--records-dir", required=True, help="directory containing <table>.jsonl"
    )
    pack.add_argument("--output-dir", required=True, help="new package directory")

    validate = subparsers.add_parser("validate", help="validate a Parquet package")
    validate.add_argument("--package-dir", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute schema, pack or validation without importing Schrodinger APIs."""

    args = build_parser().parse_args(argv)
    if args.command == "schema":
        _write_json(build_schema_document(), args.output)
        return 0
    if args.command == "pack":
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        records_dir = Path(args.records_dir)
        tables = {
            name: _read_jsonl(path)
            for name in required_table_columns()
            if (path := records_dir / f"{name}.jsonl").is_file()
        }
        report = GlideXPPackage.from_records(manifest, tables).validate()
        GlideXPPackage.from_records(manifest, tables).to_directory(args.output_dir)
        _write_json(report.__dict__, None)
        return 0
    report = GlideXPPackage.from_directory(args.package_dir).validate()
    _write_json(report.__dict__, None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
