#!/usr/bin/env python3
"""MoLego CLI entry point."""

import argparse
from collections.abc import Mapping
from datetime import datetime
import hashlib
import json
import os
import sys
import logging
import time
from pathlib import Path

import torch
from rdkit import Chem

from molego import (
    InteractionWorldModel,
    MolecularPlanner,
    DiffusionGeometricRefiner,
    GeometryEnergyConstraintEngine,
    MolecularValidationSystem,
    MolecularScoringSystem,
    SurrogateAffinityPredictor,
    VinaDockEngine,
    TreeSearchEngine,
    MoLegoTrainer,
    InferencePipeline,
    AutoregressiveDesignPipeline,
)
from molego.utils.logging_utils import get_logger, log_model_summary
from molego.utils.paths import (
    default_data_dir,
    require_registered_experiment,
    resolve_checkpoint_dir,
    resolve_run_dir,
)

logger = get_logger("molego_cli")


def load_config(config_path: str = None) -> dict:
    """Load config from YAML file, falling back to defaults."""
    requested_path = Path(config_path) if config_path else Path("configs/config.yaml")
    if requested_path.exists() and requested_path.name == "config.yaml":
        try:
            from hydra import compose, initialize_config_dir
            from omegaconf import OmegaConf

            with initialize_config_dir(
                version_base=None,
                config_dir=str(requested_path.resolve().parent),
            ):
                composed = compose(config_name=requested_path.stem)
            resolved = OmegaConf.to_container(composed, resolve=True)
            model_group = resolved.pop("model", {})
            if isinstance(model_group, dict):
                resolved.update(model_group)
            logger.info(f"Composed Hydra config from {requested_path}")
            from molego.planner.factory import normalize_stage2_configuration

            return normalize_stage2_configuration(resolved)
        except Exception as error:
            logger.warning(
                f"Failed to compose Hydra config from {requested_path}: {error}; "
                "falling back to legacy defaults"
            )
    default_config = {
        "world_model": {
            "num_atom_types": 100,
            "hidden_dim": 512,
            "num_layers": 8,
            "num_heads": 8,
            "top_n_hotspots": 10,
            "num_fragment_types": 50,
            "max_atoms": 512,
        },
        "planner": {
            "hidden_dim": 512,
            "vocab_size": 200,
            "num_layers": 6,
            "num_heads": 8,
            "max_atoms": 30,
            "max_steps": 50,
        },
        "refiner": {
            "hidden_dim": 256,
            "num_layers": 6,
            "num_heads": 8,
            "num_timesteps": 1000,
            "refine_steps": 10,
        },
        "affinity": {
            "hidden_dim": 256,
            "num_gnn_layers": 4,
            "num_heads": 8,
        },
        "search": {
            "beam_width": 10,
            "max_depth": 20,
            "num_simulations": 100,
            "exploration_constant": 1.41,
            "epsilon_greedy": 0.1,
        },
        "training": {
            "stage1_epochs": 50,
            "stage2_epochs": 30,
            "stage3_epochs": 20,
            "joint_epochs": 5,
            "lr": 1e-4,
            "batch_size": 4,
        },
        "data": {
            "pdbbind_dir": None,
            "crossdocked_dir": None,
            "processed_stage1_dir": "data/processed/PD9E98~1",
            "pocket_cutoff": 10.0,
            "pocket_selection": "pocket2mol_residue10",
            "max_atoms": None,
            "max_pocket_atoms": 2048,
            "query_radius": 6.0,
            "max_query_points": 2048,
            "max_batch_samples": 4,
            "max_batch_atoms": 2048,
            "max_batch_queries": 8192,
        },
        "design": {
            "max_steps": 20,
            "max_active_branches": 8,
            "max_total_proposals": 200,
            "proposals_per_branch": 3,
            "transcript_filename": "generation_trace.jsonl",
            "stage4": {
                "enabled": True,
                "targetdiff_enabled": False,
                "force_field": "MMFF94s",
                "reference_conformers": 50,
            },
        },
        "planner_backend": {
            "name": "local_ar",
            "max_keep": 2,
            "temperature": 1.0,
            "top_p": 0.9,
        },
        "stage2_model": {"name": "legacy_ar"},
        "evaluation": {
            "tools": {
                "rdkit_structure": {"enabled": True, "required": True},
                "rdkit_properties": {"enabled": True, "required": True},
                "geometry_constraints": {"enabled": True, "required": True},
            },
            "tier_budgets": {},
        },
    }

    if config_path and Path(config_path).exists():
        try:
            import yaml
            with open(config_path) as f:
                user_config = yaml.safe_load(f)
            # Recursive merge
            def merge(base, override):
                for k, v in override.items():
                    if isinstance(v, dict) and isinstance(base.get(k), dict):
                        merge(base[k], v)
                    else:
                        base[k] = v
            merge(default_config, user_config)
            logger.info(f"Loaded config from {config_path}")
        except Exception as e:
            logger.warning(f"Failed to load config from {config_path}: {e}, using defaults")

    from molego.planner.factory import normalize_stage2_configuration

    return normalize_stage2_configuration(default_config)


def _resolve_stage1_processed_root(
    requested_data_dir: str | Path, data_config: dict
) -> Path:
    """Prefer an explicit processed root, then the configured Stage 1 root.

    The general ``train --data-dir`` default is the raw PDBbind directory for
    legacy Stage 2/3 commands.  Stage 1, however, must consume the versioned
    processed manifest.  This resolver lets ``train --stage 1`` use the
    configured processed dataset while still honoring an explicit processed
    path supplied by the caller.
    """

    requested = Path(requested_data_dir)
    if (requested / "manifest.jsonl").is_file():
        return requested

    # Only replace the legacy raw-data default.  A different explicit path may
    # be a typo or an incomplete preprocessing run and must fail visibly.
    is_legacy_raw_default = (
        requested.name.casefold() == "pdbbind"
        and requested.parent.name.casefold() == "raw"
    )
    if not is_legacy_raw_default:
        return requested

    configured = data_config.get("processed_stage1_dir")
    if configured:
        configured_path = Path(configured)
        if (configured_path / "manifest.jsonl").is_file():
            return configured_path
    return requested


def _stage_training_config(training_config: dict, stage: int) -> dict:
    """Resolve nested stage YAML while keeping the legacy flat keys working."""

    fallback = {
        1: {"epochs": 50, "lr": 1e-4, "batch_size": 4},
        2: {"epochs": 30, "lr": 5e-5, "batch_size": 2},
        3: {"epochs": 20, "lr": 1e-5, "batch_size": 1},
    }[stage].copy()
    fallback.update(
        {
            "epochs": training_config.get(f"stage{stage}_epochs", fallback["epochs"]),
            "lr": training_config.get("lr", fallback["lr"]),
            "batch_size": training_config.get("batch_size", fallback["batch_size"]),
        }
    )
    nested = training_config.get(f"stage{stage}", {})
    if isinstance(nested, dict):
        fallback.update(nested)
    return fallback


def _amp_dtype_from_precision(precision: object) -> torch.dtype:
    """Map the configured mixed-precision mode to the actual autocast dtype."""

    normalized = str(precision).strip().casefold()
    return torch.bfloat16 if normalized.startswith("bf16") else torch.float16


def _build_evaluation_tools(
    tool_config: dict,
    constraint_engine,
) -> list:
    """Build deterministic evaluation tools from enabled/required settings."""
    from molego.design.evaluation import (
        GeometryConstraintTool,
        RDKitPropertiesTool,
        RDKitStructureTool,
    )

    tools = []
    structure_config = tool_config.get("rdkit_structure", {})
    if structure_config.get("enabled", True):
        tools.append(
            RDKitStructureTool(required=structure_config.get("required", True))
        )
    properties_config = tool_config.get("rdkit_properties", {})
    if properties_config.get("enabled", True):
        tools.append(
            RDKitPropertiesTool(required=properties_config.get("required", True))
        )
    geometry_config = tool_config.get("geometry_constraints", {})
    if geometry_config.get("enabled", True):
        tools.append(
            GeometryConstraintTool(
                constraint_engine,
                required=geometry_config.get("required", True),
            )
        )
    return tools


def build_models(config: dict, device: str = "cuda"):
    """Build all model components."""
    logger.info("Building models...")
    world_model = InteractionWorldModel(**config.get("world_model", {}))
    from molego.planner.factory import build_stage2_model

    stage2_bundle = build_stage2_model(
        config.get("stage2_model"),
        legacy_model_config=config.get("planner", {}),
    )
    planner = stage2_bundle.model
    refiner = DiffusionGeometricRefiner(**config.get("refiner", {}))
    constraint = GeometryEnergyConstraintEngine()
    validator = MolecularValidationSystem()
    scoring = MolecularScoringSystem()
    affinity = SurrogateAffinityPredictor(**config.get("affinity", {}))
    search = TreeSearchEngine(**config.get("search", {}))
    vinadock = VinaDockEngine()

    # Print model summaries
    log_model_summary(world_model, logger)
    log_model_summary(planner, logger)
    log_model_summary(refiner, logger)

    return {
        "world_model": world_model,
        "planner": planner,
        "refiner": refiner,
        "constraint_engine": constraint,
        "validator": validator,
        "scoring": scoring,
        "affinity": affinity,
        "search": search,
        "vinadock": vinadock,
        "stage2_architecture": stage2_bundle.architecture,
        "stage2_vocabulary": stage2_bundle.vocabulary,
        "stage2_backbone_report": stage2_bundle.backbone_report,
    }


def preprocess_stage1(args) -> None:
    """Materialize the ligand-defined Stage 1 training dataset."""

    from molego.data.pdbbind_dataset import PDBbindDataset
    from molego.data.stage1_preprocess import Stage1Preprocessor

    started_at = datetime.now().isoformat(timespec="seconds")
    start = time.perf_counter()
    exp_id = getattr(args, "exp_id", None)
    try:
        config = load_config(args.config)
        data_config = config.get("data", {})
        dataset = PDBbindDataset(
            data_dir=args.data_dir,
            cutoff=float(data_config.get("pocket_cutoff", 10.0)),
            max_atoms=data_config.get("max_pocket_atoms"),
            max_samples=data_config.get("max_samples"),
            grid_spacing=float(data_config.get("grid_spacing", 1.0)),
            grid_padding=float(data_config.get("query_radius", 6.0)),
            max_query_points=int(data_config.get("max_query_points", 2048)),
        )
        summary = Stage1Preprocessor(
            dataset,
            args.output_dir,
            shard_size=int(data_config.get("preprocess_shard_size", 128)),
        ).run(resume=bool(getattr(args, "resume", False)))
        output_dir = Path(args.output_dir)
        evidence = {
            "started_at": started_at,
            "finished_at": datetime.now().isoformat(timespec="seconds"),
            "exp_id": exp_id,
            "completed": True,
            "elapsed_sec": time.perf_counter() - start,
            "output_dir": str(output_dir.resolve()),
            "processed_bytes": sum(
                path.stat().st_size for path in output_dir.rglob("*") if path.is_file()
            ),
            "summary": summary,
        }
        logger.info(f"Stage 1 preprocessing complete: {summary}")
    except Exception as error:
        evidence = {
            "started_at": started_at,
            "finished_at": datetime.now().isoformat(timespec="seconds"),
            "exp_id": exp_id,
            "completed": False,
            "elapsed_sec": time.perf_counter() - start,
            "output_dir": str(Path(args.output_dir).resolve()),
            "error_type": type(error).__name__,
            "error": str(error),
        }
        if exp_id:
            run_dir = resolve_run_dir(exp_id, create=True)
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "preprocess_stage1.json").write_text(
                json.dumps(evidence, indent=2), encoding="utf-8"
            )
        raise
    if exp_id:
        run_dir = resolve_run_dir(exp_id, create=True)
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "preprocess_stage1.json").write_text(
            json.dumps(evidence, indent=2), encoding="utf-8"
        )


def analyze_stage1(args) -> None:
    """Analyze one positioned reference complex with a trained Stage 1 model."""

    from molego.data.interaction_annotations import parse_ligand_file
    from molego.data.pdbbind_dataset import build_stage1_sample
    from molego.data.pocket_geometry import CAVITY_SCHEMA_VERSION
    from molego.world_model.pocket_context import build_pocket_context

    config = load_config(args.config)
    data_config = config.get("data", {})
    device = args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    model = InteractionWorldModel(**config.get("world_model", {})).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if checkpoint.get("schema_version") != CAVITY_SCHEMA_VERSION:
        raise ValueError(
            f"Checkpoint schema {checkpoint.get('schema_version')!r} is incompatible "
            f"with {CAVITY_SCHEMA_VERSION!r}"
        )
    model.load_state_dict(checkpoint["world_model"], strict=True)
    model.stage1_supervision_capabilities = dict(
        checkpoint.get("supervision_capabilities", {})
    )
    model.eval()
    sample = build_stage1_sample(
        args.protein_pdb,
        args.reference_ligand,
        sample_id=args.pocket_id or Path(args.protein_pdb).stem,
        cutoff=float(data_config.get("pocket_cutoff", 10.0)),
        max_atoms=data_config.get("max_pocket_atoms"),
        grid_spacing=float(data_config.get("grid_spacing", 1.0)),
        grid_padding=float(data_config.get("query_radius", 6.0)),
        max_query_points=int(data_config.get("max_query_points", 2048)),
    )
    attachment_point = None
    growth_vector = None
    ligand_coords = None
    ligand_features = None
    if args.current_fragment:
        from molego.data.pocket_geometry import build_ligand_role_features

        fragment_atoms = parse_ligand_file(args.current_fragment)
        if args.attachment_atom is None or args.growth_vector is None:
            raise ValueError(
                "--current-fragment requires --attachment-atom and --growth-vector"
            )
        if not 0 <= args.attachment_atom < len(fragment_atoms):
            raise IndexError("attachment atom is outside the fragment heavy-atom list")
        attachment_point = torch.tensor(
            fragment_atoms[args.attachment_atom].coordinate, dtype=torch.float32
        )
        growth_vector = torch.tensor(args.growth_vector, dtype=torch.float32)
        ligand_coords = torch.tensor(
            [atom.coordinate for atom in fragment_atoms], dtype=torch.float32
        ).unsqueeze(0).to(device)
        ligand_features = build_ligand_role_features(fragment_atoms).unsqueeze(0).to(
            device
        )
    with torch.no_grad():
        output = model(
            sample["atom_types"].unsqueeze(0).to(device),
            sample["coords"].unsqueeze(0).to(device),
            sample["features"].unsqueeze(0).to(device),
            query_coords=sample["query_coords"].unsqueeze(0).to(device),
            query_features=sample["query_features"].unsqueeze(0).to(device),
            ligand_coords=ligand_coords,
            ligand_features=ligand_features,
        )
    capabilities = checkpoint.get("supervision_capabilities", {})
    allowed_outputs = {
        "query_anchor_logits",
        "query_occupancy_logits",
        "query_interaction_logits",
        "query_direction",
        "query_geometry",
    }
    if capabilities.get("interaction_family", False):
        allowed_outputs.add("query_family_logits")
    if capabilities.get("xp_local_utility", False):
        allowed_outputs.update(
            {"query_xp_utility_mean", "query_xp_utility_logvar"}
        )
    if capabilities.get("fragment_state", False):
        allowed_outputs.update(
            {"state_satisfaction_logits", "state_blocked_logits"}
        )
    single_output = {
        key: value[0].cpu()
        for key, value in output.items()
        if key in allowed_outputs
    }
    context = build_pocket_context(
        single_output,
        query_coords=sample["query_coords"],
        query_free_radius=sample["query_features"].squeeze(-1),
        query_boundary_mask=sample["query_boundary_mask"],
        native_occupancy=sample["query_occupancy_labels"],
        protein_coords=sample["coords"],
        residue_indices=sample["residue_indices"],
        residue_metadata=sample["residue_metadata"],
        attachment_point=attachment_point,
        growth_vector=growth_vector,
        top_n=int(config.get("world_model", {}).get("top_n_hotspots", 10)),
        path_neighbor_radius=float(data_config.get("grid_spacing", 1.0)) * 1.1,
    )
    output_dir = Path(args.output_dir) if args.output_dir else (
        resolve_run_dir(args.exp_id, create=True) / "stage1_analysis"
        if args.exp_id
        else Path("results/local_dev/stage1_analysis")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "pocket_context.json").write_text(
        json.dumps(context.to_dict(), indent=2), encoding="utf-8"
    )
    (output_dir / "pocket_report.txt").write_text(
        context.to_english_report(), encoding="utf-8"
    )
    logger.info(f"Pocket context: {output_dir / 'pocket_context.json'}")
    logger.info(f"English report: {output_dir / 'pocket_report.txt'}")


def train(args):
    """Training mode."""
    logger.info("=== MoLego Training ===")
    config = load_config(args.config)

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA not available, falling back to CPU")
        device = "cpu"

    # Dynamically get vocabulary size, overriding config hardcoded value
    from molego.planner.fragment_vocab import FragmentVocabulary
    from molego.planner.fragment_database import build_comprehensive_vocab
    vocab = FragmentVocabulary()
    build_comprehensive_vocab(vocab, generate_conformers=False)
    actual_vocab_size = vocab.size
    config.setdefault("planner", {})["vocab_size"] = actual_vocab_size
    logger.info(f"Vocabulary size: {actual_vocab_size} (overriding config)")

    models = build_models(config, device)

    ckpt_dir = args.checkpoint_dir
    if not ckpt_dir:
        ckpt_dir = str(resolve_checkpoint_dir(getattr(args, "exp_id", None)))

    trainer = MoLegoTrainer(
        world_model=models["world_model"],
        planner=models["planner"],
        refiner=models["refiner"],
        constraint_engine=models["constraint_engine"],
        scoring_system=models["scoring"],
        affinity_predictor=models["affinity"],
        output_dir=ckpt_dir,
        device=device,
        use_wandb=args.wandb,
        use_amp=bool(config.get("mixed_precision", False) and device == "cuda"),
        amp_dtype=_amp_dtype_from_precision(config.get("precision", "16-mixed")),
        grad_clip_norm=float(
            _stage_training_config(config.get("training", {}), args.stage or 1).get(
                "gradient_clip", 1.0
            )
        ),
        warmup_ratio=float(
            _stage_training_config(config.get("training", {}), args.stage or 1).get(
                "warmup_ratio", 0.05
            )
        ),
        early_stopping_patience=int(
            _stage_training_config(config.get("training", {}), args.stage or 1).get(
                "early_stopping_patience", 8
            )
        ),
        weight_decay=float(
            _stage_training_config(config.get("training", {}), args.stage or 1).get(
                "weight_decay", 0.01
            )
        ),
        stage1_loss_weights=_stage_training_config(
            config.get("training", {}), 1
        ).get("loss_weights"),
    )

    logger.info(f"Models built. Total parameters: {sum(p.numel() for p in trainer.world_model.parameters()):,}")
    logger.info(f"Checkpoint dir: {ckpt_dir}")
    logger.info(f"Device: {device}")

    if args.data_dir:
        logger.info(f"Data directory: {args.data_dir}")
        data_config = config.get("data", {})
        training_config = config.get("training", {})
        stage = args.stage if args.stage is not None else 1
        stage_config = _stage_training_config(training_config, stage)
        batch_size = int(stage_config["batch_size"])
        num_workers = int(data_config.get("num_workers", 0))
        max_samples = data_config.get("max_samples")
        from torch.utils.data import DataLoader

        if stage == 2 and models["stage2_architecture"] == "architect":
            from molego.data.architect_stage2 import (
                build_architect_stage2_dataset,
                collate_architect_stage2,
            )
            from molego.training.architect_stage2 import (
                ArchitectStage2Trainer,
                save_architect_delta_checkpoint,
            )

            architect_vocab = models["stage2_vocabulary"]
            if architect_vocab is None:
                raise RuntimeError("Architect vocabulary was not constructed")
            stage1_trained = False
            stage1_supervision_capabilities: dict[str, bool] = {}
            if args.stage1_checkpoint:
                stage1_checkpoint = torch.load(
                    args.stage1_checkpoint, map_location="cpu", weights_only=True
                )
                if not isinstance(stage1_checkpoint, dict) or not isinstance(
                    stage1_checkpoint.get("world_model"), dict
                ):
                    raise ValueError("Stage-1 checkpoint has no world_model state")
                models["world_model"].load_state_dict(
                    stage1_checkpoint["world_model"], strict=True
                )
                stage1_supervision_capabilities = dict(
                    stage1_checkpoint.get("supervision_capabilities", {})
                )
                stage1_trained = True
            train_dataset = build_architect_stage2_dataset(
                args.data_dir,
                vocabulary=architect_vocab,
                replacement_atomic_nums=models["planner"].replacement_atomic_nums,
            )
            dataloader = DataLoader(
                train_dataset,
                batch_size=batch_size,
                shuffle=True,
                collate_fn=collate_architect_stage2,
                num_workers=num_workers,
            )
            architect_trainer = ArchitectStage2Trainer(
                world_model=models["world_model"],
                planner=models["planner"],
                device=device,
                learning_rate=float(stage_config["lr"]),
                weight_decay=float(stage_config.get("weight_decay", 0.01)),
                gradient_clip=float(stage_config.get("gradient_clip", 1.0)),
                stage1_trained=stage1_trained,
                allow_untrained_stage1=bool(args.allow_untrained_stage1),
            )
            final_metrics = None
            for epoch in range(int(stage_config["epochs"])):
                for batch in dataloader:
                    final_metrics = architect_trainer.train_batch(batch)
                logger.info(
                    f"Architect epoch {epoch + 1}/{stage_config['epochs']}: "
                    f"{final_metrics}"
                )
            checkpoint_path = Path(ckpt_dir) / "architect_delta.pt"
            stage2_config = config.get("stage2_model", {})
            save_architect_delta_checkpoint(
                checkpoint_path,
                world_model=models["world_model"],
                planner=models["planner"],
                vocabulary=architect_vocab,
                stage1_trained=stage1_trained,
                official_checkpoint_path=stage2_config.get(
                    "official_checkpoint_path"
                ),
                mapping_report=models["stage2_backbone_report"],
                metadata={
                    "scientific_supervision": False,
                    "label_source": "architect_executable_fixture",
                    "stage1_supervision_capabilities": (
                        stage1_supervision_capabilities
                    ),
                    "final_metrics": final_metrics,
                },
            )
            logger.info(f"Architect delta checkpoint: {checkpoint_path}")
        elif stage == 2:
            # Stage 2: Stage2DatasetV2 (fragment sequence -> AR Planner training)
            from molego.data.stage2_dataset import build_stage2_dataset, collate_stage2
            train_dataset = build_stage2_dataset(
                args.data_dir,
                fragment_vocab_size=max(119, vocab.size),
            )
            logger.info(f"Loaded {len(train_dataset)} Stage2 training samples")
            dataloader = DataLoader(
                train_dataset,
                batch_size=batch_size,
                shuffle=True,
                collate_fn=collate_stage2,
                num_workers=num_workers,
            )
            trainer.train_stage2(
                dataloader,
                epochs=int(stage_config["epochs"]),
                lr=float(stage_config["lr"]),
            )
        elif stage == 3:
            # Stage 3: Diffusion Refiner training
            from molego.data.pdbbind_dataset import PDBbindDataset, collate_variable_length
            train_dataset = PDBbindDataset(
                data_dir=args.data_dir,
                cutoff=data_config.get("pocket_cutoff", 10.0),
                max_atoms=data_config.get("max_pocket_atoms"),
                max_samples=max_samples,
            )
            logger.info(f"Loaded {len(train_dataset)} training samples for Stage 3")
            dataloader = DataLoader(
                train_dataset,
                batch_size=batch_size,
                shuffle=True,
                collate_fn=collate_variable_length,
                num_workers=num_workers,
            )
            trainer.train_stage3(
                dataloader,
                epochs=int(stage_config["epochs"]),
                lr=float(stage_config["lr"]),
            )
        else:
            # Stage 1 trains only from a versioned processed manifest so that
            # failures and train/validation splits are auditable.
            from molego.data.pdbbind_dataset import collate_variable_length
            from molego.data.stage1_preprocess import (
                PocketBudgetBatchSampler,
                ProcessedStage1Dataset,
            )

            requested_root = Path(args.data_dir)
            processed_root = _resolve_stage1_processed_root(
                requested_root,
                data_config,
            )
            if processed_root != requested_root:
                logger.info(
                    "Resolved Stage 1 processed dataset from config: "
                    f"{processed_root}"
                )
            if not (processed_root / "manifest.jsonl").is_file():
                raise FileNotFoundError(
                    "Stage 1 requires a processed dataset manifest. Run "
                    "`python scripts/main.py preprocess-stage1 --data-dir "
                    "data/raw/PDBBIND --output-dir data/processed/PD9E98~1` first."
                )
            train_dataset = ProcessedStage1Dataset(processed_root, split="train")
            val_dataset = ProcessedStage1Dataset(processed_root, split="validation")
            glide_xp_package = data_config.get("glide_xp_package")
            if glide_xp_package:
                from molego.data.glide_xp import GlideXPPackage
                from molego.data.glide_xp_supervision import (
                    GlideXPSupervisedDataset,
                )

                package = GlideXPPackage.from_directory(glide_xp_package)
                mapping_radius = float(
                    data_config.get("glide_xp_mapping_radius_A", 1.25)
                )
                require_coverage = bool(
                    data_config.get("glide_xp_require_coverage", False)
                )
                train_dataset = GlideXPSupervisedDataset(
                    train_dataset,
                    package,
                    mapping_radius_A=mapping_radius,
                    require_coverage=require_coverage,
                )
                val_dataset = GlideXPSupervisedDataset(
                    val_dataset,
                    package,
                    mapping_radius_A=mapping_radius,
                    require_coverage=require_coverage,
                )
                logger.info(
                    "Enabled validated Glide XP supervision: train=%s val=%s",
                    train_dataset.coverage,
                    val_dataset.coverage,
                )
            logger.info(f"Loaded {len(train_dataset)} training samples for Stage 1")
            batch_sampler = PocketBudgetBatchSampler(
                train_dataset,
                max_samples=int(data_config.get("max_batch_samples", batch_size)),
                max_atoms=int(data_config.get("max_batch_atoms", 2048)),
                max_queries=int(data_config.get("max_batch_queries", 8192)),
                shuffle=True,
                seed=int(config.get("seed", 42)),
            )
            val_batch_sampler = PocketBudgetBatchSampler(
                val_dataset,
                max_samples=int(data_config.get("max_batch_samples", batch_size)),
                max_atoms=int(data_config.get("max_batch_atoms", 2048)),
                max_queries=int(data_config.get("max_batch_queries", 8192)),
                shuffle=False,
                seed=int(config.get("seed", 42)),
            )
            dataloader = DataLoader(
                train_dataset,
                batch_sampler=batch_sampler,
                collate_fn=collate_variable_length,
                num_workers=num_workers,
                pin_memory=device == "cuda",
                persistent_workers=num_workers > 0,
            )
            val_dataloader = DataLoader(
                val_dataset,
                batch_sampler=val_batch_sampler,
                collate_fn=collate_variable_length,
                num_workers=num_workers,
                pin_memory=device == "cuda",
                persistent_workers=num_workers > 0,
            )
            trainer.train_stage1(
                dataloader,
                epochs=int(stage_config["epochs"]),
                lr=float(stage_config["lr"]),
                val_dataloader=val_dataloader,
            )
    else:
        logger.info("No data directory specified. Use --data-dir to start training.")


def infer(args):
    """Inference mode."""
    logger.info("=== MoLego Inference ===")
    config = load_config(args.config)

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA not available, falling back to CPU")
        device = "cpu"

    models = build_models(config, device)

    pipeline = InferencePipeline(
        world_model=models["world_model"],
        planner=models["planner"],
        refiner=models["refiner"],
        constraint_engine=models["constraint_engine"],
        validator=models["validator"],
        scoring=models["scoring"],
        affinity_predictor=models["affinity"],
        tree_search=models["search"],
        vinadock=models.get("vinadock"),
        device=device,
    )

    # Load checkpoint if available
    if args.checkpoint and Path(args.checkpoint).exists():
        checkpoint = torch.load(args.checkpoint, map_location=device)
        if "world_model" in checkpoint:
            models["world_model"].load_state_dict(checkpoint["world_model"])
        if "planner" in checkpoint:
            models["planner"].load_state_dict(checkpoint["planner"])
        if "refiner" in checkpoint:
            models["refiner"].load_state_dict(checkpoint["refiner"])
        logger.info(f"Loaded checkpoint from {args.checkpoint}")

    logger.info(f"Pipeline built. Device: {device}")

    if args.pocket_pdb:
        logger.info(f"Processing pocket: {args.pocket_pdb}")
        pocket_path = Path(args.pocket_pdb)
        if pocket_path.suffix == ".pt":
            pocket_data = torch.load(str(pocket_path), map_location=device, weights_only=False)
            logger.info(f"Loaded pocket data from {pocket_path}")
        elif pocket_path.suffix in (".pdb", ".pdbqt"):
            pocket_data = _parse_pdb_pocket(str(pocket_path), cutoff=config.get("data", {}).get("pocket_cutoff", 10.0))
            logger.info(f"Parsed {pocket_data['coords'].shape[0]} pocket atoms from {pocket_path}")
        else:
            logger.error(f"Unsupported pocket file format: {pocket_path.suffix}")
            return

        # Extract tensors from pocket_data dict
        atom_types = pocket_data.get("atom_types", pocket_data.get("types"))
        coords = pocket_data["coords"]
        features = pocket_data["features"]
        mask = pocket_data.get("mask")
        if mask is None:
            mask = torch.ones(atom_types.shape[0], dtype=torch.bool)

        results = pipeline.run(
            atom_types=atom_types,
            coords=coords,
            features=features,
            mask=mask,
            num_molecules=args.num_molecules,
            temperature=args.temperature,
        )
        for i, mol in enumerate(results):
            smiles = getattr(mol, "smiles", str(mol))
            logger.info(f"Molecule {i+1}: {smiles}")
    else:
        logger.info("No pocket PDB specified. Use --pocket-pdb to run inference.")


def design(args):
    """Run the model-independent autoregressive design episode."""
    logger.info("=== MoLego Design ===")
    config = load_config(args.config)
    if args.design_mode == "allai":
        return _design_allai(args, config)
    backend_config = config.get("planner_backend", {})
    if backend_config.get("name", "local_ar") != "local_ar":
        raise ValueError(
            "The CLI currently supports local_ar only; API transports must be "
            "injected through APIPlannerBackend in application code"
        )

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA not available, falling back to CPU")
        device = "cpu"

    from molego.inference.design_pipeline import (
        make_architect_backend_factory,
        make_local_ar_backend_factory,
    )
    from molego.constructor.structure_refiner import Stage4RefinementConfig
    from molego.planner.fragment_database import build_comprehensive_vocab
    from molego.planner.fragment_vocab import FragmentVocabulary

    vocab = FragmentVocabulary()
    build_comprehensive_vocab(vocab, generate_conformers=False)
    config.setdefault("planner", {})["vocab_size"] = vocab.size
    models = build_models(config, device)

    if args.checkpoint and models["stage2_architecture"] == "architect":
        from molego.training.architect_stage2 import (
            load_architect_delta_checkpoint,
        )

        load_report = load_architect_delta_checkpoint(
            args.checkpoint,
            planner=models["planner"],
            vocabulary=models["stage2_vocabulary"],
            world_model=models["world_model"],
        )
        metadata = load_report.get("metadata", {})
        if isinstance(metadata, Mapping):
            models["world_model"].stage1_supervision_capabilities = dict(
                metadata.get("stage1_supervision_capabilities", {})
            )
        logger.info(f"Loaded Architect delta checkpoint from {args.checkpoint}")
    elif args.checkpoint:
        checkpoint_path = Path(args.checkpoint)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=True
        )
        for name in ("world_model", "planner"):
            if name in checkpoint:
                models[name].load_state_dict(checkpoint[name])
        models["world_model"].stage1_supervision_capabilities = dict(
            checkpoint.get("supervision_capabilities", {})
        )
        logger.info(f"Loaded checkpoint from {checkpoint_path}")
    else:
        logger.warning(
            "No checkpoint supplied; outputs are integration diagnostics, not "
            "scientific design results"
        )

    pocket_path = Path(args.pocket_pdb)
    if args.reference_ligand:
        if pocket_path.suffix.lower() not in (".pdb", ".pdbqt"):
            raise ValueError(
                "--reference-ligand requires a protein PDB/PDBQT input"
            )
        from molego.data.pdbbind_dataset import build_stage1_sample

        pocket_data = build_stage1_sample(
            pocket_path,
            args.reference_ligand,
            sample_id=args.pocket_id or pocket_path.stem,
            cutoff=float(config.get("data", {}).get("pocket_cutoff", 10.0)),
            max_atoms=config.get("data", {}).get("max_pocket_atoms"),
            grid_spacing=float(config.get("data", {}).get("grid_spacing", 1.0)),
            grid_padding=float(config.get("data", {}).get("query_radius", 6.0)),
            max_query_points=int(
                config.get("data", {}).get("max_query_points", 2048)
            ),
        )
    elif pocket_path.suffix == ".pt":
        pocket_data = torch.load(
            pocket_path, map_location=device, weights_only=False
        )
        if not all(
            key in pocket_data for key in ("query_coords", "query_features")
        ):
            raise ValueError(
                "A .pt design pocket must contain ligand-defined query_coords "
                "and query_features"
            )
    elif pocket_path.suffix.lower() in (".pdb", ".pdbqt"):
        raise ValueError(
            "Ligand-defined design requires --reference-ligand with a PDB/PDBQT "
            "protein, or a .pt pocket containing ligand-defined queries"
        )
    else:
        raise ValueError(f"Unsupported pocket file format: {pocket_path.suffix}")

    atom_types = pocket_data.get("atom_types", pocket_data.get("types"))
    if atom_types is None:
        raise ValueError("Pocket data requires atom_types or types")
    coords = pocket_data["coords"]
    features = pocket_data["features"]
    mask = pocket_data.get("mask")

    tool_config = config.get("evaluation", {}).get("tools", {})
    tools = _build_evaluation_tools(tool_config, models["constraint_engine"])

    design_config = config.get("design", {})
    stage4_config = Stage4RefinementConfig.from_mapping(
        design_config.get("stage4", {})
    )
    episode_dir = (
        resolve_run_dir(args.exp_id, create=True)
        / "episodes"
        / args.episode_id
    )
    models["planner"].to(device).eval()
    if models["stage2_architecture"] == "architect":
        backend_factory = make_architect_backend_factory(
            planner=models["planner"],
            vocabulary=models["stage2_vocabulary"],
            temperature=backend_config.get("temperature", 1.0),
            top_p=backend_config.get("top_p", 0.9),
            max_keep=backend_config.get("max_keep", 2),
        )
    else:
        backend_factory = make_local_ar_backend_factory(
            planner=models["planner"],
            fragment_vocab=vocab,
            temperature=backend_config.get("temperature", 1.0),
            top_p=backend_config.get("top_p", 0.9),
            max_keep=backend_config.get("max_keep", 2),
        )
    pipeline = AutoregressiveDesignPipeline(
        world_model=models["world_model"],
        backend_factory=backend_factory,
        evaluation_tools=tools,
        device=device,
        max_steps=design_config.get("max_steps", 20),
        max_active_branches=design_config.get("max_active_branches", 8),
        max_total_proposals=design_config.get("max_total_proposals", 200),
        proposals_per_branch=design_config.get("proposals_per_branch", 3),
        tier_budgets=config.get("evaluation", {}).get("tier_budgets", {}),
        transcript_filename=design_config.get(
            "transcript_filename", "generation_trace.jsonl"
        ),
        stage4_config=stage4_config,
    )
    episode = pipeline.run(
        atom_types=atom_types,
        coords=coords,
        features=features,
        mask=mask,
        initial_smiles=args.initial_smiles,
        pocket_id=args.pocket_id or pocket_path.stem,
        episode_id=args.episode_id,
        output_dir=episode_dir,
        pocket_atom_numbers=pocket_data.get("atomic_numbers"),
        pocket_refinement_features=pocket_data.get("refinement_features"),
        query_coords=pocket_data.get("query_coords"),
        query_features=pocket_data.get("query_features"),
        query_mask=pocket_data.get("query_mask"),
    )
    logger.info(f"Episode status: {episode.status}")
    logger.info(
        f"Transcript: {episode_dir / design_config.get('transcript_filename', 'generation_trace.jsonl')}"
    )
    for index, state in enumerate(episode.terminal_states, start=1):
        logger.info(
            f"Terminal branch {index}: {state.molecule.canonical_smiles}"
        )


def _resolve_allai_batch_dir(exp_id: str | None, episode_id: str) -> Path:
    """Return a registered EXP directory or the explicit local-dev fallback."""

    if exp_id:
        require_registered_experiment(exp_id)
        run_root = resolve_run_dir(exp_id, create=True)
    else:
        run_root = Path("results/local_dev/allai")
    return run_root / "batches" / episode_id


def _load_allai_resume_payload(episode_dir: str | Path) -> dict[str, object]:
    """Load the last selected AllAI state for an interrupted episode.

    The persisted trace intentionally stores a molecule snapshot rather than a
    full ``DesignState``.  The pipeline recreates the immutable pocket context
    from the original inputs and replaces only the selected molecule here.
    """

    from molego.design.protocol import MoleculeSnapshot

    root = Path(episode_dir).expanduser().resolve(strict=True)
    trace_path = root / "generation_trace.jsonl"
    if not trace_path.is_file():
        raise FileNotFoundError(f"resume trace does not exist: {trace_path}")
    records: list[dict[str, object]] = []
    for line in trace_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        if isinstance(payload, dict):
            records.append(payload)
    if not records:
        raise ValueError("resume trace contains no completed AllAI round")
    record = records[-1]
    round_index = record.get("round_index")
    if not isinstance(round_index, int) or round_index < 1:
        raise ValueError("resume trace has no valid round index")
    selected_id = record.get("selected_proposal_id")
    if not isinstance(selected_id, str) or not selected_id:
        raise ValueError("resume trace has no selected proposal")
    candidates = record.get("candidates")
    if not isinstance(candidates, list):
        raise ValueError("resume trace has no candidate list")
    selected = next(
        item for item in candidates
        if isinstance(item, dict) and item.get("proposal_id") == selected_id
    )
    snapshot_data = selected.get("reconstructed_structure")
    if not isinstance(snapshot_data, dict):
        raise ValueError("selected resume candidate has no structure snapshot")
    snapshot = MoleculeSnapshot.from_dict(snapshot_data)
    proposal = record.get("proposal")
    if not isinstance(proposal, dict) or not isinstance(proposal.get("actions"), list):
        raise ValueError("resume trace has no proposal actions")
    action = next(
        item for item in proposal["actions"]
        if isinstance(item, dict) and item.get("proposal_id") == selected_id
    )
    placement = action.get("placement_hint")
    if not isinstance(placement, dict):
        raise ValueError("selected resume action has no placement hint")
    origin = placement.get("target_xyz", [])
    direction = placement.get("direction", [])
    if (
        not isinstance(origin, list) or len(origin) != 3
        or not isinstance(direction, list) or len(direction) != 3
    ):
        raise ValueError("selected resume action has invalid growth geometry")
    report = selected.get("report", {})
    if not isinstance(report, dict):
        report = {}
    last_action = json.dumps({
        "proposal_id": selected_id,
        "operation": action.get("operation"),
        "fragment_smiles": action.get("fragment_smiles"),
        "parent_atom": action.get("parent_atom"),
        "target_residue_ids": placement.get("target_residue_ids", []),
        "phase": action.get("metadata", {}).get("phase", "MAIN_CHAIN")
        if isinstance(action.get("metadata"), dict) else "MAIN_CHAIN",
    }, ensure_ascii=False, separators=(",", ":"))
    return {
        "episode_dir": root,
        "round_index": round_index,
        "molecule": snapshot,
        "report": report,
        "growth_origin": tuple(float(value) for value in origin),
        "growth_direction": tuple(float(value) for value in direction),
        "last_selected_action": last_action,
    }


def _design_allai(args, config):
    """Run the AI-owned branch without constructing learned Stage 1/2/3 models."""

    batch_dir = _resolve_allai_batch_dir(args.exp_id, args.episode_id)
    protein_pdb, reference_ligand, input_provenance = _resolve_allai_inputs(args)
    if args.initial_smiles:
        raise ValueError(
            "AllAI requires positioned --seed-ligand instead of --initial-smiles"
        )
    if args.objective_mode == "custom" and not args.custom_objective:
        raise ValueError("custom objective mode requires --custom-objective")
    if sum(bool(value) for value in (
        args.ai_codex_cli,
        args.ai_responses_websocket,
        args.ai_background,
        args.ai_stream,
    )) > 1:
        raise ValueError(
            "--ai-codex-cli, --ai-responses-websocket, --ai-background and "
            "--ai-stream are mutually exclusive"
        )

    from molego.inference.allai_pipeline import (
        AllAIDesignConfig,
        AllAIDesignPipeline,
        DeterministicAllAIMockTransport,
    )
    from molego.design.allai_metrics import AllAITerminalGateConfig
    from molego.inference.allai_batch import (
        AllAIBatchConfig,
        AllAIBatchRunner,
        episode_outcome_from_result,
    )
    from molego.constructor.structure_refiner import Stage4RefinementConfig
    from molego.constructor.constraint_engine import (
        ConstraintConfig,
        GeometryEnergyConstraintEngine,
    )
    from molego.planner.openai_transport import OpenAICompatibleTransport
    from molego.planner.codex_cli_transport import CodexCLITransport
    from molego.planner.responses_websocket import ResponsesWebSocketTransport

    allai_config = config.get("design", {}).get("allai", {})
    terminal_gate_mapping = allai_config.get("terminal_gate", {})
    if not isinstance(terminal_gate_mapping, dict):
        terminal_gate_mapping = {}
    terminal_gate_config = AllAITerminalGateConfig(
        vina_max_worsening=float(
            terminal_gate_mapping.get("vina_max_worsening", 1.0)
        ),
        composite_min_inclusive=float(
            terminal_gate_mapping.get("composite_min_inclusive", 0.55)
        ),
    )
    runtime_config = AllAIDesignConfig(
        min_rounds=int(allai_config.get("min_rounds", 4)),
        max_rounds=int(allai_config.get("max_rounds", 8)),
        pocket_cutoff_A=float(allai_config.get("pocket_cutoff_A", 10.0)),
        scoring_backend=args.pose_scoring_backend
        or str(allai_config.get("scoring_backend", "vina_fixed")),
        stage3_growth_repair_enabled=bool(
            allai_config.get("stage3_growth_repair_enabled", True)
        ),
        stage4_enabled=(
            bool(allai_config.get("stage4_enabled", False))
            and not args.disable_stage4
        ),
        targetdiff_enabled=bool(allai_config.get("targetdiff_enabled", False)),
        reference_conformers=int(allai_config.get("reference_conformers", 20)),
        vina_box_padding_A=float(allai_config.get("vina_box_padding_A", 12.0)),
        vina_box_minimum_size_A=float(
            allai_config.get("vina_box_minimum_size_A", 20.0)
        ),
        response_retries=int(allai_config.get("response_retries", 1)),
        sidechain_enabled=bool(allai_config.get("sidechain_enabled", True)),
        sidechain_max_additions=int(allai_config.get("sidechain_max_additions", 8)),
        sidechain_ingress_enabled=bool(
            allai_config.get("sidechain_ingress_enabled", True)
        ),
        sidechain_ingress_step_A=float(
            allai_config.get("sidechain_ingress_step_A", 0.50)
        ),
        sidechain_ingress_max_distance_A=float(
            allai_config.get("sidechain_ingress_max_distance_A", 6.00)
        ),
        sidechain_ingress_clearance_A=float(
            allai_config.get("sidechain_ingress_clearance_A", 0.30)
        ),
        terminal_gate=terminal_gate_config,
    )
    if args.allai_mock:
        logger.warning(
            "Using deterministic AllAI mock transport; outputs are engineering "
            "fixtures and not scientific designs"
        )
        transport = DeterministicAllAIMockTransport()
        provider_attempts = lambda: 0
    else:
        if not args.ai_model:
            raise ValueError("AllAI provider mode requires --ai-model")
        _configure_api_key(args.ai_api_key_env, args.ai_auth_json)
        persisted_attempts = _persisted_provider_attempts(batch_dir)
        if args.ai_codex_cli:
            if args.ai_codex_home is None:
                raise ValueError("--ai-codex-cli requires --ai-codex-home")
            codex_home = Path(args.ai_codex_home).expanduser().resolve(strict=True)
            codex_workdir = codex_home / "workspace"
            codex_workdir.mkdir(parents=True, exist_ok=True)
            transport = CodexCLITransport(
                codex_executable=args.ai_codex_executable,
                codex_home=codex_home,
                workdir=codex_workdir,
                expected_base_url=args.ai_base_url,
                expected_model=args.ai_model,
                timeout_seconds=float(args.ai_codex_timeout_seconds),
                max_wire_attempts=int(args.max_provider_calls),
                initial_wire_attempts=persisted_attempts,
                resume_thread_id=args.ai_codex_resume_thread,
            )
        else:
            transport_type = (
                ResponsesWebSocketTransport
                if args.ai_responses_websocket
                else OpenAICompatibleTransport
            )
            transport_kwargs = {
                "base_url": args.ai_base_url,
                "model": args.ai_model,
                "api_key_env": args.ai_api_key_env,
                "timeout_seconds": float(args.ai_timeout_seconds),
                "max_retries": 1,
                "allow_insecure_http": args.ai_allow_insecure_http,
                "reasoning_effort": args.ai_reasoning_effort,
                "max_output_tokens": args.ai_max_output_tokens,
                "max_wire_attempts": int(args.max_provider_calls),
                "initial_wire_attempts": persisted_attempts,
            }
            if not args.ai_responses_websocket:
                transport_kwargs.update({
                    "allow_chat_fallback": (
                        not args.no_chat_fallback
                        and not args.ai_background
                        and not args.ai_stream
                    ),
                    "background": args.ai_background,
                    "stream": args.ai_stream,
                    "background_max_wait_seconds": float(
                        args.ai_background_max_wait_seconds
                    ),
                })
            transport = transport_type(**transport_kwargs)
        provider_attempts = lambda: transport.wire_attempt_count

    objective_descriptions = {
        "reference_druglike": (
            "Design a drug-like molecule expected to outperform the learn-only "
            "reference under the same fixed-pose evidence, without copying it."
        ),
        "high_affinity": (
            "Prioritize high-affinity fixed-pose interaction evidence while "
            "retaining deterministic chemistry and geometry validity."
        ),
        "custom": args.custom_objective or "",
    }
    objective = {
        "mode": args.objective_mode,
        "description": objective_descriptions[args.objective_mode],
        "custom_requirements": args.custom_objective or "",
        "decision_owner": "AI",
        "scientific_claim_policy": "scores_are_evidence_not_measured_affinity",
    }
    stage4_mapping = dict(config.get("design", {}).get("stage4", {}))
    stage4_mapping.update({
        "targetdiff_enabled": runtime_config.targetdiff_enabled,
        "reference_conformers": runtime_config.reference_conformers,
    })
    pipeline = AllAIDesignPipeline(
        transport=transport,
        config=runtime_config,
        stage4_config=Stage4RefinementConfig.from_mapping(stage4_mapping),
        stage3_constraint_engine=GeometryEnergyConstraintEngine(
            ConstraintConfig(**config.get("constraint", {}))
        ),
    )
    if args.resume_episode_dir:
        resume = _load_allai_resume_payload(args.resume_episode_dir)
        resumed_result = pipeline.run(
            protein_pdb=protein_pdb,
            reference_ligand=reference_ligand,
            seed_ligand=args.seed_ligand,
            receptor_pdbqt=args.receptor_pdbqt,
            episode_id=args.episode_id,
            output_dir=resume["episode_dir"],
            objective=objective,
            fragment_guidance=args.fragment_guidance,
            avoid_canonical_smiles=(),
            batch_seed=args.batch_seed,
            episode_ordinal=1,
            resume_molecule=resume["molecule"],
            resume_round_index=int(resume["round_index"]),
            resume_current_report=resume["report"],
            resume_growth_origin=resume["growth_origin"],
            resume_growth_direction=resume["growth_direction"],
            resume_last_selected_action=str(resume["last_selected_action"]),
        )
        logger.info(
            "Resumed AllAI episode status: %s; rounds=%d; final=%s",
            resumed_result.status,
            resumed_result.rounds_completed,
            resumed_result.final_state.molecule.canonical_smiles,
        )
        return resumed_result
    input_provenance.update({
        "seed_ligand": _optional_file_provenance(args.seed_ligand),
        "receptor_pdbqt": _optional_file_provenance(args.receptor_pdbqt),
        "pose_scoring_backend": runtime_config.scoring_backend,
        "stage3_growth_repair_enabled": (
            runtime_config.stage3_growth_repair_enabled
        ),
        "stage4_enabled": runtime_config.stage4_enabled,
        "provider": {
            "base_url": args.ai_base_url if not args.allai_mock else "mock",
            "model": args.ai_model if not args.allai_mock else "deterministic-mock",
            "wire_api": (
                "codex_cli_http_responses"
                if args.ai_codex_cli
                else (
                    "responses_websocket"
                    if args.ai_responses_websocket
                    else (
                        "responses_background"
                        if args.ai_background
                        else (
                            "responses_stream"
                            if args.ai_stream
                            else (
                                "responses"
                                if args.no_chat_fallback
                                else "responses_then_optional_chat"
                            )
                        )
                    )
                )
            ),
            "reasoning_effort": args.ai_reasoning_effort,
            "max_output_tokens": args.ai_max_output_tokens,
        },
    })

    def run_episode(episode_id, episode_dir, avoid_smiles, batch_seed, episode_ordinal):
        episode_result = pipeline.run(
            protein_pdb=protein_pdb,
            reference_ligand=reference_ligand,
            seed_ligand=args.seed_ligand,
            receptor_pdbqt=args.receptor_pdbqt,
            episode_id=episode_id,
            output_dir=episode_dir,
            objective=objective,
            fragment_guidance=args.fragment_guidance,
            avoid_canonical_smiles=avoid_smiles,
            batch_seed=batch_seed,
            episode_ordinal=episode_ordinal,
        )
        return episode_outcome_from_result(episode_result, episode_dir)

    batch_result = AllAIBatchRunner(
        config=AllAIBatchConfig(
            target_count=int(args.target_count),
            batch_seed=int(args.batch_seed),
            max_episodes=int(args.max_episodes),
            max_provider_calls=int(args.max_provider_calls),
            max_wall_seconds=float(args.max_wall_hours) * 60.0 * 60.0,
        ),
        output_dir=batch_dir,
        episode_id_prefix=args.episode_id,
        input_provenance=input_provenance,
        episode_factory=run_episode,
        provider_attempts=provider_attempts,
    ).run()
    logger.info("AllAI batch status: %s", batch_result.status.value)
    logger.info(
        "Accepted unique molecules: %d/%d",
        len(batch_result.accepted),
        args.target_count,
    )
    logger.info("Provider wire attempts: %d", batch_result.provider_attempts)
    if not args.allai_mock and getattr(transport, "background_poll_count", 0):
        logger.info(
            "Provider background polls: %d", transport.background_poll_count
        )
    if not args.allai_mock and transport.request_log:
        logger.info(
            "Provider request evidence: %s",
            json.dumps(transport.request_log[-3:], sort_keys=True),
        )
    logger.info("AllAI batch manifest: %s", batch_result.manifest_path)
    for molecule in batch_result.accepted:
        logger.info(
            "Accepted molecule %02d: %s",
            molecule.ordinal,
            molecule.canonical_isomeric_smiles,
        )
    return batch_result


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _optional_file_provenance(value):
    if value is None:
        return None
    path = Path(value).expanduser().resolve(strict=True)
    return {"path": str(path), "sha256": _file_sha256(path)}


def _resolve_allai_inputs(args):
    selector_used = args.diffdynamic_data_root is not None
    explicit_used = args.pocket_pdb is not None or args.reference_ligand is not None
    if selector_used and explicit_used:
        raise ValueError(
            "DiffDynamic selector and explicit --pocket-pdb/--reference-ligand are mutually exclusive"
        )
    if selector_used:
        from molego.data.diffdynamic_selection import resolve_diffdynamic_pocket

        selection = resolve_diffdynamic_pocket(
            data_root=args.diffdynamic_data_root,
            split=args.dataset_split,
            pocket_index=int(args.pocket_index),
        )
        provenance = {
            "source": "diffdynamic_selection",
            "data_root": str(selection.data_root),
            "split": selection.split,
            "pocket_index": selection.pocket_index,
            "dataset_position": selection.dataset_position,
            "lmdb_key": selection.lmdb_key,
            "raw_index_position": selection.raw_index_position,
            "receptor": {
                "path": str(selection.receptor_path),
                "sha256": selection.receptor_sha256,
            },
            "ligand": {
                "path": str(selection.ligand_path),
                "sha256": selection.ligand_sha256,
            },
            "split_sha256": selection.split_sha256,
            "index_sha256": selection.index_sha256,
            "lmdb_keys_sha256": selection.lmdb_keys_sha256,
        }
        return selection.receptor_path, selection.ligand_path, provenance
    if args.pocket_pdb is None or args.reference_ligand is None:
        raise ValueError(
            "AllAI requires either --diffdynamic-data-root or both "
            "--pocket-pdb and --reference-ligand"
        )
    protein = Path(args.pocket_pdb).expanduser().resolve(strict=True)
    ligand = Path(args.reference_ligand).expanduser().resolve(strict=True)
    if protein.suffix.lower() != ".pdb":
        raise ValueError("AllAI requires a protein .pdb for complete-residue clipping")
    if ligand.suffix.lower() not in {".sdf", ".mol2"}:
        raise ValueError("AllAI reference ligand must be SDF or MOL2")
    return protein, ligand, {
        "source": "explicit_paths",
        "receptor": {"path": str(protein), "sha256": _file_sha256(protein)},
        "ligand": {"path": str(ligand), "sha256": _file_sha256(ligand)},
    }


def _configure_api_key(api_key_env: str, auth_json):
    if os.environ.get(api_key_env):
        return "environment"
    if auth_json is None:
        raise ValueError(
            f"{api_key_env} is unset; provide --ai-auth-json without placing a key in the repository"
        )
    path = Path(auth_json).expanduser().resolve(strict=True)
    if path.stat().st_size > 1024 * 1024:
        raise ValueError("AI auth JSON is unexpectedly large")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("AI auth JSON must contain an object")
    key = payload.get(api_key_env)
    if not isinstance(key, str) or not key.strip():
        raise ValueError(f"AI auth JSON has no non-empty {api_key_env} value")
    os.environ[api_key_env] = key.strip()
    return "auth_json"


def _persisted_provider_attempts(batch_dir: Path) -> int:
    manifest = batch_dir / "batch_manifest.json"
    if not manifest.is_file():
        return 0
    if manifest.stat().st_size > 10 * 1024 * 1024:
        raise ValueError("AllAI batch manifest is unexpectedly large")
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    value = payload.get("provider_attempts", 0) if isinstance(payload, Mapping) else 0
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("AllAI batch manifest has invalid provider_attempts")
    return value


def _parse_pdb_pocket(pdb_path: str, cutoff: float = 10.0) -> dict:
    """Parse pocket atom coordinates and types from a PDB file.

    Returns:
        dict with keys: coords (N,3), types (N,), features (N,F)
    """
    _ELEMENT_MAP = {
        "C": 0, "N": 1, "O": 2, "S": 3, "P": 4, "H": 5,
        "F": 6, "CL": 7, "BR": 8, "I": 9, "SE": 10,
    }
    coords = []
    types = []
    atomic_numbers = []
    refinement_features = []
    periodic_table = Chem.GetPeriodicTable()
    protein_elements = (1, 6, 7, 8, 16, 34)
    amino_acids = (
        "ALA", "CYS", "ASP", "GLU", "PHE", "GLY", "HIS", "ILE", "LYS", "LEU",
        "MET", "ASN", "PRO", "GLN", "ARG", "SER", "THR", "VAL", "TRP", "TYR",
    )
    amino_acid_indices = {name: index for index, name in enumerate(amino_acids)}
    backbone_names = {"CA", "C", "N", "O"}
    with open(pdb_path) as f:
        for line in f:
            if not line.startswith(("ATOM  ", "HETATM")):
                continue
            element = line[76:78].strip()
            if not element:
                element = line[12:16].strip()[0]
            element = element.upper()
            if element == "H":
                continue
            atomic_number = int(periodic_table.GetAtomicNumber(element.title()))
            if atomic_number <= 0:
                raise ValueError(f"Unknown PDB element: {element}")
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            coords.append([x, y, z])
            types.append(_ELEMENT_MAP.get(element, 0))
            atomic_numbers.append(atomic_number)
            element_features = [
                float(atomic_number == candidate) for candidate in protein_elements
            ]
            residue_features = [0.0] * len(amino_acids)
            residue_index = amino_acid_indices.get(line[17:20].strip().upper())
            if residue_index is not None:
                residue_features[residue_index] = 1.0
            atom_name = line[12:16].strip().upper()
            refinement_features.append(
                element_features
                + residue_features
                + [float(atom_name in backbone_names)]
            )

    if not coords:
        raise ValueError(f"No atoms found in {pdb_path}")

    coords_t = torch.tensor(coords, dtype=torch.float32)
    types_t = torch.tensor(types, dtype=torch.long)
    atomic_numbers_t = torch.tensor(atomic_numbers, dtype=torch.long)
    features = torch.zeros(len(coords), 6, dtype=torch.float32)
    refinement_features_t = torch.tensor(
        refinement_features, dtype=torch.float32
    )

    return {
        "coords": coords_t,
        "types": types_t,
        "atomic_numbers": atomic_numbers_t,
        "features": features,
        "refinement_features": refinement_features_t,
    }


def main():
    parser = argparse.ArgumentParser(
        description="MoLego: Interaction-driven Geometric Molecular World Model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  molego train --data-dir data/raw/pdbbind --exp-id EXP-001
  molego infer --checkpoint results/EXP-001/checkpoints/stage3_epoch19.pt --pocket-pdb pocket.pdb
  molego design --checkpoint model.pt --pocket-pdb pocket.pdb --episode-id local-001
        """,
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file")
    parser.add_argument("--device", type=str, default="cuda", help="Device (cuda/cpu)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")
    parser.add_argument(
        "--exp-id",
        type=str,
        default=None,
        help="Experiment ID (EXP-XXX); sets results/EXP-XXX/checkpoints when --checkpoint-dir omitted",
    )

    subparsers = parser.add_subparsers(dest="command")

    preprocess_parser = subparsers.add_parser(
        "preprocess-stage1", help="Build the versioned Stage 1 PDBbind dataset"
    )
    preprocess_parser.add_argument(
        "--data-dir", type=str, default=str(default_data_dir())
    )
    preprocess_parser.add_argument(
        "--output-dir",
        type=str,
        default="data/processed/PD9E98~1",
    )
    preprocess_parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume validated partial shards without reprocessing completed samples",
    )

    analyze_parser = subparsers.add_parser(
        "analyze-stage1", help="Analyze a ligand-defined pocket with Stage 1"
    )
    analyze_parser.add_argument("--checkpoint", required=True)
    analyze_parser.add_argument("--protein-pdb", required=True)
    analyze_parser.add_argument("--reference-ligand", required=True)
    analyze_parser.add_argument("--current-fragment", default=None)
    analyze_parser.add_argument("--attachment-atom", type=int, default=None)
    analyze_parser.add_argument("--growth-vector", type=float, nargs=3, default=None)
    analyze_parser.add_argument("--pocket-id", default=None)
    analyze_parser.add_argument("--output-dir", default=None)

    # Train subcommand
    train_parser = subparsers.add_parser("train", help="Train MoLego models")
    train_parser.add_argument(
        "--data-dir",
        type=str,
        default=str(default_data_dir()),
        help="Data directory (default: data/raw/pdbbind)",
    )
    train_parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=None,
        help="Checkpoint output directory (default: results/local_dev/checkpoints or results/EXP-XXX/checkpoints)",
    )
    train_parser.add_argument("--wandb", action="store_true", help="Enable W&B logging")
    train_parser.add_argument("--stage", type=int, default=None, help="Train specific stage (1/2/3/joint)")
    train_parser.add_argument(
        "--stage1-checkpoint",
        type=str,
        default=None,
        help="Required trained Stage-1 checkpoint for Architect Stage 2",
    )
    train_parser.add_argument(
        "--allow-untrained-stage1",
        action="store_true",
        help="Engineering-smoke override; outputs are not scientific results",
    )

    # Inference subcommand
    infer_parser = subparsers.add_parser("infer", help="Run inference")
    infer_parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint file path")
    infer_parser.add_argument("--pocket-pdb", type=str, default=None, help="Pocket PDB file")
    infer_parser.add_argument("--num-molecules", type=int, default=10, help="Number of molecules to generate")
    infer_parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature")

    # Model-independent autoregressive design subcommand
    design_parser = subparsers.add_parser(
        "design", help="Run a bounded planner/build/evaluate/decide episode"
    )
    design_parser.add_argument(
        "--design-mode",
        choices=("learned", "allai"),
        default="learned",
        help="Use learned Stage1/2 design or the model-free AI-owned branch",
    )
    design_parser.add_argument(
        "--checkpoint", type=str, default=None, help="Checkpoint file path"
    )
    design_parser.add_argument(
        "--pocket-pdb", type=str, default=None, help="Pocket PDB/PDBQT/PT file"
    )
    design_parser.add_argument(
        "--reference-ligand",
        type=str,
        default=None,
        help=(
            "Positioned SDF/MOL2 ligand used only to define the pocket cavity; "
            "required for typed Stage-1 opportunities"
        ),
    )
    design_parser.add_argument(
        "--diffdynamic-data-root",
        type=str,
        default=None,
        help="Read-only DiffDynamic data root; selects a split-local pocket",
    )
    design_parser.add_argument(
        "--dataset-split", choices=("train", "val", "test"), default="test"
    )
    design_parser.add_argument("--pocket-index", type=int, default=0)
    design_parser.add_argument(
        "--initial-smiles", type=str, default=None, help="Optional starting ligand"
    )
    design_parser.add_argument(
        "--seed-ligand",
        type=str,
        default=None,
        help="Optional positioned SDF/MOL2 seed, separate from the reference ligand",
    )
    design_parser.add_argument(
        "--receptor-pdbqt",
        type=str,
        default=None,
        help="Optional matching-frame receptor PDBQT; otherwise Meeko prepares clipped PDB",
    )
    design_parser.add_argument(
        "--objective-mode",
        choices=("reference_druglike", "high_affinity", "custom"),
        default="reference_druglike",
        help="AllAI design objective",
    )
    design_parser.add_argument(
        "--custom-objective", type=str, default=None,
        help="Free-text requirements used only with --objective-mode custom",
    )
    design_parser.add_argument(
        "--fragment-guidance",
        type=str,
        default="druglike fragments; shared-edge fusion is allowed",
        help="Text-only fragment types and fusion guidance supplied to AI",
    )
    design_parser.add_argument(
        "--pose-scoring-backend",
        choices=("vina_fixed", "glide_sp"),
        default=None,
        help="AllAI scoring backend; unavailable Glide fails explicitly",
    )
    design_parser.add_argument(
        "--allai-mock",
        action="store_true",
        help="Deterministic non-scientific mock AI for engineering runs",
    )
    design_parser.add_argument(
        "--ai-base-url", default="https://api.openai.com/v1",
        help="OpenAI-compatible API base URL",
    )
    design_parser.add_argument("--ai-model", default=None)
    design_parser.add_argument("--ai-api-key-env", default="OPENAI_API_KEY")
    design_parser.add_argument(
        "--ai-auth-json",
        default=None,
        help="Local untracked JSON containing the API-key field; never copied to results",
    )
    design_parser.add_argument("--ai-timeout-seconds", type=float, default=60.0)
    design_parser.add_argument(
        "--ai-reasoning-effort",
        choices=("none", "low", "medium", "high", "xhigh", "max"),
        default=None,
    )
    design_parser.add_argument("--ai-max-output-tokens", type=int, default=None)
    design_parser.add_argument(
        "--ai-codex-cli",
        action="store_true",
        help="Use a resumable WSL Codex CLI thread over HTTP Responses",
    )
    design_parser.add_argument(
        "--ai-codex-executable",
        default="/home/molego/.local/bin/codex",
        help="WSL Linux Codex CLI executable",
    )
    design_parser.add_argument(
        "--ai-codex-home",
        default=None,
        help="Codex home containing the secret-free HTTP provider config",
    )
    design_parser.add_argument(
        "--ai-codex-resume-thread",
        default=None,
        help="Persisted Codex thread id for resuming an interrupted AllAI episode",
    )
    design_parser.add_argument(
        "--ai-codex-timeout-seconds",
        type=float,
        default=28800.0,
        help="Maximum wait for one still-running Codex CLI turn",
    )
    design_parser.add_argument(
        "--ai-responses-websocket",
        action="store_true",
        help=(
            "Use the Responses WebSocket transport for long-running structured "
            "AllAI calls"
        ),
    )
    design_parser.add_argument(
        "--ai-background",
        action="store_true",
        help="Create Responses in background mode and poll until completion",
    )
    design_parser.add_argument(
        "--ai-stream",
        action="store_true",
        help="Use Responses server-sent events and extract response.completed",
    )
    design_parser.add_argument(
        "--ai-background-max-wait-seconds",
        type=float,
        default=900.0,
        help="Total bounded wait for one background Responses result",
    )
    design_parser.add_argument("--no-chat-fallback", action="store_true")
    design_parser.add_argument(
        "--ai-allow-insecure-http",
        action="store_true",
        help="Explicitly allow a non-loopback plain-HTTP AI endpoint",
    )
    design_parser.add_argument(
        "--pocket-id", type=str, default=None, help="Stable pocket identifier"
    )
    design_parser.add_argument(
        "--episode-id", type=str, required=True, help="Unique episode identifier"
    )
    design_parser.add_argument(
        "--resume-episode-dir",
        default=None,
        help="Existing AllAI episode directory to resume from its last selected round",
    )
    design_parser.add_argument("--target-count", type=int, default=1)
    design_parser.add_argument("--batch-seed", type=int, default=42)
    design_parser.add_argument("--max-episodes", type=int, default=20)
    design_parser.add_argument("--max-provider-calls", type=int, default=240)
    design_parser.add_argument("--max-wall-hours", type=float, default=8.0)
    design_parser.add_argument(
        "--disable-stage4",
        action="store_true",
        help="Skip Stage 4; score the required Stage 3 reconstruction directly",
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger("molego").setLevel(logging.DEBUG)

    if args.command == "preprocess-stage1":
        preprocess_stage1(args)
    elif args.command == "analyze-stage1":
        analyze_stage1(args)
    elif args.command == "train":
        train(args)
    elif args.command == "infer":
        infer(args)
    elif args.command == "design":
        design(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
