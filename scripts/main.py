#!/usr/bin/env python3
"""MoLego CLI 入口。"""

import argparse
import sys
import logging
from pathlib import Path

import torch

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
)
from molego.utils.logging_utils import get_logger, log_model_summary

logger = get_logger("molego_cli")


def load_config(config_path: str = None) -> dict:
    """加载配置。优先使用 Hydra YAML，降级为默认配置。"""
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
            "batch_size": 32,
        },
        "data": {
            "pdbbind_dir": None,
            "crossdocked_dir": None,
            "pocket_cutoff": 10.0,
            "max_atoms": 512,
        },
    }

    if config_path and Path(config_path).exists():
        try:
            import yaml
            with open(config_path) as f:
                user_config = yaml.safe_load(f)
            # 递归合并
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

    return default_config


def build_models(config: dict, device: str = "cuda"):
    """构建所有模型组件。"""
    logger.info("Building models...")
    world_model = InteractionWorldModel(**config.get("world_model", {}))
    planner = MolecularPlanner(**config.get("planner", {}))
    refiner = DiffusionGeometricRefiner(**config.get("refiner", {}))
    constraint = GeometryEnergyConstraintEngine()
    validator = MolecularValidationSystem()
    scoring = MolecularScoringSystem()
    affinity = SurrogateAffinityPredictor(**config.get("affinity", {}))
    search = TreeSearchEngine(**config.get("search", {}))
    vinadock = VinaDockEngine()

    # 打印模型摘要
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
    }


def train(args):
    """训练模式。"""
    logger.info("=== MoLego Training ===")
    config = load_config(args.config)

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA not available, falling back to CPU")
        device = "cpu"

    # 动态获取词汇库大小，覆盖配置中的硬编码值
    from molego.planner.fragment_vocab import FragmentVocabulary
    from molego.planner.fragment_database import build_comprehensive_vocab
    vocab = FragmentVocabulary()
    build_comprehensive_vocab(vocab, generate_conformers=False)
    actual_vocab_size = vocab.size
    config.setdefault("planner", {})["vocab_size"] = actual_vocab_size
    logger.info(f"Vocabulary size: {actual_vocab_size} (overriding config)")

    models = build_models(config, device)

    trainer = MoLegoTrainer(
        output_dir=args.checkpoint_dir,
        device=device,
        use_wandb=args.wandb,
        **{k: v for k, v in models.items() if k not in ("vinadock",)},
    )

    logger.info(f"Models built. Total parameters: {sum(p.numel() for p in trainer.world_model.parameters()):,}")
    logger.info(f"Checkpoint dir: {args.checkpoint_dir}")
    logger.info(f"Device: {device}")

    if args.data_dir:
        logger.info(f"Data directory: {args.data_dir}")
        data_config = config.get("data", {})

        if args.stage == 2:
            # Stage 2: 使用 Stage2DatasetV2（碎片序列 → AR Planner 训练）
            from molego.data.stage2_dataset import build_stage2_dataset, collate_stage2
            from torch.utils.data import DataLoader
            train_dataset = build_stage2_dataset(
                data_dir=args.data_dir,
                vocab=vocab,
                max_samples=data_config.get("max_samples"),
                max_seq_len=config.get("planner", {}).get("max_steps", 50),
                pocket_cutoff=data_config.get("pocket_cutoff", 10.0),
                max_pocket_atoms=config.get("world_model", {}).get("max_atoms", 512),
            )
            logger.info(f"Loaded {len(train_dataset)} Stage2 training samples")
            dataloader = DataLoader(
                train_dataset,
                batch_size=config.get("training", {}).get("batch_size", 32),
                shuffle=True,
                collate_fn=collate_stage2,
                num_workers=0,
            )
            trainer.train_stage2(
                dataloader,
                epochs=config.get("training", {}).get("stage2_epochs", 30),
                lr=config.get("training", {}).get("lr", 5e-5),
            )
        else:
            # Stage 1: 使用 PDBbindDataset（蛋白口袋 → 世界模型训练）
            from molego.data.pdbbind_dataset import PDBbindDataset
            train_dataset = PDBbindDataset(
                data_dir=args.data_dir,
                cutoff=data_config.get("pocket_cutoff", 10.0),
                max_atoms=data_config.get("max_atoms", 512),
            )
            logger.info(f"Loaded {len(train_dataset)} training samples")
            trainer.train(train_dataset, stages=args.stage)
    else:
        logger.info("No data directory specified. Use --data-dir to start training.")


def infer(args):
    """推理模式。"""
    logger.info("=== MoLego Inference ===")
    config = load_config(args.config)

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA not available, falling back to CPU")
        device = "cpu"

    models = build_models(config, device)

    pipeline = InferencePipeline(
        device=device,
        **models,
    )

    # 加载 checkpoint（如果有）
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

        results = pipeline.generate(
            pocket_data,
            num_molecules=args.num_molecules,
            temperature=args.temperature,
        )
        for i, mol in enumerate(results):
            smiles = getattr(mol, "smiles", str(mol))
            logger.info(f"Molecule {i+1}: {smiles}")
    else:
        logger.info("No pocket PDB specified. Use --pocket-pdb to run inference.")


def _parse_pdb_pocket(pdb_path: str, cutoff: float = 10.0) -> dict:
    """从 PDB 文件解析口袋原子坐标和类型。

    Returns:
        dict with keys: coords (N,3), types (N,), features (N,F)
    """
    _ELEMENT_MAP = {
        "C": 0, "N": 1, "O": 2, "S": 3, "P": 4, "H": 5,
        "F": 6, "CL": 7, "BR": 8, "I": 9, "SE": 10,
    }
    coords = []
    types = []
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
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            coords.append([x, y, z])
            types.append(_ELEMENT_MAP.get(element, 0))

    if not coords:
        raise ValueError(f"No atoms found in {pdb_path}")

    coords_t = torch.tensor(coords, dtype=torch.float32)
    types_t = torch.tensor(types, dtype=torch.long)
    features = torch.zeros(len(coords), 6, dtype=torch.float32)

    return {
        "coords": coords_t,
        "types": types_t,
        "features": features,
    }


def main():
    parser = argparse.ArgumentParser(
        description="MoLego: Interaction-driven Geometric Molecular World Model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  molego train --data-dir /data/pdbbind --checkpoint-dir ./checkpoints
  molego infer --checkpoint ./checkpoints/stage3_epoch19.pt --pocket-pdb pocket.pdb
        """,
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file")
    parser.add_argument("--device", type=str, default="cuda", help="Device (cuda/cpu)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")

    subparsers = parser.add_subparsers(dest="command")

    # Train subcommand
    train_parser = subparsers.add_parser("train", help="Train MoLego models")
    train_parser.add_argument("--data-dir", type=str, default=None, help="Data directory")
    train_parser.add_argument("--checkpoint-dir", type=str, default="./checkpoints", help="Checkpoint output directory")
    train_parser.add_argument("--wandb", action="store_true", help="Enable W&B logging")
    train_parser.add_argument("--stage", type=int, default=None, help="Train specific stage (1/2/3/joint)")

    # Inference subcommand
    infer_parser = subparsers.add_parser("infer", help="Run inference")
    infer_parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint file path")
    infer_parser.add_argument("--pocket-pdb", type=str, default=None, help="Pocket PDB file")
    infer_parser.add_argument("--num-molecules", type=int, default=10, help="Number of molecules to generate")
    infer_parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature")

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger("molego").setLevel(logging.DEBUG)

    if args.command == "train":
        train(args)
    elif args.command == "infer":
        infer(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
