# MoLego 项目结构文档

> 自动生成于 2026-05-28 | 代码总量: ~8,371 行 (库代码) + 1,526 行 (测试) + 1,008 行 (Web)

---

## 目录

- [1. 项目总览](#1-项目总览)
- [2. 三层架构](#2-三层架构)
- [3. 模块详细结构](#3-模块详细结构)
  - [3.1 core/ — 核心数据结构](#31-core--核心数据结构)
  - [3.2 world_model/ — 交互世界模型 (Layer 1)](#32-world_model--交互世界模型-layer-1)
  - [3.3 planner/ — 分子规划器 (Layer 2)](#33-planner--分子规划器-layer-2)
  - [3.4 constructor/ — 几何构建器 (Layer 3)](#34-constructor--几何构建器-layer-3)
  - [3.5 affinity/ — 亲和力预测](#35-affinity--亲和力预测)
  - [3.6 scoring/ — 评分系统](#36-scoring--评分系统)
  - [3.7 search/ — 树搜索](#37-search--树搜索)
  - [3.8 training/ — 训练管线](#38-training--训练管线)
  - [3.9 inference/ — 推理管线](#39-inference--推理管线)
  - [3.10 data/ — 数据处理](#310-data--数据处理)
  - [3.11 utils/ — 工具函数](#311-utils--工具函数)
  - [3.12 packaging/ — 打包构建](#312-packaging--打包构建)
- [4. 测试文件](#4-测试文件)
- [5. 配置文件](#5-配置文件)
- [6. Web 前端](#6-web-前端)
- [7. 脚本入口](#7-脚本入口)
- [8. 模块行数统计总表](#8-模块行数统计总表)
- [9. 类与接口速查表](#9-类与接口速查表)

---

## 1. 项目总览

**MoLego** (Interaction-driven Geometric Molecular World Model) 是一个基于蛋白质口袋相互作用场的药物分子生成系统。

| 维度 | 值 |
|------|-----|
| Python 版本 | 3.11+ |
| 主框架 | PyTorch |
| 化学工具 | RDKit |
| 配置管理 | Hydra YAML |
| 总模块数 | 45 个 Python 文件 |
| 总代码量 | ~8,371 行 (库) + 1,526 行 (测试) |
| 模型参数量 | ~77M |

---

## 2. 三层架构

```
┌─────────────────────────────────────────────────────────────────┐
│                    Layer 1: Interaction World Model              │
│  SE3PocketEncoder → InteractionFieldAnalyzer → HotspotEngine    │
│  输入: 蛋白口袋原子坐标/类型    输出: InteractionField + 锚点     │
├─────────────────────────────────────────────────────────────────┤
│                    Layer 2: Molecular Planner                    │
│  MolecularPlanner (SwiGLU Transformer Decoder + AR 生成)        │
│  输入: pocket embedding + hotspot    输出: FragmentToken 序列    │
├─────────────────────────────────────────────────────────────────┤
│                    Layer 3: Geometric Constructor                │
│  ConstraintEngine (8 validators) + DiffusionRefiner + Validator │
│  输入: 粗略 3D 坐标    输出: 精修后分子坐标 + 合法性验证           │
├─────────────────────────────────────────────────────────────────┤
│                    支撑模块                                      │
│  TreeSearch (Beam+MCTS) | Scoring | SurrogateAffinity | VinaDock│
└─────────────────────────────────────────────────────────────────┘
```

---

## 3. 模块详细结构

### 3.1 core/ — 核心数据结构

| 文件 | 行数 | 说明 |
|------|------|------|
| `__init__.py` | 40 | 导出 FragmentToken, ChemicalAction, MolecularState 等 |
| `fragment_token.py` | 235 | ChemicalAction 枚举 (14 种动作) + FragmentToken 数据类 |
| `interaction_field.py` | 85 | HotspotType 枚举 (7 类) + Hotspot + InteractionField |
| `molecular_graph.py` | 571 | Atom/Bond/RingSystem 数据类 + MolecularGraph 图结构 |
| `molecular_state.py` | 486 | MolecularState — 全系统统一状态对象 |
| `ring_fusion.py` | 369 | FusionType 枚举 + RingFusionEngine 环融合引擎 |
| **小计** | **1,786** | |

#### 核心接口

```python
# MolecularState — 贯穿全系统的统一状态
class MolecularState:
    add_bond(atom_idx_1, atom_idx_2, bond_order) -> bool
    append_fragment(fragment_positions, fragment_atom_types, fragment_bonds, attachment_bond) -> None
    add_fragment(fragment_smiles, action, ...) -> None
    fuse_ring(target_ring_idx, new_ring_name, shared_edge, fusion_type) -> bool
    clone() -> MolecularState
    to_smiles() -> Optional[str]
    to_rdkit_mol(embed_conformer=True) -> Mol
    compute_composite_score(...) -> float

# MolecularGraph — 原子级分子图
class MolecularGraph:
    add_atom(atomic_num, position, ...) -> int
    add_bond(begin, end, bond_order, ...) -> int
    get_bond_between(atom_i, atom_j) -> Optional[Bond]
    add_fragment(atom_nums, positions, internal_bonds, ...) -> dict[int, int]
    detect_rings() -> list[RingSystem]
    fuse_ring(existing_ring_idx, new_ring_atoms, ...) -> Optional[int]
    to_rdkit_mol() -> Mol
    from_smiles(smiles) -> Optional[MolecularGraph]  # classmethod
    clone() -> MolecularGraph

# ChemicalAction — 14 种化学动作枚举
# ADD_DONOR, ADD_ACCEPTOR, EXTEND_LINKER, CLOSE_RING, ADD_AROMATIC,
# FORM_AMIDE, ADD_HYDROPHOBIC, BRANCH, REPLACE_ATOM, ADD_PI_STACKING,
# ADD_IONIC, FUSE_RING, SPIRO_CONNECT, TERMINATE

# HotspotType — 7 类交互热点
# HBOND_DONOR, HBOND_ACCEPTOR, HYDROPHOBIC, PI_STACKING, IONIC, HALOGEN, METAL
```

---

### 3.2 world_model/ — 交互世界模型 (Layer 1)

| 文件 | 行数 | 说明 |
|------|------|------|
| `__init__.py` | 11 | 导出 SE3PocketEncoder, InteractionFieldAnalyzer 等 |
| `pocket_encoder.py` | 250 | GaussianSmearing + RotationInvariantAttentionBlock + SE3PocketEncoder |
| `interaction_analyzer.py` | 144 | InteractionFieldAnalyzer — 交互场分析 |
| `hotspot_engine.py` | 147 | HotspotScorer + FragmentMatcher + MultiHotspotExplorationEngine |
| `world_model.py` | 113 | InteractionWorldModel — Layer 1 主入口 |
| **小计** | **665** | |

#### 核心接口

```python
# SE3PocketEncoder — 蛋白口袋编码器 (SE3-Transformer 风格)
class SE3PocketEncoder(nn.Module):
    forward(atom_types, coords, features, mask) -> dict[str, Tensor]
    # 输出: {"node_features": [N, D], "pocket_embedding": [D], "coords": [N, 3]}

# InteractionWorldModel — Layer 1 主入口
class InteractionWorldModel(nn.Module):
    forward(atom_types, coords, features, mask) -> dict[str, Tensor]
    get_interaction_field(atom_types, coords, features, mask, batch_idx) -> InteractionField

# MultiHotspotExplorationEngine — 多热点并行探索
class MultiHotspotExplorationEngine(nn.Module):
    forward(node_features, coords, interaction_field, mask) -> dict[str, Tensor]
    get_anchor_points(output, fragment_vocab_features, batch_idx) -> list[dict]
```

---

### 3.3 planner/ — 分子规划器 (Layer 2)

| 文件 | 行数 | 说明 |
|------|------|------|
| `__init__.py` | 37 | 导出 FragmentGenerator, ChemicalActionSystem 等 |
| `fragment_generator.py` | 425 | SwiGLU Transformer Decoder + FragmentSelector + AttachmentPredictor |
| `chemical_action.py` | 137 | ChemicalActionPredictor + ChemicalActionSystem |
| `fragment_vocab.py` | 107 | FragmentVocabulary 碎片词汇管理 |
| `fragment_database.py` | 1,242 | 9 类碎片数据库 (~200 fragments) |
| `graph_encoder.py` | 323 | MolecularGraphEncoder (SchNet-style GNN) |
| `planner_controller.py` | 123 | InteractionPlanningController + VAE 编码器 |
| `molecular_planner.py` | 180 | MolecularPlanner — Layer 2 主入口 |
| **小计** | **2,574** | |

#### 核心接口

```python
# LanguageGuidedFragmentGenerator — AR 碎片生成器 (核心)
class LanguageGuidedFragmentGenerator(nn.Module):
    forward(memory, seq_tokens, hotspot_type, hotspot_intensity, ...) -> dict[str, Tensor]
    # 输出: {"fragment_logits": [T, V], "action_logits": [T, 14], "attach_logits": ...}
    generate_step(memory, current_seq, prev_action_id, ...) -> dict  # 单步推理

# MolecularPlanner — Layer 2 主入口
class MolecularPlanner(nn.Module):
    forward(memory, seq_tokens, hotspot_type, ...) -> dict[str, Tensor]
    plan_molecule(world_model_output, initial_state, temperature, top_p) -> MolecularState
    get_planning_strategy(pocket_embedding, interaction_stats) -> dict[str, Tensor]

# MolecularGraphEncoder — 分子图 GNN 编码器
class MolecularGraphEncoder(nn.Module):
    forward(node_features, pos, edge_index, edge_attr, batch) -> dict[str, Tensor]
    encode_molecular_graph(mol_graph, device) -> dict[str, Tensor]  # 推理用

# InteractionPlanningController — 规划控制器 + VAE
class InteractionPlanningController(nn.Module):
    forward(pocket_embedding, interaction_stats) -> dict[str, Tensor]
    get_scoring_weights(pocket_embedding, interaction_stats) -> Tensor
```

---

### 3.4 constructor/ — 几何构建器 (Layer 3)

| 文件 | 行数 | 说明 |
|------|------|------|
| `__init__.py` | 9 | 导出 ConstraintEngine, DiffusionRefiner, Validator |
| `constraint_engine.py` | 857 | 8 个化学校验器 + GeometryEnergyConstraintEngine |
| `diffusion_refiner.py` | 416 | DDPM 扩散精修器 (AlphaFold2-style attention) |
| `validator.py` | 86 | MolecularValidationSystem 最终验证 |
| **小计** | **1,368** | |

#### 核心接口

```python
# GeometryEnergyConstraintEngine — 主约束引擎 (8 个 checker)
class GeometryEnergyConstraintEngine(nn.Module):
    validate(atom_types, coords, bonds, ...) -> ConstraintResult
    mask_invalid_actions(action_logits, current_state_valid, energy_ok) -> Tensor

# 8 个子校验器 (均为 classmethod):
# ValenceChecker.check()           — 化合价检查
# BondLengthChecker.check()        — 键长检查
# BondAngleChecker.check()         — 键角检查
# StericClashDetector.check()      — 位阻冲突检测
# BondGeometryValidator.check_new_bond()  — 新键几何验证
# ConformationalEnergyEstimator.estimate() — 构象能量估算
# HBondAngleValidator.check()      — 氢键角度验证
# AromaticityValidator.check()     — 芳香性 4n+2 规则

# DiffusionGeometricRefiner — Layer 3 扩散精修器
class DiffusionGeometricRefiner(nn.Module):
    add_noise(coords, t) -> tuple[Tensor, Tensor]
    predict_noise(features, coords, t, ...) -> tuple[Tensor, Tensor]
    refine(features, noisy_coords, ...) -> Tensor
    forward(features, initial_coords, ...) -> dict[str, Tensor]

# MolecularValidationSystem — 最终分子验证
class MolecularValidationSystem:
    validate(state, atom_types, bonds) -> ConstraintResult
    batch_validate(states) -> list[ConstraintResult]
```

---

### 3.5 affinity/ — 亲和力预测

| 文件 | 行数 | 说明 |
|------|------|------|
| `__init__.py` | 7 | 导出 SurrogateAffinityPredictor, VinaDockEngine |
| `surrogate_predictor.py` | 177 | EquiBind 风格 SE(3) 亲和力预测器 |
| `vinadock_engine.py` | 285 | AutoDock Vina 封装 |
| **小计** | **469** | |

#### 核心接口

```python
# SurrogateAffinityPredictor — 毫秒级亲和力预测
class SurrogateAffinityPredictor(nn.Module):
    forward(protein_features, ligand_features, ...) -> dict[str, Tensor]
    # 输出: {"affinity": [B], "protein_embedding": [B, D], "ligand_embedding": [B, D]}

# VinaDockEngine — AutoDock Vina 对接评估
class VinaDockEngine:
    dock(state, receptor_pdbqt, center, size, output_dir) -> dict
    batch_dock(states, receptor_pdbqt, center, size) -> list[dict]
```

---

### 3.6 scoring/ — 评分系统

| 文件 | 行数 | 说明 |
|------|------|------|
| `__init__.py` | 3 | 导出 MolecularScoringSystem |
| `scoring_system.py` | 185 | QED + SA + InteractionSatisfaction + 多目标加权评分 |
| **小计** | **188** | |

#### 核心接口

```python
# MolecularScoringSystem — 多目标加权评分
class MolecularScoringSystem(nn.Module):
    forward(state, molecule_features, pocket_embedding) -> dict[str, float]
    # 输出: {"qed": 0.72, "sa_score": 0.85, "interaction": 0.63, "composite": 0.71}

# QEDCalculator.calculate(smiles) -> float  # 药物相似性
# SACalculator.calculate(smiles) -> float   # 合成可及性
```

---

### 3.7 search/ — 树搜索

| 文件 | 行数 | 说明 |
|------|------|------|
| `__init__.py` | 3 | 导出 TreeSearchEngine, SearchNode |
| `tree_search.py` | 281 | Beam Search + MCTS + 随机探索 |
| **小计** | **284** | |

#### 核心接口

```python
# TreeSearchEngine — 树搜索引擎
class TreeSearchEngine:
    beam_search(initial_state, expand_fn, score_fn) -> list[MolecularState]
    mcts(initial_state, expand_fn, score_fn) -> MolecularState

# SearchNode — 搜索树节点
class SearchNode:
    avg_reward -> float  # property
    ucb_score(exploration) -> float
```

---

### 3.8 training/ — 训练管线

| 文件 | 行数 | 说明 |
|------|------|------|
| `__init__.py` | 3 | 导出 MoLegoTrainer |
| `trainer.py` | 683 | 三阶段模块化训练 (Stage 1/2/3 + Joint) |
| **小计** | **686** | |

#### 核心接口

```python
# MoLegoTrainer — 三阶段训练管理器
class MoLegoTrainer:
    train_stage1(dataloader, ...) -> None   # 交互场学习 (50 epochs)
    train_stage2(dataloader, ...) -> None   # 分子规划器 (30 epochs)
    train_stage3(dataloader, ...) -> None   # 扩散精修器 (20 epochs)
    train_joint_finetune(dataloader, ...) -> None  # 联合微调 (5 epochs)

# EarlyStopping — 早停机制
class EarlyStopping:
    step(val_loss) -> bool
```

---

### 3.9 inference/ — 推理管线

| 文件 | 行数 | 说明 |
|------|------|------|
| `__init__.py` | 3 | 导出 InferencePipeline |
| `pipeline.py` | 337 | 端到端推理: WorldModel → Planner → Constructor → Search |
| **小计** | **340** | |

#### 核心接口

```python
# InferencePipeline — 端到端推理管线
class InferencePipeline:
    run(pocket_atom_types, pocket_coords, pocket_features, ...) -> list[MolecularState]
    # 内部流程: encode → plan → construct → search → validate
```

---

### 3.10 data/ — 数据处理

| 文件 | 行数 | 说明 |
|------|------|------|
| `__init__.py` | 21 | 导出数据类和处理器 |
| `dataset.py` | 991 | PocketExtractor + InteractionExtractor + PseudoTrajectoryBuilder + PDBbind/CrossDocked 处理器 |
| `pdbbind_dataset.py` | 201 | PDBbindDataset (torch Dataset, 含缓存) |
| **小计** | **1,213** | |

#### 核心接口

```python
# PDBbindDataset — PyTorch Dataset
class PDBbindDataset(Dataset):
    __len__() -> int
    __getitem__(idx) -> dict[str, Tensor]

# PocketExtractor — 口袋提取
class PocketExtractor:
    extract(pdb_path, ligand_path, cutoff) -> tuple

# PDBbindProcessor — PDBbind 数据集处理
class PDBbindProcessor:
    process(pdb_id) -> Optional[ProteinLigandComplex]
    process_all(max_entries) -> list[ProteinLigandComplex]

# LigandDecomposer — 配体分解 (BRICS, Murcko scaffold)
class LigandDecomposer:
    brics_decompose(smiles) -> list[str]  # static
    murcko_scaffold(smiles) -> str         # static
```

---

### 3.11 utils/ — 工具函数

| 文件 | 行数 | 说明 |
|------|------|------|
| `__init__.py` | 53 | 导出 21 个工具函数 |
| `geometry.py` | 140 | 键长/键角/二面角/距离/Kabsch 对齐/SE(3) 变换 |
| `chem_utils.py` | 200 | SMILES 验证/标准化/分子描述符/碎片合并/PDBQT 转换 |
| `tensor_utils.py` | 138 | safe_log/top_p/top_k/masked_mean/scatter/batched_index_select |
| `logging_utils.py` | 104 | Timer 计时器 + get_logger + log_model_summary |
| **小计** | **635** | |

#### 函数清单

```python
# geometry.py (8 functions)
compute_bond_length, compute_bond_angle, compute_dihedral_angle,
compute_pairwise_distances, align_coords_to_reference,
rotation_matrix_from_axis_angle, se3_transform, clamp_coords_to_box

# chem_utils.py (8 functions)
validate_smiles, smiles_to_rdkit_mol, mol_to_smiles,
compute_molecular_descriptors, canonicalize_smiles,
fragment_smiles_to_mol, merge_fragments, mol_to_pdbqt_string

# tensor_utils.py (8 functions)
safe_log, safe_softmax, top_p_filtering, top_k_filtering,
masked_mean, masked_max, batched_index_select, scatter_mean
```

---

### 3.12 packaging/ — 打包构建

| 文件 | 行数 | 说明 |
|------|------|------|
| `__init__.py` | 5 | 导出 PackageBuilder |
| `builder.py` | 141 | PyInstaller 可执行文件构建器 |
| **小计** | **146** | |

---

## 4. 测试文件

| 文件 | 行数 | 测试目标 |
|------|------|----------|
| `conftest.py` | 33 | pytest 共享 fixtures |
| `test_molecular_state.py` | 162 | clone, add_bond, to_smiles, append_fragment, compute_composite_score |
| `test_molecular_graph.py` | 131 | add_atom, add_bond, from_smiles, edge_index, clone |
| `test_ring_fusion.py` | 35 | engine creation, template format, fusion_sites |
| `test_fragment_token.py` | 83 | ChemicalAction, bond_length_lookup, generate_3d_conformer |
| `test_interaction_field.py` | 58 | Hotspot types, to_dict, get_top_hotspots |
| `test_pocket_encoder.py` | 59 | forward shape, masking, single atom, output finiteness |
| `test_fragment_generator.py` | 74 | SwiGLU shape+grad, FragmentGenerator forward |
| `test_constraint_engine.py` | 325 | 8 checkers + GeometryEnergyConstraintEngine integration |
| `test_diffusion_refiner.py` | 56 | refine() shape, forward() train/eval mode |
| `test_tree_search.py` | 120 | beam_search path independence, MCTS backprop, SearchNode UCB |
| `test_geometry.py` | 149 | bond_length, bond_angle, dihedral, Kabsch, SE(3), device compat |
| `test_tensor_utils.py` | 128 | safe_log, top_p/top_k, masked_mean, scatter_mean, batched_index_select |
| `test_chem_utils.py` | 113 | validate_smiles, canonicalize, molecular_descriptors, merge_fragments |
| **小计** | **1,526** | 14 个测试文件 |

---

## 5. 配置文件

| 文件 | 行数 | 说明 |
|------|------|------|
| `configs/config.yaml` | 17 | 主配置入口 |
| `configs/model/default.yaml` | 50 | 模型超参数 (hidden_dim=256, num_layers=6, heads=8) |
| `configs/training/default.yaml` | 33 | 训练配置 (lr=1e-4, batch=16, epochs=100) |
| `configs/data/default.yaml` | 20 | 数据配置 (pocket_cutoff=10.0, max_atoms=512) |
| **小计** | **120** | |

---

## 6. Web 前端

| 文件 | 行数 | 说明 |
|------|------|------|
| `server.py` | 760 | FastAPI 服务 (REST API + WebSocket) |
| `generate_fragment_images.py` | 169 | 碎片 2D 结构图生成 |
| `index.html` | — | 单页应用 (已分离 CSS/JS 到 static/) |
| `start_web.sh` | 29 | Linux/Mac 启动脚本 |
| `requirements.txt` | 5 | Web 依赖 |
| **小计** | **~1,008** | |

---

## 7. 脚本入口

| 文件 | 行数 | 说明 |
|------|------|------|
| `scripts/main.py` | 314 | CLI 入口: train / infer / evaluate / build 子命令 |

---

## 8. 模块行数统计总表

| 模块 | 文件数 | 总行数 | 说明 |
|------|--------|--------|------|
| `molego/core/` | 6 | 1,786 | 核心数据结构 (MolecularState, MolecularGraph, FragmentToken) |
| `molego/planner/` | 8 | 2,574 | 分子规划器 (SwiGLU Transformer, 碎片数据库, GNN) |
| `molego/constructor/` | 4 | 1,368 | 几何构建器 (8 校验器 + DDPM 精修) |
| `molego/world_model/` | 5 | 665 | 交互世界模型 (SE3 编码器, 热点引擎) |
| `molego/data/` | 3 | 1,213 | 数据处理 (PDBbind, CrossDocked, 伪轨迹) |
| `molego/training/` | 2 | 686 | 训练管线 (三阶段 + 联合微调) |
| `molego/utils/` | 5 | 635 | 工具函数 (几何, 化学, 张量, 日志) |
| `molego/affinity/` | 3 | 469 | 亲和力预测 (EquiBind + Vina) |
| `molego/inference/` | 2 | 340 | 端到端推理管线 |
| `molego/search/` | 2 | 284 | 树搜索 (Beam + MCTS) |
| `molego/scoring/` | 2 | 188 | 评分系统 (QED, SA, 多目标加权) |
| `molego/packaging/` | 2 | 146 | 打包构建 |
| `molego/` (root) | 1 | 67 | 包入口 (__init__.py) |
| **库代码合计** | **45** | **~8,371** | |
| `tests/` | 15 | 1,526 | 单元测试 (14 个测试文件 + conftest) |
| `scripts/` | 2 | 315 | CLI 入口 |
| `configs/` | 4 | 120 | Hydra 配置 |
| `web/` | 5 | ~1,008 | Web 前端 |
| **项目总计** | **71** | **~11,340** | |

---

## 9. 类与接口速查表

| 类名 | 所在模块 | 类型 | 说明 |
|------|----------|------|------|
| `MolecularState` | core | dataclass | 全系统统一状态对象 |
| `MolecularGraph` | core | class | 原子级分子图 |
| `FragmentToken` | core | dataclass | 词汇碎片 |
| `ChemicalAction` | core | Enum | 14 种化学动作 |
| `HotspotType` | core | Enum | 7 类交互热点 |
| `InteractionField` | core | dataclass | 蛋白口袋交互场 |
| `RingFusionEngine` | core | class | 环融合引擎 |
| `SE3PocketEncoder` | world_model | nn.Module | SE(3) 蛋白口袋编码器 |
| `InteractionFieldAnalyzer` | world_model | nn.Module | 交互场分析器 |
| `MultiHotspotExplorationEngine` | world_model | nn.Module | 多热点并行探索 |
| `InteractionWorldModel` | world_model | nn.Module | Layer 1 主入口 |
| `LanguageGuidedFragmentGenerator` | planner | nn.Module | AR 碎片生成器 (SwiGLU) |
| `ChemicalActionPredictor` | planner | nn.Module | 动作预测器 |
| `ChemicalActionSystem` | planner | class | 动作管理 (非神经网络) |
| `FragmentVocabulary` | planner | class | 碎片词汇管理 |
| `MolecularGraphEncoder` | planner | nn.Module | SchNet-style GNN 编码器 |
| `InteractionPlanningController` | planner | nn.Module | 规划控制器 + VAE |
| `MolecularPlanner` | planner | nn.Module | Layer 2 主入口 |
| `GeometryEnergyConstraintEngine` | constructor | nn.Module | 主约束引擎 (8 校验器) |
| `DiffusionGeometricRefiner` | constructor | nn.Module | Layer 3 DDPM 精修器 |
| `MolecularValidationSystem` | constructor | class | 最终分子验证 |
| `SurrogateAffinityPredictor` | affinity | nn.Module | EquiBind 亲和力预测 |
| `VinaDockEngine` | affinity | class | AutoDock Vina 封装 |
| `MolecularScoringSystem` | scoring | nn.Module | 多目标加权评分 |
| `TreeSearchEngine` | search | class | Beam + MCTS 搜索 |
| `SearchNode` | search | dataclass | 搜索树节点 |
| `MoLegoTrainer` | training | class | 三阶段训练管理器 |
| `EarlyStopping` | training | class | 早停机制 |
| `InferencePipeline` | inference | class | 端到端推理管线 |
| `PDBbindDataset` | data | Dataset | PyTorch Dataset (含缓存) |
| `PocketExtractor` | data | class | 口袋提取 |
| `PDBbindProcessor` | data | class | PDBbind 数据处理 |
| `LigandDecomposer` | data | class | BRICS/Murcko 分解 |
| `PackageBuilder` | packaging | class | PyInstaller 打包 |
