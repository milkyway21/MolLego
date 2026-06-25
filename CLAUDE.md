# CLAUDE.md — MoLego 项目配置

## 项目身份

MoLego (Interaction-driven Geometric Molecular World Model)
- 目标: 构建完整的 MoLego 系统并发表高质量科研论文 (Nature/ICML/NeurIPS 级别)
- 领域: 计算药物设计 + 几何深度学习 + 分子生成
- 角色: 计算药物学专家，擅长深度学习和药物化学

## 代码风格

- Python 3.11+, 类型注解全部使用
- PyTorch 为主框架，所有 nn.Module 必须有完整的 forward() 和文档
- RDKit 处理分子操作，禁止手写化学规则（除非 RDKit 不支持）
- 配置使用 Hydra YAML，禁止硬编码超参数
- 测试使用 pytest，核心模块必须有单元测试

## 项目架构 (三层解耦)

```
第一层: Interaction World Model
  ├── SE(3) Pocket Encoder (SE3-Transformer, 20.47M params)
  ├── Interaction Field Analyzer
  └── Multi-Hotspot Parallel Exploration Engine

第二层: Molecular Planner
  ├── Language-Guided Fragment Generator (SwiGLU Transformer Decoder)
  ├── Chemical Action System (12 actions)
  └── Fragment Vocabulary (~200 fragments, 9 categories)

第三层: Geometric Constructor
  ├── Geometry & Energy Constraint Engine (8 validators)
  ├── Diffusion-based Geometric Refiner (AlphaFold2-style attention)
  └── Molecular Validation System

支撑模块: Tree Search (Beam+MCTS), Scoring, Surrogate Affinity (EquiBind), VinaDock
```

## 训练流程 (分阶段)

1. Stage 1: Interaction Foundation (50 epochs) — 学习蛋白-配体相互作用场
2. Stage 2: AR Molecular Planner (30 epochs) — 学习药物化学规划策略
3. Stage 3: Diffusion Refiner (20 epochs) — 学习连续3D几何精修
4. Joint Finetune (5 epochs, lr=1e-6) — 轻量联合优化

每阶段冻结前序参数，禁止端到端重训。

## 核心文件速查

- 统一状态: `molego/core/molecular_state.py` — MolecularState 贯穿全系统
- 碎片词汇: `molego/core/fragment_token.py` — FragmentToken + ChemicalAction
- 相互作用场: `molego/core/interaction_field.py` — Hotspot + InteractionField
- 口袋编码器: `molego/world_model/pocket_encoder.py` — SE3PocketEncoder
- 碎片生成器: `molego/planner/fragment_generator.py` — SwiGLU Transformer
- 碎片数据库: `molego/planner/fragment_database.py` — ~200 fragments
- 约束引擎: `molego/constructor/constraint_engine.py` — 8个化学校验器
- Diffusion精修: `molego/constructor/diffusion_refiner.py` — DDPM + torsion
- 训练器: `molego/training/trainer.py` — 4阶段训练管理
- 推理流水线: `molego/inference/pipeline.py` — 端到端推理
- 数据处理: `molego/data/dataset.py` — PDBbind/CrossDocked/伪轨迹

## 论文写作规范

- 遵循 Nature/ICML 格式，IMRAD 结构
- 所有实验必须可复现，使用固定 seed (42)
- 图表使用 scientific-diagram-generation 和 matplotlib
- 引用使用 citation-management
- 方法部分使用 generate-scientific-method-section

## 关键 Skills (自动加载)

- rdkit, chemistry, deepchem, medchem — 化学信息学
- pytorch-lightning, pytorch-patterns, deepspeed — 深度学习训练
- scientific-writing, scientific-diagram-generation — 论文写作
- literature-review, pubmed-search, arxiv-search — 文献调研
- autodock-docking-engine, diffdock, pdb-database — 分子对接
- tooluniverse-drug-research — 药物研发工具链

## 硬件目标

- 4×48GB NVIDIA RTX 5880 Ada Generation
- Linux 系统, CUDA 12.0+
- DDP 分布式训练

## 待完成项 (优先级)

1. InferencePipeline._expand_state() — 接入真实 planner（占位逻辑）
2. TreeSearchEngine._default_expand() — 接入真实 planner（占位随机逻辑）
3. utils/ 模块补充
4. VinaDock PDBQT 支持完善
5. packaging 可执行封装
6. 单元测试覆盖
7. 论文初稿撰写
