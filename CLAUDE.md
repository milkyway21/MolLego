# CLAUDE.md — MoLego 速查（薄指针）

> **先读制度文件，再动手。**  
> 项目现状 / 脚本与数据住址 / 待办 → [`PROJECT.md`](PROJECT.md)  
> Agent 角色、命令、测试、风格、边界 → [`AGENTS.md`](AGENTS.md)  
> 研究思考（单一日记）→ [`RESEARCH_DIARY.md`](RESEARCH_DIARY.md)  
>  
> 本文件**不**重复权限百科；与 `AGENTS.md` 冲突时以 `AGENTS.md` 为准，项目事实以 `PROJECT.md` 为准。

## 项目身份（摘要）

MoLego：Interaction-driven Geometric Molecular World Model  
Agent 角色：AIDD（药学 × 计算机）科研执行与项目开发协作者；科学验收由研究者负责

## 架构速记

```
World Model → Molecular Planner → Geometric Constructor
+ Tree Search / Scoring / Affinity / VinaDock
训练：Stage1 场 → Stage2 AR → Stage3 Diffusion → 轻量 Joint（冻结前序）
```

## 核心文件索引

- `molego/core/molecular_state.py` — MolecularState
- `molego/core/fragment_token.py` — FragmentToken / ChemicalAction
- `molego/core/interaction_field.py` — Hotspot / InteractionField
- `molego/world_model/pocket_encoder.py` — SE3PocketEncoder
- `molego/planner/fragment_generator.py` — SwiGLU Transformer
- `molego/planner/fragment_database.py` — 碎片库
- `molego/constructor/constraint_engine.py` — 约束
- `molego/constructor/diffusion_refiner.py` — Diffusion 精修
- `molego/training/trainer.py` — 分阶段训练
- `molego/inference/pipeline.py` — 推理流水线
- `molego/data/` — 包骨架已在；Dataset 实现仍为 M1

## 实验（一句话）

正式 run → `registry.csv` + `experiments/EXP-XXX_*.md` → 产物只进 `results/EXP-XXX/`。细则见 `AGENTS.md` §6。

## 详细文档

- `docs/plan.md` · `docs/TRAINING_DESIGN.md` · `docs/PROJECT_STRUCTURE.md`
- `environments/README.md`
