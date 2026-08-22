# PROJECT.md — MoLego 动态状态板

> **状态快照：2026-08-21。** 本文件回答“现在做到哪、证据在哪、什么尚未发生”。执行规则见 [`AGENTS.md`](AGENTS.md)，研究解释见 [`RESEARCH_DIARY.md`](RESEARCH_DIARY.md)。

> **当前边界：项目主线止步于正式 Stage 1 训练启动前。** Stage 1 全量数据已经完成预处理，真实数据训练耗时已经完成工程估算；尚未登记或运行正式 Stage 1 训练，仓库中没有可作为科学结果的 Stage 1 checkpoint。是否接受当前耗时区间并启动训练，由研究者另行决定。

---

## 1. 一页状态

| 项目 | 当前事实 |
|---|---|
| 项目方向 | Interaction-driven Geometric Molecular World Model（口袋相互作用场、碎片规划、硬约束与几何精修） |
| 版本基线 | `0.1.0`；AllAI 开工前基线 commit `4a42654`；当前位于 `feature/molego-allai`，功能改动尚未提交 |
| 主线里程碑 | **训练前工程准备完成，正式 Stage 1 训练未开始** |
| Stage 1 数据 | EXP-010 completed：17,884 valid、5 excluded、140 shards、约 4.33 GB |
| Stage 1 计时 | EXP-015 completed：50 epochs 中心估算 7.87 h，规划区间 7.16–11.03 h；仅工程估算 |
| Stage 1 模型 | 随机初始化代码路径可执行；**无正式训练 checkpoint、无性能结论** |
| Stage 2 | Architect + 冻结 TamGen decoder 的工程 smoke 已完成；使用工程 fixture / 未训练 Stage 1，不是生成质量验证 |
| Stage 3/4 | 硬门槛、多分支和确定性力场精修已有工程验证；真实模型质量与 TargetDiff 路径未验证 |
| MoLego-AllAI | 单分支、每轮五候选/两次 AI 调用、build 后必选 Stage 3、固定姿态 Vina、Meeko、药化报告与严格协议已实现；另有 HTTP/WebSocket provider 分叉 conformance 路径，EXP-018 仅 planned、尚未联网；无真实靶点/API 设计结论 |
| 最近全量测试记录 | 2026-08-21：`407 passed in 5.66s`（含 AllAI provider HTTP/WebSocket conformance 离线回归） |
| 科学结论 | 尚无模型性能、活性、亲和力、成药性或论文主结果结论 |
| 下一决策点 | 研究者选择先运行分层 Glide XP/SEA pilot 以冻结数据口径，还是先按几何弱监督基线另行登记正式 Stage 1 训练 EXP |

### 里程碑

| 里程碑 | 状态 | 证据 / 说明 |
|---|---|---|
| M0：目录、EXP 与证据制度 | 完成 | EXP-000 |
| M1：Stage 1 Dataset、真实数据 smoke、全量预处理 | **完成** | EXP-003、EXP-006、EXP-008、EXP-010 |
| M1.5：正式训练前耗时评估 | **完成** | EXP-015；不等同于模型训练 |
| M2：Stage 1–3 正式训练与消融 | **未开始** | 当前状态板在此之前停止 |
| M3：论文主结果与图表追溯 | 未开始 | 依赖 M2 正式证据 |

### 当前明确没有发生的事

- 没有运行 50-epoch Stage 1 正式训练。
- 没有产生可用于 Stage 2 正式训练的 Stage 1 checkpoint。
- 没有完成 Stage 2/3 的真实监督训练、校准或泛化评估。
- 没有安全加载并验证真实 TargetDiff 模型。
- 没有任何 smoke loss 被认定为科学指标。
- 没有运行真实供应商 AI、真实靶点 AllAI 设计或完整多阶段 Lilly Rules pipeline。

---

## 2. Stage 1 训练前准备证据

### 2.1 全量数据：EXP-010

正式证据：

- [`experiments/EXP-010_stage1_pdbind_v3_preprocess_resume.md`](experiments/EXP-010_stage1_pdbind_v3_preprocess_resume.md)
- [`results/EXP-010/preprocess_stage1.json`](results/EXP-010/preprocess_stage1.json)
- [`configs/experiments/exp_010_stage1_pdbind_v3_preprocess_resume.yaml`](configs/experiments/exp_010_stage1_pdbind_v3_preprocess_resume.yaml)

| 指标 | 值 | 解释 |
|---|---:|---|
| Raw index entries | 19,037 | 过滤策略之前 |
| Loader-retained entries | 17,889 | 排除 1,148 个 covalent / incomplete 注释条目；两类有重叠 |
| Valid / excluded | 17,884 / 5 | 5 个 RDKit SDF parse/sanitize 失败 |
| Train / validation / test | 14,471 / 1,852 / 1,561 | exact-sequence-group split，无组间重叠 |
| Shards | 140 | 恢复并校验 EXP-009 的已有 shards 后完成 |
| Processed bytes | 4,325,782,961 | 约 4.33 GB |
| Schema | `stage1-cavity-v3-pocket2mol10` | 完整残基 pocket10 + ligand-defined cavity query |

数据主目录为 `data/processed/pdbbind_stage1_v3/`；实验命令与 JSON 中的 `data/processed/PD9E98~1/` 是同一 NTFS 目录的短路径别名。原始 PDBbind 位于 `data/raw/`，保持只读。

### 2.2 训练成本：EXP-015

正式证据：

- [`experiments/EXP-015_stage1_training_timing.md`](experiments/EXP-015_stage1_training_timing.md)
- [`results/EXP-015/stage1_timing.json`](results/EXP-015/stage1_timing.json)
- [`configs/experiments/exp_015_stage1_training_timing.yaml`](configs/experiments/exp_015_stage1_training_timing.yaml)

| 指标 | 值 |
|---|---:|
| 精度 / GPU | BF16 mixed / RTX 5080 |
| 计时样本 | 5 warmup + 30 train + 10 validation batches |
| Train / validation batches per epoch | 5,639 / 692 |
| Estimated seconds per epoch | 566.97 s |
| 50 epochs 中心估算 | 7.87 h |
| 50 epochs 规划区间 | 7.16–11.03 h |
| Peak CUDA allocated / reserved | 3.69 / 9.28 GB |

EXP-015 使用随机初始化模型和短时参数更新，只测工程吞吐。它不证明收敛、生成质量、口袋条件响应或任何科学效果；估算还不包含中断，并非精确工期保证。

### 2.3 训练前门槛

- [x] cu128 / RTX 5080 环境 smoke（EXP-001）
- [x] Dataset、collate 与 AMP 工程链路（EXP-003）
- [x] 真实 PDBbind bounded smoke（EXP-006 / EXP-008）
- [x] 全量预处理、排除记录与无组间重叠 split（EXP-010）
- [x] 真实数据训练/验证吞吐与显存估算（EXP-015）
- [ ] 研究者确认是否接受训练时间与科学方案
- [ ] 为正式 Stage 1 训练申请新的 EXP、冻结配置并执行

本项目当前状态止于最后两个未勾选项之前。本次文档更新不申请训练 EXP，也不执行训练。

---

## 3. 当前可核验能力与限制

| 可核验的工程能力 | 尚不能可靠声称 / 运行 |
|---|---|
| `pytest tests/` 的既有全量回归记录 | Stage 1 已训练或已收敛 |
| PDBbind verify、Stage 1 全量预处理与恢复 | Stage 1 checkpoint 具有药物设计能力 |
| processed Dataset 加载、预算 batch、CUDA BF16 前后向 | Stage 2/3 真实监督训练与生成质量 |
| Stage 1 pocket/cavity 分析代码路径 | 活性、亲和力、docking、合成性或泛化结论 |
| 统一 State–Action–Observation 协议与 RDKit 动作回放 | 已校准的 Planner 分支偏好 |
| Stage 2 多分支与 Stage 3 硬门槛工程语义 | 使用真实 TargetDiff checkpoint 的位姿恢复 |
| Stage 4 受约束 MMFF94s/UFF 与立体化学保持 smoke | 真实晶体 pose 恢复或结合能改善 |

### Stage 2 / Stage 4 的定位

- **EXP-007 / EXP-013**：证明官方 TamGen decoder 映射、冻结边界、adapter/head 梯度和六类 RDKit graph action 在工程上可组合；不证明分子质量。
- **EXP-011 / EXP-012 / EXP-014**：保留失败证据并验证确定性力场、拓扑/立体化学保持与门控；TargetDiff 实际模型调用仍为 0。
- 这些支线不会改变主线状态：没有正式 Stage 1 checkpoint 时，不得把它们描述为已完成的训练系统。

---

## 4. 代码、配置与数据位置

在 WSL 中激活 `molego` 后，于 `/mnt/d/MolLego` 执行。正式 run 仍须遵守 `AGENTS.md` 的 EXP 规则。

| 位置 | 当前作用 / 状态 |
|---|---|
| `scripts/main.py` | argparse 主入口；`preprocess-stage1`、`analyze-stage1`、`train`、`infer`、`design` 子命令；默认根配置会尝试 Hydra compose，失败才回退 legacy defaults |
| `scripts/setup_pdbbind.py` | PDBbind 布局准备与 verify |
| `scripts/run_stage1_timing.py` | EXP-015 的有界吞吐测量；不是正式训练入口 |
| `scripts/run_architect_stage2_smoke.py` | Architect Stage 2 工程 smoke |
| `scripts/run_stage4_smoke.py` | Stage 4 力场 / 立体化学工程 smoke |
| `configs/config.yaml` | Hydra 组合根；包含 model、stage2_model、training、data、design、planner_backend、evaluation groups |
| `configs/experiments/` | 已有 EXP-007～015 的相关实验配置；不再是空目录 |
| `configs/training/default.yaml` | 分阶段训练超参；当前单卡 RTX 5080 基线 |
| `molego/data/` | Stage 1 PDBbind Dataset、预处理、split、cavity geometry 与 budget batching |
| `molego/world_model/` | Stage 1 interaction world model 与 pocket context/report |
| `molego/planner/`、`molego/design/` | legacy / Architect 路径、统一协议、分支 Episode 与 Planner backend |
| `molego/constructor/` | RDKit action execution、约束和 Stage 4 structure refiner / TargetDiff adapter |
| `molego/training/` | Stage 1 分阶段训练及 Architect Stage 2 工程训练支持 |
| `molego/utils/paths.py` | `results/local_dev/` 与 `results/EXP-XXX/` 路径分流 |
| `tests/test_*.py` | 单元与集成测试；测试数量只在本状态板按已核验时间记录 |
| `data/raw/` | 原始数据，只读 |
| `data/processed/pdbbind_stage1_v3/` | EXP-010 完成的 Stage 1 全量 processed Dataset |

辅助脚本如 `preliminary_train.py`、`run_full_training.py`、`extract_and_train.py` 属历史/辅助入口；正式训练应以当次冻结配置和已登记 EXP 所指定的命令为准，不能仅因脚本存在就认定可用于正式结果。

---

## 5. 实验摘要

完整状态只以 [`experiments/registry.csv`](experiments/registry.csv)、对应实验日志和结果 JSON 为准。

| EXP | 状态 | 可支持的事实 |
|---|---|---|
| 000 | completed | 仓库与证据制度基线 |
| 001 | completed | WSL / cu128 / RTX 5080 环境可用；非训练 |
| 002 | failed | FP16 mask overflow 失败证据 |
| 003 | completed | dtype-safe mask 后 mock AMP 链路通过 |
| 004 / 005 | failed | WSL/NTFS 索引性能排障证据 |
| 006 / 008 | completed | 真实 PDBbind bounded Stage 1 工程 smoke |
| 007 | completed | 官方 TamGen decoder 240/240 层映射与 finite forward |
| 009 | failed | 全量预处理中断，partial shards 保留 |
| 010 | completed | 恢复并完成全量 Stage 1 v3 processed Dataset |
| 011 | failed | Stage 4 runner 控制流失败证据 |
| 012 / 014 | completed | 确定性 Stage 4 与指定手性探针工程 smoke |
| 013 | completed | Architect + 冻结 TamGen decoder 工程 smoke |
| 015 | completed | 正式 Stage 1 训练前的工程耗时估算；非模型训练 |
| 016 | failed | AllAI 工具链各组件运行成功，但 Lilly conda 版本取证适配器错误；失败证据保留 |
| 017 | completed | 现有 `molego` 环境内 Vina fixed `score()`、Meeko、Lilly `iwdemerit` 组件及 torch/RDKit 版本兼容性通过；仅合成工程 fixture |
| 018 | failed | 凭据已安全注入，但首个 HTTP Responses POST 返回 403；0/8 检查完成，WebSocket 未启动，失败证据保留 |
| 019 | failed | 显式 User-Agent 后 HTTP structured response 完成；WebSocket 收包以 1011 关闭，聚合上下文检查未完成 |
| 020 | failed | 标准顺序 lineage wire 仍在首个 WebSocket 收包时 1011；本机 Codex 显示缺少版本化 beta 握手 header |

下一 EXP 编号不得在本文件中预分配；实际运行前按 `AGENTS.md` 检查 registry、日志、配置和结果目录，避免并发占号。

---

## 6. 当前开放项与决策边界

### 当前主线决策

研究者决定先运行分层 Glide XP/SEA pilot 以冻结数据口径，还是接受 EXP-015 给出的 7.16–11.03 h 规划区间并先训练几何弱监督基线。任一路径都必须另行登记 EXP；作出决定前，Agent 不应擅自启动正式数据导出或训练，也不得把 timing benchmark 延伸成正式训练。

### 不改变当前边界的工程债

- 核对 [`docs/plan.md`](docs/plan.md) 与当前代码，避免历史 stub 状态继续漂移。
- 继续把设计文档中的 v2 / 层次化 Planner 设想与当前已实现路径分开。
- TargetDiff 依赖、安全 checkpoint 构建和真实 `pos_only` smoke 仍待独立授权与 EXP。
- Stage 2 真实轨迹监督、分支偏好与阈值校准必须等待经过训练的 Stage 1 checkpoint 和研究者批准的数据方案。

这些事项是状态记录，不是本次自动执行计划。

---

## 7. Glide XP / SEA 工程接线（尚无数据 EXP）

- 已实现并测试 `glide-xp-v1` 规范化契约、JSONL→Parquet 打包入口、跨表/原子/pose/score/action 语义校验和只读 Stage1 overlay；精确字段见 [`docs/GLIDE_XP_DATA_CONTRACT.md`](docs/GLIDE_XP_DATA_CONTRACT.md)。
- Stage1 已具备 interaction family、方向、几何、显式局部 XP utility 与当前定位碎片状态的可选监督；缺失标签和 EXP-010 中缺失的 ligand role feature 会被 mask，不会静默当作零标签。
- 协议 schema 1.2 已可把 typed opportunity 和 formed/preserved/lost interaction delta 传给 Architect Stage2；当前 Planner 分数仍未校准，尚未生成或训练完整 PDBbind parent→child fragment counterfactual。
- `design` 的 PDB/PDBQT 路径现在要求给定参考配体来定义 pocket/query；`.pt` 路径必须已经包含 ligand-defined query。参考配体不自动等同于当前已满足碎片。
- 已只读审查 `data/contact/HSD17B13_interaction_residue_atom_dataset_20260811.xlsx`。该工作簿的 residue/atom events 来源是 SEA/MD，Glide CSV 为聚合 XP terms；两类来源在契约中保持分离。
- 尚未导出任何全 PDBbind XP package，尚未在本机验证 Schrödinger 专有提取器，尚未运行数据 smoke 或训练；因此未登记新 EXP，也没有新的科学性能结论。

---

## 7.1 MoLego-AllAI 工程分支（无真实设计 EXP）

- `molego design --design-mode allai` 已作为现有源码入口的可选路径接线，不创建独立工程或环境；协议与运行语义见 [`docs/ALLAI_DESIGN.md`](docs/ALLAI_DESIGN.md)。
- 协议 1.3 要求响应首尾码、恰好五个单步动作和放置信息；每轮一次 propose、一次 decide，完成第 4 轮后才允许结束，最大 8 轮。当前只保留一个活动分支，但 transcript 保存 branch-local history。
- reference 仅用于学习口袋位置、最多 15 个几何残基作用与同箱固定姿态基线；精确 canonical isomeric SMILES 复制硬拒绝，Morgan radius-2/2048 Tanimoto 仅报告。候选报告最多 10 个残基，并标记几何排序前三。
- 当前 `vina_fixed` 后端只调用 `Vina.score()`；`glide_sp` 是显式 `BACKEND_UNAVAILABLE` 占位，不回退。TargetDiff 默认被请求，但只有调用方注入哈希验证 backend 时才使用，否则证据化回退至受约束 RDKit MMFF94s/UFF。
- AI 碎片完成 RDKit 构建后，现强制复用 learned design 的 `RDKitStructureTool` 与 `GeometryConstraintTool` 作为 Stage 3 gate；拒绝发生在 Stage 4、Meeko、Vina 之前，检查数、能量和具体违规随候选报告返回 AI。
- EXP-017 只证明合成 fixture 下 Vina 1.2.7、Meeko 0.7.1、Gemmi 0.7.5 与 Lilly 1.0.1 `iwdemerit` 组件能在原 `molego` 环境共存；其 Vina 数字、Lilly 结果均不是药物质量、亲和力或活性结论。完整 Lilly 多阶段 driver/query 资产未安装。
- 源码已增加 `store=false` 的 Responses WebSocket 多 lane transport 与合成上下文 conformance runner。EXP-018 已读取仓库外凭据，但首个 HTTP Responses POST 返回 403，0/8 检查完成且 WebSocket 未启动；它不构成 provider 对话兼容性通过，也不会把当前单活动分支 episode 自动切换为 provider-state 多分支。
- 尚未登记真实靶点、真实 TargetDiff checkpoint 或 Glide SP 设计 EXP；这些动作仍需研究者指定目标、验收口径并另行登记。EXP-018 不是靶点设计 EXP。

---

## 7.2 MoLego-AllAI Stage4-off 批次增量（2026-08-21）

- 当前实现与验收口径以 [`docs/ALLAI_BATCH_RUNTIME.md`](docs/ALLAI_BATCH_RUNTIME.md) 为准；它覆盖 7.1 和旧 [`docs/ALLAI_DESIGN.md`](docs/ALLAI_DESIGN.md) 中“默认 Stage 4/TargetDiff-RDKit refine”和“药化指标仅报告、不形成终态门槛”的过时描述。
- AllAI 默认完全跳过 Stage 4，Stage 3 重建坐标直接进入 Meeko 与 fixed-pose Vina；旧 Stage 4 源码分支保留但不属于当前默认链。
- 已实现 DiffDynamic split-local 只读选择、严格终态 Vina/QED/SA/PAINS/Lipinski/Lilly 门槛、未达标继续生长、有界独立 episode 批次、批内 canonical isomeric SMILES 去重、原子 manifest 恢复及包含重试的 provider wire-attempt 总预算。
- 当前分支增量提交为 `3ed11d0`、`664895a`、`c00e206`、`07a1225`、`b45c880`；GitHub 推送仍因本机到 `github.com:443` 连接重置而未完成。`data/contact/` 保持未跟踪且未纳入提交。
- 当前最终工程验证：`pytest -q tests` 为 `434 passed in 6.04s`；`compileall`、两个 CLI `--help` 与 `git diff --check` 均须在交付前保持退出码 0。普通测试不构成真实分子生成或科学结果。
- `EXP-018` 已从本地 auth JSON 安全注入凭据并运行；首个 HTTP Responses POST 返回 403，真实退出码 1，`results/EXP-018/` 已冻结为失败证据。只读诊断确认同一凭据可以读取模型目录且目录包含 `gpt-5.6-luna`，因此下一步是以显式安全 User-Agent 修复请求兼容性，并在新 EXP 重试。
- `EXP-019` 验证显式 User-Agent 已使 HTTP Responses strict-schema 调用完成，但 WebSocket 收包以 1011 关闭。当前最小修复方向是移除非标准 wire `stream_id`，使用与 HTTP 同形的 `response.create` 和 `previous_response_id`，在单连接内顺序维护本地 lane 标签；该推断仍须新 EXP 验证。
- `EXP-020` 去除 wire `stream_id` 后仍以相同 1011 失败，说明该变化单独不足以修复 provider。只读检查本机 `codex-cli 0.145.0` 显示 Responses WebSocket 握手包含 `OpenAI-Beta: responses_websockets=2026-02-06`，而 MoLego 尚未发送；下一次只验证这个具体差异。
- provider 对话重试成功前不启动真实 DiffDynamic 数据 smoke、第一个分子或 seed 42/43 的两个 10 分子批次；这些后续运行都必须各自申请新 EXP，不得预占编号或覆盖失败证据。

## 8. 事实来源速查

| 要确认的内容 | 权威路径 |
|---|---|
| Agent 如何操作 | [`AGENTS.md`](AGENTS.md) |
| 当前阶段与边界 | 本文件 |
| EXP 状态与命令 | [`experiments/registry.csv`](experiments/registry.csv) + `experiments/EXP-*.md` |
| 实验数字 | 对应 `results/EXP-XXX/*.json` |
| Stage 1 全量数据 | `results/EXP-010/preprocess_stage1.json` |
| Stage 1 训练成本 | `results/EXP-015/stage1_timing.json` |
| Glide XP / SEA 数据契约 | [`docs/GLIDE_XP_DATA_CONTRACT.md`](docs/GLIDE_XP_DATA_CONTRACT.md) |
| MoLego-AllAI 协议与边界 | [`docs/ALLAI_DESIGN.md`](docs/ALLAI_DESIGN.md)；EXP-016/017 结果及 planned [`EXP-018`](experiments/EXP-018_allai_provider_conversation_smoke.md) |
| 环境实测 | `results/EXP-001/smoke_env.json`、`smoke_import.json` |
| 研究解释 | [`RESEARCH_DIARY.md`](RESEARCH_DIARY.md) |
| 训练设计（不等于已实现） | [`docs/TRAINING_DESIGN.md`](docs/TRAINING_DESIGN.md) |
| 细粒度历史开放项 | [`docs/plan.md`](docs/plan.md) |

---

## 9. 维护

- 最近更新：2026-08-21（EXP-020 标准顺序 wire 仍 1011；证据已保留，下一步验证缺失的 Responses WebSocket beta header）。
- 本文件只写动态事实与下一决策点；稳定执行规则只写入 `AGENTS.md`。
- 状态变化时，先更新 §1 和相关证据章节；不得用计划替代已完成证据。
- 下次检查：研究者决定 XP/SEA pilot 与几何弱监督基线训练的先后顺序时。
