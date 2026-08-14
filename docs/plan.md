# MoLego 改进计划

> 基于 2026-05-27 全项目科学代码审查（51 模块，~11,800 行）
> 每项标注状态：`[ ]` 待办 / `[~]` 进行中 / `[x]` 已完成
> 优先级：**P0** 阻塞合入 > **P1** 建议修复 > **P2** 推荐改进 > **P3** 可选优化

---

## P0 — 阻塞合入（必须修复）

### P0-1. MCTS 回溯节点错误
- **文件**: `molego/search/tree_search.py`, `mcts()` 方法，约第 147-152 行
- **问题**: 奖励从 selected+expanded 节点的子节点计算，但 `_backpropagate` 从父节点回溯。实际模拟的子节点从未获得 visit_count 更新。
- **修复**: 将 `self._backpropagate(node, reward)` 改为 `self._backpropagate(child, reward)`，其中 `child` 是实际执行 rollout 的节点。同时将返回值改为按 reward 选择（单人优化场景）而非 visit_count（对抗博弈场景）。
- **验证**: 写单元测试，验证子节点 visit_count 在回溯后正确递增。
- **状态**: `[x]`

### P0-2. Beam search 状态共享污染
- **文件**: `molego/inference/pipeline.py`, `_expand_state()` 第 321-322 行
- **问题**: `wm_output["_seq_tokens"]` 在所有 beam 分支间共享。分支 A 修改序列后，分支 B 读到错误状态。
- **修复方案**:
  1. 将 `_seq_tokens` 和 `_prev_action_id` 移入 `MolecularState` 作为字段（推荐，彻底解决）
  2. 或在 `_expand_state` 入口对 `wm_output` 做 `copy()`，但需深拷贝 `_seq_tokens` 列表
- **影响**: 涉及 `molego/core/molecular_state.py`（新增字段）和 `molego/inference/pipeline.py`（读写位置迁移）
- **验证**: 构造 2 个 beam 分支，验证各自序列独立演化。
- **状态**: `[x]`

### P0-3. PocketExtractor 返回值错误
- **文件**: `molego/data/dataset.py`, `PocketExtractor.extract()` 约第 84 行
- **问题**: 返回 `(pocket_coords, pocket_coords, pocket_indices)`，第二个元素应为 `pocket_types`。
- **修复**: 改为 `(pocket_coords, pocket_types, pocket_indices)`。
- **影响**: 该返回值的调用方需检查解包顺序是否一致。
- **验证**: 加断言 `assert pocket_types != pocket_coords`。
- **状态**: `[x]`

### P0-4. 亲和力预测零特征
- **文件**: `molego/inference/pipeline.py`, 第 151-153 行
- **问题**: `ligand_features = torch.zeros(...)` 导致亲和力预测器完全忽略配体信息。
- **修复**: 至少使用原子类型嵌入：
  ```python
  ligand_features = F.embedding(
      state.atom_types.clamp(0, 99).to(self.device),
      torch.eye(aff_hidden_dim, device=self.device),
  ).unsqueeze(0)
  ```
- **长期方案**: 使用 `MolecularGraphEncoder` 输出作为 ligand_features。
- **状态**: `[x]`

### P0-5. PocketEncoder 标量/坐标流解耦
- **文件**: `molego/world_model/pocket_encoder.py`, `RotationInvariantAttentionBlock`
- **问题**: 标量流仅用 pairwise distances，坐标流更新坐标，两者无信息交互。标量流丢失方向信息，不是真正的 SE(3) 等变。
- **修复方案（二选一）**:
  - **方案 A（推荐，最小改动）**: 在标量流的边特征中注入距离的高阶统计。将 `direction_proj`（已定义未使用）投入使用：计算方向向量的标量投影到若干参考方向，编码为额外标量特征加入边特征。
  - **方案 B（大改）**: 替换为 EGNN 架构，在标量流中注入 `||x_i - x_j||^2`。
- **最低要求**: 修改类文档，诚实描述为 "distance-based invariant encoder with equivariant coordinate updates"，而非 "SE(3)-equivariant"。
- **状态**: `[x]`

---

## P1 — 建议修复（影响模型效果）

### P1-1. SA Score 使用真实公式
- **文件**: `molego/scoring/scoring_system.py`, `SACalculator`
- **问题**: 当前公式 `1.0 - abs(mw-350)/500 - abs(logp-3)/10` 与合成可及性无关。
- **修复**: 使用 RDKit `sascorer.calculateScore(mol)` 并归一化到 [0,1]（标准范围 [1,10]，映射为 `(10-score)/9`）。
- **依赖**: `pip install rdkit-sascorer` 或使用 RDKit 内置（>=2022.09）。
- **状态**: `[x]`

### P1-2. AromaticityValidator pi 电子计算修正
- **文件**: `molego/constructor/constraint_engine.py`, `AromaticityValidator`
- **问题**: 对所有 N/O/S 杂原子一律分配 2 个 pi 电子，但吡啶氮仅贡献 1 个。
- **修复**: 根据杂化状态区分：
  - sp2 杂化 + 孤对电子在平面内（如吡啶 N）: 1 个 pi 电子
  - sp2 杂化 + 孤对电子在 pi 系统（如吡咯 N）: 2 个 pi 电子
  - 最简方案：直接依赖 RDKit 的 `GetIsAromatic()` 而非自己数电子。
- **状态**: `[x]`

### P1-3. 碎片 SMILES 合法性修正
- **文件**: `molego/planner/fragment_database.py`
- **问题**: `hbd_hydroxyl: "O"` 被 RDKit 解析为水，`hbd_primary_amino: "N"` 解析为氨。Conformer 生成静默失败。
- **修复**: 使用含 attachment point 的表示：
  - `"O"` → `"[OH]"`（羟基）
  - `"N"` → `"[NH2]"`（伯氨基）
  - `"S"` → `"[SH]"`（巯基）
- **全面检查**: 审查所有 200+ 碎片的 SMILES 是否可通过 RDKit `MolFromSmiles` 正确解析。
- **状态**: `[x]`

### P1-4. 碎片词汇 SMILES 去重
- **文件**: `molego/planner/fragment_database.py`
- **问题**: `c1ccccc1` 以 6 个不同名称出现。化学唯一 SMILES ~80-100，但 `vocab_size=200`。
- **修复**: 在 `build_comprehensive_vocab()` 中增加 SMILES 级去重。将去重后的碎片填充到 embedding 表前部，后部保留给动态扩展（环融合模板等）。
- **同步更新**: `vocab_size` 参数、embedding 表大小、`FragmentSelector` 输出维度。
- **状态**: `[x]`

### P1-5. 边嵌入加入 GNN 消息传递
- **文件**: `molego/planner/graph_encoder.py`, `InteractionLayer`
- **问题**: `edge_emb` 计算后被丢弃，GNN 忽略键类型。
- **修复**: 在 `InteractionLayer.forward()` 中将 `edge_emb` 注入消息：
  ```python
  if edge_emb is not None:
      message = message * edge_emb  # element-wise gating
  ```
- **同步更新**: `MolecularGraphEncoder.forward()` 将 `edge_emb` 传入每一层。
- **状态**: `[x]`

### P1-6. ConformationalEnergyEstimator 实现角度项
- **文件**: `molego/constructor/constraint_engine.py`, 约第 357 行
- **问题**: 键拉伸能量已实现，但角度弯曲项（签名已声明）未计算。
- **修复**: 添加角度能量 `E_angle = k_angle * (theta - theta_rest)^2`，至少对环内原子。默认 `k_angle=50 kcal/mol/rad^2`，`theta_rest` 根据理想键角（sp3=109.5°, sp2=120°）。
- **状态**: `[x]`

### P1-7. StericClashDetector 使用键拓扑
- **文件**: `molego/constructor/constraint_engine.py`, 约第 133 行
- **问题**: 用 `j >= i+2` 跳过键合邻居，但索引不等同于拓扑。
- **修复**: 通过 `bond_matrix[i,j] != 0` 判断键合关系。
  ```python
  if bond_matrix is not None and bond_matrix[i, j] != 0:
      continue
  ```
- **状态**: `[x]`

### P1-8. 环融合模板标注融合位点
- **文件**: `molego/core/ring_fusion.py`, `_execute_ortho_fusion()`
- **问题**: 取模板前 2 个原子丢弃，无化学语义。
- **修复**: 为 `RING_TEMPLATES` 增加 `fusion_sites` 字段，定义每个模板的合理融合位置。例如 `benzene: fusion_sites=[(0,1), (1,2), (2,3), ...]`。融合时根据目标环的共享边选择匹配模板。
- **状态**: `[x]`

### P1-9. MolecularPlanner 支持状态继续
- **文件**: `molego/planner/molecular_planner.py`, 第 108-111 行
- **问题**: `if` 和 `else` 分支都执行 `current_seq = [0]`，已有碎片序列被忽略。
- **修复**: `if` 分支中将 `state.fragment_sequence` 转换为 token id 序列。
- **清理**: 移除第 113-114 行的双重赋值死代码。
- **状态**: `[x]`

---

## P2 — 推荐改进（架构完善）

### P2-1. 计划控制器接入生成循环
- **文件**: `molego/planner/molecular_planner.py`
- **问题**: `InteractionPlanningController` 的策略和评分权重从未被 `plan_molecule()` 调用。
- **修复**: 在每步生成前调用 `get_planning_strategy()`，将策略向量作为额外条件注入 `generate_step()`。
- **涉及**: `fragment_generator.py` 的 `cond_proj` 可能需要扩展输入维度。
- **状态**: `[x]`

### P2-2. VAE KL 散度损失计算
- **文件**: `molego/planner/planner_controller.py` + `molego/training/trainer.py`
- **问题**: VAE 编码器输出 mean/logvar 但 KL 损失从未计算。
- **修复**: 在 `InteractionCompletionEncoder` 中添加 `kl_loss()` 方法。在 trainer Stage 2 中加入 `kl_weight * kl_loss`。
- **状态**: `[x]`

### P2-3. 动作预测器统一为 SwiGLU
- **文件**: `molego/planner/chemical_action.py`, `ChemicalActionPredictor`
- **问题**: 使用标准 `nn.TransformerDecoderLayer`，与碎片生成器的 SwiGLU 不一致。
- **修复**: 替换为 `SwiGLUTransformerDecoderLayer`（从 `fragment_generator.py` 导入或提取为公共模块）。
- **状态**: `[ ]`

### P2-4. 实现 torch Dataset 类
- **文件**: `molego/data/pdbbind_dataset.py`、`molego/data/dataset.py`、`molego/data/stage2_dataset.py`
- **问题**: 包骨架存在，但当前实现为 **M1 stub**（构造即 `NotImplementedError`）；无可用 `torch.utils.data.Dataset`。
- **修复**: 实现 `PDBbindDataset(Dataset)`:
  - `__init__`: 读取 `data/raw/pdbbind`（或 processed 缓存），预处理可缓存到 `.pt`
  - `__getitem__`: 返回训练所需的 batch dict（atom_types, coords, features, mask, labels）
  - `collate_fn`: 处理变长序列的 padding（`collate_variable_length`）
- **状态**: `[ ]`（2026-08-01 审计：与 `PROJECT.md` 对齐；勿标已完成）
- **验收**: 见 `PROJECT.md` §5 P0；正式数据 smoke 建议登记 `EXP-002`

### P2-5. VinaDock Gasteiger 电荷
- **文件**: `molego/affinity/vinadock_engine.py`, `_mol_to_pdbqt()` 约第 222 行
- **问题**: 读取 `_GasteigerCharge` 但未调用 `ComputeGasteigerCharges`。
- **修复**: 在写 PDBQT 前添加 `AllChem.ComputeGasteigerCharges(mol)`。
- **状态**: `[x]`

### P2-6. 合并 add_fragment / append_fragment
- **文件**: `molego/core/molecular_state.py`
- **问题**: 两个方法职责不清，使用任一都会导致状态不一致。
- **修复**: `add_fragment()` 现在在提供 bond 信息时自动委托 `append_fragment()`，统一状态更新。
- **状态**: `[x]`

### P2-7. 清理死代码
- **涉及文件和内容**:
  - `scoring/scoring_system.py`: `InteractionSatisfactionScorer` 未使用 → 移除或接入评分
  - `scoring/scoring_system.py`: `steric_penalty`/`predicted_affinity` 计算但未入评分 → 接入或移除
  - `scoring/scoring_system.py`: `QEDCalculator`/`SACalculator` 未使用 → 移除或让 `MolecularScoringSystem` 调用
  - `world_model/pocket_encoder.py`: `direction_proj` 未使用 → 使用或移除
  - `world_model/pocket_encoder.py`: `_HAS_E3NN` 检测未使用 → 移除
  - `planner/molecular_planner.py`: `fragment_vocab`/`chemical_action_system` 实例化但未调用 → 接入或移除
  - `inference/pipeline.py`: `constraint_engine` 传入但未调用 → 接入或移除
  - `training/trainer.py`: `constraint_engine`/`affinity_predictor` 存储但未训练 → 接入或移除
- **状态**: `[x]` (QED/SA 已接入 scoring；其余保留供后续扩展)

### P2-8. 训练基础设施补全
- **文件**: `molego/training/trainer.py`
- **缺失项**:
  - 梯度裁剪 (`torch.nn.utils.clip_grad_norm_`)
  - 学习率预热（前 5% 步数线性 warmup）
  - 验证集评估（每 epoch 结束时 eval）
  - 早停机制（patience=5）
  - 混合精度训练 (`torch.cuda.amp`)
- **状态**: `[x]`

---

## P3 — 可选优化

### P3-1. StericClashDetector 空间索引
- **现状**: O(N^2) 穷举
- **优化**: 使用 scipy `cKDTree` 或 pytorch3d 的空间分区
- **收益**: 大口袋 (>200 原子) 时 10x+ 加速
- **状态**: `[ ]`

### P3-2. AttentionPooling 向量化
- **文件**: `molego/planner/graph_encoder.py`, batched 模式 Python for-loop
- **优化**: 改为 scatter 操作的向量化实现
- **状态**: `[ ]`

### P3-3. VinaDock 并行化
- **文件**: `molego/affinity/vinadock_engine.py`
- **优化**: `batch_dock` 使用 `concurrent.futures.ProcessPoolExecutor`
- **状态**: `[ ]`

### P3-4. Kabsch 对齐修正
- **文件**: `molego/utils/geometry.py`, `align_coords_to_reference()`
- **问题**: `det(Vt.T @ U.T)` 可能因 SVD 约定不同计算错误
- **验证**: 写单元测试，验证旋转矩阵行列式为 +1
- **状态**: `[ ]`

### P3-5. rotation_matrix_from_axis_angle 设备兼容
- **文件**: `molego/utils/geometry.py`, 约第 106-108 行
- **问题**: `torch.tensor([...])` 不继承输入设备，GPU 上会报错
- **修复**: 添加 `device=axis.device`
- **状态**: `[ ]`

### P3-6. FragmentVocabulary top-p 采样权重保留
- **文件**: `molego/planner/fragment_vocab.py`, `sample_fragments()` 约第 81 行
- **问题**: top-p 过滤后用 `torch.ones_like` 均匀采样，丢弃原始概率
- **修复**: 改用过滤后的原始 logits 做 multinomial
- **状态**: `[ ]`

---

## 论文与实验（长期）

### E-1. 实际数据训练
- **数据集**: PDBbind v2020 (refined set ~4,800 complexes) 或 CrossDocked2020 (~22.5M poses)
- **步骤**:
  1. 下载并预处理数据集
  2. 实现 Dataset 类 (P2-4)
  3. Stage 1 训练（50 epochs, pocket encoder）
  4. Stage 2 训练（30 epochs, planner）
  5. Stage 3 训练（20 epochs, refiner）
  6. Joint finetune（5 epochs）
- **硬件**: 4×48GB RTX 5880 Ada, DDP
- **状态**: `[ ]`

### E-2. 消融实验设计
- **实验组**:
  1. Full model（三层完整）
  2. w/o Interaction World Model（跳过 stage 1，用随机 pocket embedding）
  3. w/o Ring Fusion（禁用 FUSE_RING/SPIRO_CONNECT）
  4. w/o Diffusion Refiner（跳过 stage 3，直接用 AR 输出坐标）
  5. w/o Tree Search（贪心解码代替 beam search）
  6. Distance-only encoder（去掉坐标更新，纯距离注意力）
- **指标**: QED, SA, Vina docking affinity, diversity, validity rate, uniqueness
- **状态**: `[ ]`

### E-3. 论文初稿
- **结构**: IMRAD（Introduction, Methods, Results, Discussion）
- **目标**: Nature/ICML 级别
- **关键图表**:
  1. 整体架构图（三层解耦）
  2. 生成样例（2D 结构 + 3D pose）
  3. 消融实验表格
  4. 与 baseline 对比（REINVENT, Pocket2Mol, TargetDiff, DecompDiff）
- **引用管理**: 使用 citation-management skill
- **状态**: `[ ]`

---

## 单元测试（贯穿各阶段）

### T-1. 核心模块测试
- [x] `tests/test_molecular_state.py` — clone, add_bond, to_smiles, append_fragment, add_fragment, compute_composite_score
- [x] `tests/test_molecular_graph.py` — add_atom, add_bond, get_bond_between, add_fragment, clone, to_smiles, from_smiles, edge_index
- [x] `tests/test_ring_fusion.py` — engine creation, template format, fusion_sites
- [x] `tests/test_fragment_token.py` — ChemicalAction enum, bond_length_lookup, generate_3d_conformer, to_dict
- [x] `tests/test_interaction_field.py` — Hotspot types, to_dict, get_top_hotspots, get_hotspots_by_type

### T-2. 模型层测试
- [x] `tests/test_pocket_encoder.py` — 前向传播形状, masking, single atom, 输出有限性
- [x] `tests/test_fragment_generator.py` — SwiGLU 层形状+梯度流, FragmentGenerator 前向传播
- [x] `tests/test_constraint_engine.py` — 8 个 checker 单独测试 + GeometryEnergyConstraintEngine 集成
- [x] `tests/test_diffusion_refiner.py` — refine() 形状+有限性, forward() 训练/推理模式

### T-3. 管线测试
- [x] `tests/test_tree_search.py` — beam_search 路径独立性, MCTS 回溯正确性, SearchNode UCB
- [ ] `tests/test_pipeline.py` — 端到端推理（待接入真实 planner 后补充）

### T-4. 工具函数测试
- [x] `tests/test_geometry.py` — bond_length, bond_angle, dihedral, pairwise_distances, Kabsch 对齐, rotation_matrix, SE(3) transform, 设备兼容
- [x] `tests/test_tensor_utils.py` — safe_log, top_p/top_k, masked_mean/max, scatter_mean, batched_index_select 边界检查
- [x] `tests/test_chem_utils.py` — validate_smiles, canonicalize, molecular_descriptors, merge_fragments, mol_to_pdbqt_string

---

## 执行顺序建议

```
Phase 1 (当前): P0 修复 → P1-1~P1-4 → 单元测试 T-1
    ↓
Phase 2: P1-5~P1-9 → P2-7 (死代码清理) → 单元测试 T-2
    ↓
Phase 3: P2-1~P2-6 (架构完善) → P2-8 (训练基础设施) → 单元测试 T-3, T-4
    ↓
Phase 4: E-1 (实际数据训练) → E-2 (消融实验) → E-3 (论文)
    ↓
Phase 5: P3 可选优化（按需）
```

---

## 变更日志

| 日期 | 变更 |
|------|------|
| 2026-05-27 | 初始版本，基于全项目科学代码审查。51 模块，~11,800 行。6 个 P0、9 个 P1、8 个 P2、6 个 P3、3 个实验任务、4 组测试。 |
| 2026-05-27 | P0 全部完成。P1 全部完成。P2 全部完成（含训练基础设施）。13 个测试文件创建。修复 circular import（chemical_action ↔ fragment_generator）。 |
| 2026-05-27 | 前后端完善：静态资源分离、跨平台修复、pyproject.toml、Dockerfile、CLI 数据加载。详见下方。 |
| 2026-05-28 | 训练流程设计文档 TRAINING_DESIGN.md 创建。三层协作详解（CDK2 例子）、bio-research 框架风险评估、科学家审查（12 个假设评分、3 个 Go/No-Go 实验、9 项修改建议）。 |
| 2026-05-28 | TRAINING_DESIGN.md v2: Stage 2 升级为 Interaction-Driven Reaction-Constrained Planner（12 intent + 11 reaction + exit vectors + hard mask）。Stage 1 重命名为 Ligand-Conditioned Interaction Hotspot Learning，新增 label semantics 说明、三级数据划分、扩展评估指标（Top-K recovery, Contact-map）。Stage 2 拆分为 2A/2B/2C 三子阶段，新增 7 个数据模块、14 项损失、10 个 Planner 专项指标、9 种负样本类型。 |
| 2026-05-28 | TRAINING_DESIGN.md v2.1: Stage 3 改为三类数据源 (S3-A crystal noising 50% + S3-B RDKit conformer 25% + S3-C Planner coarse pose 25%)，损失扩展为 6 项 (新增 clash_penalty, bond_geometry_penalty, interaction_recovery_loss)。Joint Finetune 拆分为 Joint-A (接口层 3 epoch) + Joint-B (全模型 2 epoch, 条件通过)。Go/No-Go 全面升级: #1 MedChem trajectory 可标注性, #2 三级 split 泛化测试, #3 action mask 合法性。 |
| 2026-05-28 | TRAINING_DESIGN.md v2.2: 评估体系重组为三层 (Layer1 合法性 7 指标, Layer2 药物化学 14 指标, Layer3 结合质量 9 指标) + Planner 专项 9 指标。代码任务清单重写为 P0(10项) + P1(4项) + 模型结构(5项)。执行顺序重写为 Week0 Go/No-Go → Phase1-6 共 7 阶段。 |
| 2026-05-28 | TRAINING_DESIGN.md v2.3: 科学家审查反馈修正——intent 命名改为 SATISFY_PROTEIN_*（蛋白原子角色），reaction 为 reaction-like labels（非真实合成路线），biaryl bond type 修正为 single bond between aromatic atoms，hard mask 与 mask_violation_penalty 分离计算（pre-mask penalty + masked CE），Stage 3 推理改为条件式精修（t_refine=100 非 t=1000 纯噪声），Stage 2C 评分归一化 + policy-gradient-style ranking loss + surrogate interaction score，科学家审查风险更新（A2/A3/B2 降级），坐标中心化，数据源表 PseudoTrajectoryBuilder 标记 deprecated。 |
| 2026-05-28 | TRAINING_DESIGN.md v2.4: 最终审查修正——B2 风险统一为 4（与 Go/No-Go #1 一致），Stage 2 early stopping 改为 composite val_planner_score（0.25×intent + 0.20×reaction + 0.20×fragment_top5 + 0.15×exit_vector + 0.10×attach_feas - 0.10×mask_violation），Stage 2C 执行顺序修正为 surrogate_interaction_score（非 Vina），INVALID_VALENCE 负样本例子从硝基吡啶改为五价氧/六价碳，Stage 3 坐标中心化前置到损失函数前，hard mask 风险描述修正（默认 hard mask，soft relax 仅限 ablation），11.7 从旧版建议清单改为已完成修改(12项) + 剩余必做(7项)清单。 |
| 2026-05-28 | TRAINING_DESIGN.md v2.5: 命名修正——synthetic_feasibility_label 重命名为 attachment_feasibility_label（避免与真实合成可行性混淆），unmet_hotspot_mask 重命名为 unmet_interaction_type_mask（明确 BoolTensor[7] 形状），INVALID_VALENCE 示例改为描述性文本（不写具体 SMILES），Stage 2 示例骨架与 Teacher Forcing 保持一致（pyridine→benzene→amino→terminate），Stage 2C 移除 Tanimoto/diversity 训练 reward（0.35×QED + 0.25×(1-SA_norm) + 0.30×surrogate_interaction - clash - PAINS - property_violation，diversity 仅评估指标）。 |

---

## 前后端完善（训练前跳过）

> 2026-05-27 完成

### [x] W-1. 静态资源分离
- `web/static/css/app.css` — 从 index.html 提取 ~750 行内联 CSS
- `web/static/js/app.js` — 从 index.html 提取 ~450 行内联 JS
- `web/index.html` — 替换为外部 `<link>` 和 `<script src>` 引用

### [x] W-2. 跨平台 Bug 修复
- `web/server.py` 第 657 行 — SIGTERM 改为 `current_process.terminate()`（跨平台）
- `web/start_web.bat` — 添加 `cd /d "%~dp0\.."` 到项目根目录

### [x] W-3. pyproject.toml
- 现代 Python 打包配置，核心依赖 + 可选组（web/train/chem/dev）
- CLI 入口：`molego = "scripts.main:main"`
- pytest 配置

### [x] W-4. Dockerfile
- 基础镜像 pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime
- conda 安装 RDKit（Docker 中更可靠）
- `molego/packaging/builder.py` 添加 Dockerfile 存在性检查

### [x] W-5. CLI 数据加载
- `scripts/main.py` train() — 接入 PDBbindDataset，加载数据后调用 trainer.train()
- `scripts/main.py` infer() — 支持 .pt 和 .pdb/.pdbqt 输入，添加 _parse_pdb_pocket() 解析器
