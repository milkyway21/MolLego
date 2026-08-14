# MoLego 训练流程设计

> 待审批 — 2026-05-28 (v2.5: 命名修正 + 示例修正版)
> 基于全代码审查（trainer.py 684行, pdbbind_dataset.py 202行, dataset.py 992行, 及全部模型模块）
> v2 变更: Stage 2 升级为 Interaction-Driven Reaction-Constrained Molecular Planner，含层次化决策框架 (12 intent + 11 reaction + exit vectors)、7 个新预测头、3 个子阶段 (2A/2B/2C)、7 个新数据模块、14 项损失函数、10 个 Planner 专项指标
> v2.3 变更: 修正化学语义——intent 命名改为 SATISFY_PROTEIN_*（基于蛋白原子角色），reaction 为 reaction-like labels 非真实合成路线，biaryl bond type 修正，hard mask 与 mask_violation_penalty 分离计算，Stage 3 推理改为条件式精修（t_refine=100 非 t=1000），Stage 2C 评分归一化 + policy-gradient-style ranking loss，科学家审查风险更新（A2/A3/B2 降级），坐标中心化
> v2.4 变更: B2 风险统一为 4（与风险概况和 Go/No-Go #1 一致），Stage 2 early stopping 改为 composite val_planner_score，Stage 2C 执行顺序修正为 surrogate_interaction_score（非 Vina），INVALID_VALENCE 负样本例子修正，Stage 3 坐标中心化前置，hard mask 风险描述修正（默认 hard mask，soft relax 仅限 ablation），11.7 改为已完成/剩余必做清单
> v2.5 变更: synthetic_feasibility_label 重命名为 attachment_feasibility_label（避免与真实合成可行性混淆），unmet_hotspot_mask 重命名为 unmet_interaction_type_mask 并明确 BoolTensor[7] 形状，INVALID_VALENCE 示例改为描述性文本（不写具体 SMILES），Stage 2 示例骨架与 Teacher Forcing 保持一致，Stage 2C 移除 Tanimoto/diversity（仅用 QED+SA+surrogate_interaction+penalties 训练，diversity 仅评估指标）

---

## 一、科学设计总览

### 1.1 架构分层与训练策略的科学依据

MoLego 的三层架构（World Model → Planner → Refiner）采用 **渐进式模块化训练**，核心思想来自以下方法论：

| 层 | 科学类比 | 训练策略 | 依据 |
|----|----------|----------|------|
| World Model | AlphaFold2 Evoformer | 独立预训练 | 先学习底层几何/化学表征，为上游提供稳定特征 |
| Planner | REINVENT / ChemGPT | Teacher-forcing + VAE | 自回归分子生成，需冻结 encoder 以避免灾难性遗忘 |
| Refiner | TargetDiff / DiffDock | DDPM 噪声预测 | 扩散模型独立训练，输入为 planner 输出的粗坐标 |
| Joint | 端到端微调 | 极低 lr 联合 | 类似 AlphaFold2 end-to-end finetuning，仅微调最后几层 |

**为什么不能端到端训练？**
- World Model (20.47M params) 与 Planner (~15M params) 之间存在梯度流瓶颈：`node_features` 从 WM 到 Planner 的信息流经 global pooling 后维度为 512，直接反传会导致 WM 的 SE(3) 等变层被 Planner 的交叉熵梯度主导，破坏几何先验。
- Refiner 的 DDPM 训练目标（噪声预测）与 Planner 的离散 token 预测目标根本不同，联合优化会产生冲突梯度。
- 分阶段训练已在 AlphaFold2 (Jumper et al., 2021)、DiffDock (Corso et al., 2023)、TargetDiff (Guan et al., 2023) 中验证有效。

### 1.2 三层如何协作：一个具体例子

下面用一个完整的药物设计场景——**为 CDK2 激酶口袋生成抑制剂**——走通三层架构的协作流程，让你看清每一层"看到了什么、做了什么、传给下一层什么"。

#### 场景设定

```
输入: CDK2 激酶的结合口袋
  - 128 个口袋原子（C, N, O, S...）
  - 每个原子有 3D 坐标 (x, y, z)
  - 每个原子有 6 维化学特征 [电荷, 疏水性, H键供体, H键受体, 芳香性, 配位数]

输出目标: 一个能结合该口袋的 drug-like 分子
```

---

#### 第一层：World Model — "学习配体条件下的口袋相互作用场"

**类比**: 像一个经验丰富的结构生物学家+药物化学家，拿到蛋白口袋后不仅扫描形状，更重要的是理解"已知配体是如何利用这个口袋的"——哪些位点被配体的氢键占据、哪些被疏水基团填充、哪些参与盐桥。

> **重要语义说明**: 这些 hotspot 标签是从实验观测的蛋白-配体复合物中反推出来的 **ligand-conditioned labels**，而不是完全独立于配体存在的 pocket intrinsic pharmacophores。同一个 ASP/GLU 位点可以和胺形成盐桥，也可以通过水桥参与作用，甚至在另一个配体中完全不参与结合。因此 WM 学到的是"已知配体如何利用口袋"的 empirical interaction prior，而非无偏的口袋本征属性。

```
输入: 128 个口袋原子的坐标 + 类型 + 特征
         ↓
SE3PocketEncoder (8 层旋转不变注意力)
         ↓
输出:
  ├─ pocket_embedding (512,)     ← 整个口袋的"身份证"，浓缩了所有信息
  ├─ node_features (128, 512)    ← 每个原子的"简历"，512维特征向量
  ├─ hotspot_scores (128, 7)     ← 每个原子的"活跃度评分"（7类概率）
  ├─ interaction_field (128, 512)← 每个原子的"相互作用场"
  └─ coords (128, 3)             ← 更新后的原子坐标（等变旋转后）
         ↓
InteractionFieldAnalyzer
         ↓
  ├─ intensity (128,)            ← 每个原子的"交互强度"（0~1）
  ├─ interaction_types (128, 7)  ← 每个原子的"交互类型"（7类）
  └─ hbond_logits (128, 3)       ← 每个原子的"氢键角色"（无/供体/受体）
         ↓
MultiHotspotExplorationEngine (Top-10 选择)
         ↓
  ├─ top_hotspot_indices (10,)   ← 最重要的 10 个口袋位置
  ├─ top_hotspot_features (10, 512) ← 这 10 个位置的特征
  └─ top_hotspot_coords (10, 3)  ← 这 10 个位置的坐标
```

**具体例子:**

假设 CDK2 口袋中有一个 **ASP86 残基的羧基氧**，WM 经过 8 层注意力后：
- `hotspot_scores[42] = [0.02, 0.01, 0.88, 0.03, 0.02, 0.03, 0.01]` → 被识别为 **H键受体**（index 2，概率 0.88）
- `intensity[42] = 0.92` → 交互强度很高（靠近口袋中心）
- 被选入 `top_hotspot_indices`，排名第 2

再比如一个 **LEU83 的异丁基侧链碳原子**：
- `hotspot_scores[15] = [0.05, 0.02, 0.03, 0.85, 0.01, 0.02, 0.02]` → 被识别为 **疏水位点**（index 3）
- `intensity[15] = 0.71` → 中等强度

**传给第二层的关键信息:**
- `node_features (128, 512)` → 作为 Planner 的"记忆库"（memory），Planner 每生成一步都会回头参考
- `top_hotspot_*` → 告诉 Planner "应该先在哪些位置放碎片"

---

#### 第二层：Planner — "结构引导的药物化学决策模块"

**类比**: 像一个经验丰富的药物化学家，拿到口袋信息后不是盲目拼碎片，而是先判断"这个口袋现在需要什么交互"（意图），再选择"用什么连接模式来实现"（反应式约束），最后决定"放哪个碎片、朝哪个方向延伸"（片段+出口向量）。每一步都是结构引导的、基于 reaction-like attachment constraints 的化学决策。

> **重要语义说明**: Planner 不预测真实实验合成路线。`reaction_labels` 是从产物结构模式反推的 reaction-like transformation labels（如看到 C(=O)N 标记为 amide_coupling_like），用于将碎片组装限制在药物化学上更合理的连接模式内，而非推断实际可合成的路线。`attachment_feasibility_label` 评估的是连接模式的化学合理性，不是实验合成可行性。

```
输入:
  memory = node_features (128, 512)   ← 来自第一层，口袋的"记忆"
  + 初始状态: 空分子 / 种子骨架
         ↓
[循环 max_steps=50 次, 每一步执行层次化决策:]

  步骤 t:
  ① IntentHead: 读取 pocket_embedding + 当前分子状态
       → 输出 12 类意图 logits
       → 例: FILL_HYDROPHOBIC (填充疏水口袋)

  ② ReactionHead: 基于选定意图 + 当前 exit vectors
       → 输出 11 类反应 logits (hard mask: 仅允许与意图兼容的反应)
       → 例: DIRECT_C_C_OR_C_N_ATTACHMENT

  ③ FragmentHead: 基于意图 + 反应 + unmet hotspot mask
       → 输出 ~200 类碎片 logits (hard mask: 仅允许反应兼容的碎片)
       → 例: fragment = "c1ccccc1" (苯环, token_id=63)

  ④ ExitVectorHead: 基于选中的碎片 + 口袋未满足位点
       → 输出出口向量 logits (方向+类型)
       → 例: exit_vector = (ortho, C_single_bond) → 苯环邻位可继续连接

  ⑤ AttachmentHead + BondTypeHead:
       → attachment_site = 1 (连接在碎片的第1号原子)
       → bond_type = single bond between aromatic atoms (非环内芳香键)

  ⑥ GeometryHead: 预测新碎片的粗略 3D 坐标
       → 基于 exit vector 方向 + 口袋空间约束

  ⑦ PropertyGuardHead: 预测加入碎片后的分子属性变化
       → MW_delta, LogP_delta, SA_delta → 若超阈值则回退

  ⑧ 更新分子状态:
       把碎片通过指定键连到当前分子
       更新 exit vectors (消耗旧的, 产生新的)
       计算新构象的 conf_energy, interaction_score
```

**具体例子 (4 步生成过程, 与 Teacher Forcing 部分一致):**

```
Step 0: 初始状态
  分子: 空
  WM 告诉我: "LEU83 附近有个强疏水位点 (hotspot #7, 强度 0.85),
             ASP86 附近有个 protein acceptor (hotspot #3, 强度 0.92),
             PHE82 附近有 π-π 堆积位点 (hotspot #5, 强度 0.78)"

Step 1: 放置骨架 (PLACE_SCAFFOLD)
  IntentHead → PLACE_SCAFFOLD (0.95)  ← 第一步放骨架
  ReactionHead → NO_REACTION_PLACE_SCAFFOLD (0.88)  ← 骨架放置，无反应
  FragmentHead → "c1ccncc1" (吡啶, 0.70)  ← 杂环骨架，含 N 可做 H键受体
  ExitVectorHead → (ortho, C_single_bond) + (para, C_single_bond)  ← 两个出口
  GeometryHead → 吡啶环坐标偏向口袋中心
  PropertyGuardHead → MW_delta=+79, LogP_delta=+1.2 → OK
  → 分子状态: 吡啶, 2个 exit vectors, conf_energy=-2.1

Step 2: 填充疏水口袋
  unmet_interaction_type_mask: [hydrophobic=未满足, ...]
  IntentHead → FILL_HYDROPHOBIC (0.76)  ← 填充 LEU83 疏水口袋
  ReactionHead → DIRECT_C_C_OR_C_N_ATTACHMENT (0.74)  ← 芳香-芳香直接连接
  FragmentHead → "c1ccccc1" (苯环, 0.62)  ← 疏水基团首选
  AttachmentHead → 连到吡啶 C2 的 exit vector 邻位
  BondTypeHead → single bond between aromatic atoms  ← 联苯键，非环内芳香键
  GeometryHead → 苯环朝向 LEU83 疏水区
  PropertyGuardHead → MW_delta=+77, LogP_delta=+1.9 → OK
  → 分子状态: 2-苯基吡啶, 1个 exit vector, conf_energy=-5.3

Step 3: 满足蛋白受体位点
  unmet_interaction_type_mask: [hydrophobic=已满足, acceptor=未满足, ...]
  IntentHead → SATISFY_PROTEIN_ACCEPTOR_SITE (0.67)  ← ASP86 需要配体供体
  ReactionHead → GENERIC_DIRECT_ATTACHMENT (0.55)  ← 芳环直接胺化，无特定反应模板
  FragmentHead → "[NH2]" (伯氨基, 0.72)  ← 经典 H键供体，满足蛋白受体位点
  ExitVectorHead → (none, terminate)  ← 氨基无进一步出口
  PropertyGuardHead → MW_delta=+16, HBD_delta=+1 → OK
  → 分子状态: 4-氨基-2-苯基吡啶, conf_energy=-8.7

Step 4: 终止
  IntentHead → TERMINATE (0.91)  ← 所有主要 interaction type 已满足
  → 最终 SMILES: "Nc1ccnc(-c2ccccc2)c1"
```

> **与 Teacher Forcing 部分一致**: 此处的 4 步与下方 "Teacher Forcing — 具体训练过程" 完全对齐：scaffold = c1ccncc1 (吡啶), 剩余碎片 = [c1ccccc1 (苯环), [NH2] (氨基)]。
>
> **语义说明**: `SATISFY_PROTEIN_ACCEPTOR_SITE` 意味着蛋白侧有受体位点（如 ASP86 羧基氧），需要配体提供 H键供体（如 NH2、OH）去满足。反之 `SATISFY_PROTEIN_DONOR_SITE` 意味着蛋白侧有供体位点（如 backbone NH、Lys 侧链），需要配体提供受体（如吡啶 N、羰基 O）。intent 命名基于蛋白原子角色，不是配体角色。
```

**VAE 的作用:**
- 每步开始前，VAE 编码口袋统计信息 → 输出 `z ~ N(mean, var)`
- `z` 注入 fragment 选择过程 → 不同的 `z` 采样会生成不同的分子
- 同一个口袋可以产生 10 个不同的候选分子（多样性来源）

**传给第三层的关键信息:**
- 分子的粗略 3D 坐标（`predicted_coords`） → 作为 Refiner 的初始位置
- 分子的原子类型和连接关系 → Refiner 知道要精修哪些原子

---

#### 第三层：Refiner — "精确调整 3D 姿态"

**类比**: 像一个分子对接专家，拿到粗略的分子构象后，微调每个原子的位置让它完美嵌合口袋。

```
输入:
  atom_features (N_lig, 512)    ← 配体原子特征（类型编码）
  initial_coords (N_lig, 3)     ← Planner 输出的粗坐标
  pocket_features (128, 512)    ← 冻结 WM 的口袋编码
  pocket_coords (128, 3)        ← 冻结 WM 的口袋坐标
         ↓
DiffusionGeometricRefiner (6 层 DenoiseBlock)
         ↓
[训练时: DDPM 噪声预测]
  随机选 timestep t=347
  给初始坐标加噪声: x_t = √ᾱ·x_0 + √(1-ᾱ)·ε
  模型预测噪声 ε_pred
  损失: MSE(ε_pred, ε)

[推理时: 条件式精修, 从 Planner 粗坐标出发, 仅 10 步]
  x_t_refine = √ᾱ_t · x_coarse + √(1-ᾱ_t) · ε  (t_refine=100)
  t=100 → t=90 → t=80 → ... → t=0 → 最终坐标
         ↓
输出:
  refined_coords (N_lig, 3)     ← 精修后的 3D 坐标
  torsion_corrections           ← 可旋转键的修正角度
```

**具体例子:**

```
Step 2 生成的吡啶环，Planner 给出的粗坐标:
  N:  (1.2, 3.4, 0.1)   ← 估计位置，偏差 ~1.5Å
  C1: (1.3, 4.8, 0.0)
  C2: (2.5, 5.4, 0.0)
  ...

Refiner 精修后:
  N:  (1.05, 3.52, 0.03)  ← 向 ASP86 的羧基氧靠近了 0.3Å，形成 H键
  C1: (1.28, 4.85, -0.02) ← 调整了 0.1Å
  C2: (2.53, 5.38, 0.01)  ← 几乎不变（原始位置已经合理）
  ...

Refiner 还修正了一个扭转角:
  C3-C4-C5-C6 二面角: 15° → -8° (修正了 23°)
  → 让甲基取代基避开与 LEU83 的空间碰撞
```

**口袋信息的跨层传递:**
- Refiner 的每个 DenoiseBlock 都做 **cross-attention** 到 `pocket_features`
- 意味着：Refiner 在精修配体坐标时，时刻"看着"口袋形状
- 类似 DiffDock 的 pocket-conditioned denoising

---

#### 三层协作的完整数据流

```
┌─────────────────────────────────────────────────────────────┐
│                     Stage 1 训练 (可训练)                      │
│                                                              │
│   口袋原子 (128 个)                                           │
│       ↓                                                      │
│   SE3PocketEncoder ──→ node_features (128, 512)  ──────┐     │
│       ↓                                                │     │
│   InteractionFieldAnalyzer                              │     │
│       ↓                                                │     │
│   MultiHotspotEngine                                    │     │
│       ↓                                                │     │
│   hotspot_scores, intensity, interaction_types          │     │
│       ↓                                                │     │
│   [Loss: CE + MSE vs. 真实标签]                          │     │
└───────────────────────────────────────────────────────┬─┘     │
                                                        │       │
                    node_features (128, 512) ───────────┘       │
                    (冻结, 不再更新)                               │
                                                                │
┌───────────────────────────────────────────────────────────┐   │
│                   Stage 2 训练 (可训练)                      │   │
│                                                            │   │
│   memory = node_features ◄────────────────────────────────┘   │
│       +                                                      │
│   seq_tokens[0:t] (已生成碎片序列)                             │
│       ↓                                                      │
│   PlanningController + MolecularGraphEncoder                  │
│       ↓                                                      │
│   IntentHead → ReactionHead → FragmentHead                    │
│       ↓                                                      │
│   ExitVectorHead → AttachmentHead → BondTypeHead              │
│       ↓                                                      │
│   GeometryHead → PropertyGuardHead                            │
│       ↓                                                      │
│   [Loss: 14项 hierarchical + mask violation + KL]            │
│       ↓                                                      │
│   粗略 3D 坐标 ────────────────────────────────────────┐      │
└──────────────────────────────────────────────────────┬─┘      │
                                                       │        │
┌──────────────────────────────────────────────────────┴────┐   │
│                   Stage 3 训练 (可训练)                      │   │
│                                                            │   │
│   initial_coords = Planner粗坐标 ◄─────────────────────────┘   │
│       + pocket_features (冻结 WM)                             │
│       + pocket_coords (冻结 WM)                               │
│       ↓                                                      │
│   DiffusionGeometricRefiner (DDPM)                           │
│       ↓                                                      │
│   refined_coords (N_lig, 3)                                  │
│       ↓                                                      │
│   [Loss: MSE(噪声预测) vs. 真实坐标]                           │
└───────────────────────────────────────────────────────────────┘
```

#### 层间接口的"合同"

每两层之间的接口像一份合同，规定了"传什么、什么形状、什么含义"：

| 接口 | 从 → 到 | 张量 | 形状 | 语义 |
|------|---------|------|------|------|
| I1 | WM → Planner | `node_features` | (N_pocket, 512) | 口袋每个原子的特征向量，Planner 的 cross-attention 的 K/V |
| I2 | WM → Planner | `pocket_embedding` | (B, 512) | 口袋全局特征，VAE 编码器的输入 |
| I3 | WM → Planner | `top_hotspot_*` | (10, ...) | Top-10 热点位置/特征/坐标，指导"在哪里放碎片" |
| I4 | Planner → Refiner | `predicted_coords` | (N_lig, 3) | 粗略 3D 坐标，Refiner 的去噪起点 |
| I5 | WM → Refiner | `pocket_features` | (N_pocket, 512) | 口袋特征，Refiner cross-attention 的 K/V |
| I6 | WM → Refiner | `pocket_coords` | (N_pocket, 3) | 口袋坐标，Refiner 计算距离偏置 |

**关键约束:**
- I1 的 `node_features` 必须经过 Stage 1 训练才有意义——未训练时是随机噪声，Planner 无法学到有效策略
- I4 的坐标系必须与 I6 一致——如果 WM 更新了坐标而 Refiner 用原始坐标，距离计算会出错
- I5/I6 来自冻结 WM，确保 Refiner 总是看到一致的口袋表征

---

### 1.3 参数规模

| 模块 | 参数量 | 可训练阶段 |
|------|--------|-----------|
| SE3PocketEncoder | ~20.47M | Stage 1, Joint |
| InteractionFieldAnalyzer | ~1.3M | Stage 1, Joint |
| MultiHotspotExplorationEngine | ~0.8M | Stage 1, Joint |
| LanguageGuidedFragmentGenerator | ~12.5M | Stage 2, Joint |
| InteractionPlanningController | ~0.4M | Stage 2, Joint |
| MolecularGraphEncoder | ~2.1M | Stage 2 (间接), Joint |
| DiffusionGeometricRefiner | ~4.8M | Stage 3, Joint |
| MolecularScoringSystem | ~0.5M | 不训练（推理时使用） |
| SurrogateAffinityPredictor | ~1.8M | 独立预训练（本次不涉及） |
| **总计** | **~43.9M** | |

---

## 二、数据流水线

### 2.1 数据源

| 数据集 | 规模 | 用途 | 状态 |
|--------|------|------|------|
| PDBbind v2020 (refined) | ~4,800 complexes | Stage 1 主数据 | `PDBbindProcessor` 已实现 |
| PDBbind v2020 (general) | ~19,000 complexes | Stage 1 扩充 | 同上 |
| CrossDocked2020 | ~22.5M poses → ~100k unique | Stage 1 预训练（可选） | `CrossDockedProcessor` 已实现 |
| MedChem trajectories | 每配体 3 条正 + 多条负轨迹 | Stage 2 | `Stage2DatasetV2` 待实现（D-7） |
| ~~Pseudo-trajectories~~ | ~~每配体 3-5 条轨迹~~ | ~~Stage 2 (deprecated)~~ | `PseudoTrajectoryBuilder` 已弃用，仅保留供消融对比 |
| 扩散训练样本 (S3-A/B/C) | 每 complex 坐标对 | Stage 3 | `Stage3DatasetV2` 待实现（D-9） |

### 2.2 当前数据集缺口分析

**`PDBbindDataset` 当前输出（仅 Stage 1 基础目标）：**
```python
{
    "atom_types":       (N,),      # 口袋原子类型
    "coords":           (N, 3),    # 口袋原子坐标
    "features":         (N, 6),    # [charge, hydrophobicity, hbond_donor, hbond_acceptor, is_aromatic, degree]
    "hotspot_labels":   (N,),      # 0=none, 1=donor, 2=acceptor, 3=hydrophobic, 4=ionic, 5=pi_stacking, 6=cation_pi
    "intensity_labels": (N,),      # 距配体质心的归一化距离
    "binding_affinity": (1,),      # pKd/pKi
    "num_atoms":        (1,),      # 有效原子数
}
```

**缺失的目标（trainer 中声明为 conditional losses，实际被跳过）：**

| Stage | 缺失字段 | 生成方式 | 优先级 |
|-------|----------|----------|--------|
| S1 | `interaction_field_target` | 用 InteractionExtractor 的真实相互作用对构建场向量 | 高 |
| S1 | `interaction_type_labels` | 同上，7类标签 | 高 |
| S1 | `hbond_labels` | 从 InteractionExtractor.h_bond_pairs 提取 | 中 |
| S1 | `geometry_feasibility` | 从 BondGeometryValidator 检查结果生成 | 低 |
| S1 | `matching_scores` | 从 docking affinity 归一化 | 低 |
| S2 | `seq_tokens` | MedChemTrajectoryBuilder 输出的 fragment 序列 | **必须** |
| S2 | `intent_labels` | 12 类意图标签 (从 InteractionAttribution 推断) | **必须** |
| S2 | `reaction_labels` | 11 类反应标签 (从 ReactionTemplateAnnotator 推断) | **必须** |
| S2 | `fragment_labels` | 碎片 token id | **必须** |
| S2 | `exit_vector_labels` | ExitVectorExtractor 提取的出口向量标签 | **必须** |
| S2 | `hotspot_type`, `hotspot_intensity` | WM forward 输出（在线生成） | **必须** |
| S2 | `unmet_interaction_type_mask` | 当前步未满足的交互类型掩码 `BoolTensor[7]` | **必须** |
| S2 | `conf_energy`, `interaction_score` | 从真实构象计算 | 高 |
| S2 | `prev_actions` | 从 action_labels shift | **必须** |
| S2 | `geometry_target` | 从配体真实坐标提取 | 高 |
| S2 | `torsion_target` | 从配体二面角计算 | 中 |
| S2 | `energy_target` | MMFF 力场能量 | 中 |
| S2 | `interaction_improvement_target` | 前后 step 交互分数差值 | 中 |
| S2 | `attachment_site_labels` | 从反应断键位置推断 | 高 |
| S2 | `bond_type_labels` | 从真实键类型提取 | 高 |
| S2 | `exit_vector_features/mask` | ExitVectorExtractor 输出 | **必须** |
| S2 | `allowed_reaction/fragment/exit_vector masks` | hard constraint masks | **必须** |
| S2 | `attachment_feasibility_label` | 连接模式可行性标签 (0/1) | 高 |
| S2 | `property_delta_target` | MW/LogP/SA 变化量目标 | 中 |
| S2 | `label_confidence` | 标注置信度 (用于 loss weighting) | 中 |
| S2 | `current_graph` | 当前分子图状态 (atom_types, bond_matrix) | **必须** |
| S2 | VAE 的 `interaction_stats` | 口袋统计特征 | **必须** |
| S3 | `atom_features` | 配体原子特征 | **必须** |
| S3 | `coord_target` | 配体真实坐标 | **必须** |
| S3 | `torsion_target` | 配体二面角 | 中 |

### 2.3 数据流水线设计

#### Stage 1 数据管线

```
PDBbind INDEX
  → PDBbindProcessor.process_all()
    → PocketExtractor.extract()          # 口袋原子
    → InteractionExtractor               # 真实相互作用对
    → _complex_to_sample_v2()            # 扩展版转换函数
  → PDBbindDataset_v2
  → collate_variable_length()
```

**扩展 `_complex_to_sample` 为 v2：**
1. 调用 `InteractionExtractor` 获取 h_bond_pairs, hydrophobic_pairs, pi_stacking_pairs
2. 构建 `interaction_field_target(N, 512)`: 对每个口袋原子，聚合其参与的相互作用类型的 one-hot 编码，投影到 512 维
3. 构建 `interaction_type_labels(N,)`: 每个原子的主要相互作用类型（7类：none/hbond_donor/hbond_acceptor/hydrophobic/ionic/pi_stacking/cation_pi）
4. 构建 `hbond_labels(N,)`: 0=none, 1=donor, 2=acceptor
5. 构建 `hotspot_labels(N,)`: 7 类（none/donor/acceptor/hydrophobic/ionic/pi_stacking/cation_pi），从 InteractionExtractor 的真实相互作用对推断
5. 保留 `geometry_feasibility` 和 `matching_scores` 为可选（V1 可跳过）

#### Stage 2 数据管线

```
PDBbind complex
  → LigandDecomposer.murcko_scaffold()         # 提取核心骨架
  → SubstituentDecomposer.decompose()           # 逐步拆解取代基
  → InteractionAttribution.attribute()          # 为每步分配意图标签
  → ReactionTemplateAnnotator.annotate()        # 为每步匹配反应模板
  → ExitVectorExtractor.extract()               # 计算每步的出口向量
  → MedChemTrajectoryBuilder.build()            # 组装完整轨迹
  → FragmentVocabulary.encode()                 # SMILES → token id
  → Stage2DatasetV2
  → collate_stage2_v2()
```

**新建模块说明：**

| 模块 | 文件 | 职责 |
|------|------|------|
| `ExitVectorExtractor` | `molego/data/exit_vectors.py` | 从分子图中提取未饱和原子作为出口向量，编码方向+类型 |
| `SubstituentDecomposer` | `molego/data/substituent_decomposer.py` | 基于 Murcko scaffold 逐步拆解取代基，生成正向构建轨迹 |
| `InteractionAttribution` | `molego/data/interaction_attribution.py` | 将每步添加的碎片归因到它满足的 hotspot 类型，生成 intent_labels |
| `ReactionTemplateAnnotator` | `molego/data/reaction_templates.py` | 为每步连接操作匹配最接近的反应模板，生成 reaction_labels |

**新建 `Stage2DatasetV2(Dataset)`：**
- 输入：已缓存的 `ProteinLigandComplex` 列表
- 对每个 complex：
  1. WM forward 获取 `node_features`（或预计算缓存）
  2. 提取 Murcko scaffold 作为 Step 0 骨架（Bemis & Murcko, 1996）
  3. 用 `SubstituentDecomposer` 按拓扑距离逐步拆解取代基
  4. 用 `InteractionAttribution` 为每步分配 intent label
  5. 用 `ReactionTemplateAnnotator` 匹配反应模板
  6. 用 `ExitVectorExtractor` 计算每步的出口向量
  7. 生成 3 条正轨迹（不同修饰顺序）+ 多条负轨迹（9 种类型）
  8. 每条轨迹的每一步作为一个样本，包含以下字段：
     - `memory`: WM node_features (N_pocket, 512)
     - `pocket_embedding`: WM pocket_embedding (512,)
     - `top_hotspot_features/coords`: Top-10 热点信息
     - `seq_tokens[0:t]`: 已生成的 fragment token 序列
     - `unmet_interaction_type_mask[t]`: 当前步未满足的交互类型掩码 `BoolTensor[7]`（7 类交互各一个布尔值，True 表示该类尚有未满足的 hotspot）
     - `current_graph[t]`: 当前分子图 (atom_types, bond_matrix)
     - `intent_labels[t]`: 12 类意图标签
     - `reaction_labels[t]`: 11 类反应标签
     - `fragment_labels[t]`: 碎片 token id
     - `exit_vector_labels[t]`: 出口向量标签
     - `exit_vector_features/mask[t]`: 出口向量特征和可用掩码
     - `allowed_reaction_mask[t]`: 反应兼容性 hard mask (11,)
     - `allowed_fragment_mask[t]`: 碎片兼容性 hard mask (~200,)
     - `allowed_exit_vector_mask[t]`: 出口向量可用掩码
     - `attachment_site_labels[t]`: 附着位点 id
     - `bond_type_labels[t]`: 键类型 id (1/2/3/12)
     - `geometry_target[t]`: 当前步配体坐标
     - `torsion_target[t]`: 当前步关键二面角
     - `conf_energy[t]`: 当前构象能
     - `interaction_score[t]`: 当前交互得分
     - `attachment_feasibility_label[t]`: 连接模式可行性标签 (0/1)
     - `property_delta_target[t]`: MW/LogP/SA 变化量目标
     - `label_confidence[t]`: 标注置信度
     - `prev_actions[0:t-1]`: 前序意图 id 序列

#### Stage 3 数据管线

```
ProteinLigandComplex
  → S3-A: 真实晶体构象 + DDPM 噪声 (50%)
  → S3-B: RDKit ETKDG 构象生成 + 坐标对齐 (25%)
  → S3-C: Stage 2 Planner 粗坐标生成 (25%, 需 S2 训练完成)
  → Stage3Dataset
  → collate_stage3()
```

**新建 `Stage3Dataset(Dataset)`：**
- `atom_features`: 配体原子特征 (N_lig, 512)
- `coord_target`: 配体真实 3D 坐标 (N_lig, 3)
- `initial_coords`: 初始坐标 (N_lig, 3) — 来自 S3-A/B/C 不同来源
- `torsion_target`: 配体可旋转键的二面角 (N_torsion,)
- `data_source`: 标记 S3-A/B/C 用于混合采样
- `pocket_features` / `pocket_coords`: 冻结 WM 输出

---

## 三、各阶段训练详细设计

### 3.1 Stage 1: Ligand-Conditioned Interaction Hotspot Learning

| 项目 | 值 | 备注 |
|------|-----|------|
| 可训练模块 | SE3PocketEncoder, InteractionFieldAnalyzer, MultiHotspotExplorationEngine | |
| 冻结模块 | 全部 Planner, Refiner, Scoring, Affinity | |
| 数据集 | PDBbind refined (~4,800) + general (~19,000) | 共 ~23,800 |
| 训练/验证划分 | 见下方三级划分策略 | Random split 仅用于 Go/No-Go 和调试 |
| Batch size | 16 (单卡), 64 (4卡 DDP) | |
| Epochs | 50 | 可提前停止 |
| Optimizer | AdamW(lr=1e-4, weight_decay=0.01) | |
| Scheduler | Linear warmup (5% steps) → CosineAnnealing | |
| AMP | bf16-mixed (config.yaml 中 precision 设置) | |
| Gradient clip | 1.0 | |
| Early stopping | patience=5, monitor=val_hotspot_loss | |

**数据划分（三级策略）：**

| 划分方式 | 用途 | 规则 |
|----------|------|------|
| Split-0: Random split (90/10) | 代码调试 + Go/No-Go 过拟合测试 | 随机，seed=42。**不用于论文主结果** |
| Split-1: Protein-level split | 论文主结果（S1 验证） | 同一靶标或高度同源蛋白（sequence identity >30%）不能同时出现在 train/val/test。实现方式：用 MMseqs2 或 BLAST 按 30% sequence identity 聚类蛋白序列，以 cluster 为单位划分 train/val/test |
| Split-2: Scaffold split | 论文主结果（S2 验证） | 相同或相近 Murcko scaffold 不能同时出现在 train/val/test |
| Split-3: Target-family split | 最终泛化评估 | 不同蛋白家族（kinase vs. protease vs. GPCR）分别在 train/test，证明跨家族泛化 |

> **关键**: Random split 仅用于代码调试和 Go/No-Go 验证。所有报告的模型性能必须基于 protein-level 和 scaffold-level splits。否则容易被审稿人质疑 scaffold memorization 或 target leakage。

**损失函数（8 项，M-7 增加口袋-配体距离辅助损失）：**

```
L_s1 = 1.0 × CE(hotspot_scores, hotspot_labels)      # 核心：热点检测（7类）
     + 0.5 × MSE(intensity, intensity_labels)          # 核心：强度回归
     + 0.3 × MSE(interaction_field, field_target)      # 条件：场特征对齐
     + 0.3 × CE(interaction_types, itype_labels)       # 条件：类型分类
     + 0.2 × CE(hbond_logits, hbond_labels)            # 条件：氢键分类
     + 0.1 × BCE(hotspot_scores_sigmoid, geom_feas)    # 条件：几何可行性
     + 0.2 × MSE(intensity, matching_scores)            # 条件：匹配得分
     + 0.2 × MSE(pred_ligand_dist, true_ligand_dist)   # M-7: 口袋-配体距离辅助
```

**直觉解释 — 每个损失在教 WM 什么：**

| 损失 | 比喻 | 具体例子 |
|------|------|----------|
| 热点 CE (1.0, 7类) | 教 WM 识别"哪些原子是药靶结合位点" | "ASP86 羧基氧 → 受体"、"LEU83 碳 → 疏水"、"LYS 侧链 → 阳离子-π"，7 类覆盖主要非共价相互作用 |
| 强度 MSE (0.5) | 教 WM 判断"这个位点多重要" | 距配体质心 2Å 的原子强度=0.95，10Å 的原子强度=0.15，教 WM 理解空间梯度 |
| 场特征 MSE (0.3) | 教 WM 把化学信息"翻译"成向量 | 氢键供体的特征向量应该和受体的特征向量有高内积，疏水位点之间也是 |
| 类型 CE (0.3) | 教 WM 分辨"什么类型的相互作用" | "这个 N 是做 H键的还是做 π-π 堆积的"，7 类细分 |
| H键 CE (0.2) | 教 WM 区分"供体还是受体" | 羟基 O-H 的 O → 受体，H → 供体；吡啶 N → 受体（孤对电子） |
| 距离 MSE (0.2, M-7) | 教 WM 预测"口袋哪些区域被配体占据" | ASP86 距配体质心 3.2Å → 高占据；GLY200 距 12.5Å → 低占据。直接学习空间占据，比热点分类更细粒度 |

**Important note on label semantics:**

The hotspot labels are **ligand-conditioned labels** inferred from experimentally observed protein-ligand complexes (PDBbind). They should **not** be interpreted as ligand-independent intrinsic pocket properties. During downstream planning, they are used as empirical interaction priors that indicate how known ligands exploit the binding pocket.

This distinction matters because:
- The same ASP/GLU site can form a salt bridge with an amine, participate in water-mediated H-bonds, or be completely unused by another ligand
- PDBbind 共晶配体反推的 pocket atom label 让模型学习"该数据集中已知配体如何利用口袋"，而不是完全无偏的口袋理解
- 下游 Planner 使用这些标签时，应理解为"已知药物分子在这个口袋中的 interaction pattern"，而非"口袋的本征药效团属性"

**Stage 1 训练成功的样子：**
训练后，给 WM 一个新的 CDK2 口袋（有已知配体），它能输出：
- 10 个热点中，7 个与已知配体的结合位点重叠（ligand-conditioned 7 类标签）
- ASP86 的受体概率从随机 0.14 上升到 0.88（反映了已知 CDK2 抑制剂如何利用此位点）
- LEU83 疏水区的强度从随机 0.5 上升到 0.71
- PHE82 被正确识别为 π-π 堆积位点（概率 0.82，来自已知嘌呤类抑制剂的结合模式）
- 口袋-配体距离预测 Spearman > 0.6（M-7 辅助任务验证）
- 这些 ligand-conditioned interaction prior 作为 Stage 2 的 memory，让 Planner 知道"已知药物在这个口袋里怎么结合的，我应该模仿什么模式"

---

### 3.2 Stage 2: Interaction-Driven Reaction-Constrained Molecular Planner

> Stage 2 分为三个子阶段 (2A/2B/2C)，渐进式增加难度。

#### Stage 2A: 监督学习 (Supervised)

| 项目 | 值 | 备注 |
|------|-----|------|
| 可训练模块 | FragmentGenerator + 7 个预测头 + InteractionPlanningController | |
| 冻结模块 | World Model 全部 | `requires_grad=False` |
| 数据源 | Stage2DatasetV2（正轨迹, teacher forcing） | |
| Batch size | 8 (单卡), 32 (4卡 DDP) | 序列较长，显存需求大 |
| Epochs | 10-15 | |
| Optimizer | AdamW(lr=5e-5, weight_decay=0.01) | |
| Scheduler | Linear warmup (5%) → CosineAnnealing | |
| KL weight | 0.01（epoch 1-5）→ 线性退火到 0.1（epoch 10+）| |
| Gradient clip | 1.0 | |
| Early stopping | patience=5, monitor=val_planner_score | composite = 0.25×intent_acc + 0.20×reaction_acc + 0.20×masked_fragment_top5 + 0.15×exit_vector_acc + 0.10×attach_feas_acc - 0.10×mask_violation_rate |

**损失函数（14 项，teacher forcing + hard masking）：**

```
L_s2a = 1.0 × CE(intent_logits, intent_labels)                    # 核心：意图分类 (12类)
      + 0.8 × CE(reaction_logits, reaction_labels)                 # 核心：反应分类 (11类, masked)
      + 1.0 × CE(fragment_logits, fragment_labels)                 # 核心：碎片选择 (~200类, masked)
      + 0.5 × CE(exit_vector_logits, exit_vector_labels)           # 核心：出口向量分类
      + 0.3 × CE(attachment_site_logits, as_labels)                # 条件：附着位点分类
      + 0.2 × CE(bond_type_logits, bt_labels)                      # 条件：键型分类
      + 0.5 × MSE(geometry_pred, geometry_target)                  # 条件：3D坐标预测
      + 0.3 × MSE(torsion_pred, torsion_target)                    # 条件：二面角预测
      + 0.2 × MSE(energy_pred, energy_target)                      # 条件：构象能预测
      + 0.3 × MSE(interaction_improvement, ii_target)              # 条件：交互改善预测
      + 0.2 × MSE(property_delta_pred, property_delta_target)      # 条件：属性变化预测
      + 0.5 × BCE(attachment_feasibility_pred, attach_feas_label)  # 约束：连接模式可行性
      + 0.5 × mask_violation_penalty                                # 约束：mask 违反惩罚
      + β(t) × KL(q(z|x) || N(0,1))                               # VAE 正则化
```

**Hard Masking 机制：**

每一步的 FragmentHead/ReactionHead/ExitVectorHead 输出 logits 后，通过 hard mask 将化学不兼容的选项设为 -∞：
- `allowed_reaction_mask`: 基于当前 exit vectors + 意图，仅允许兼容的反应
- `allowed_fragment_mask`: 基于选定反应 + 分子量约束，仅允许兼容的碎片
- `allowed_exit_vector_mask`: 基于选定碎片的化学结构，仅允许合法的出口方向

**mask_violation_penalty 与 CE 的计算分离：**

```python
# 1. 在 pre-mask logits 上计算 violation penalty（训练信号）
invalid_prob = softmax(raw_logits)[~allowed_mask].sum()
mask_violation_penalty = invalid_prob

# 2. 在 masked logits 上计算 CE loss（主损失）
masked_logits = raw_logits.masked_fill(~allowed_mask, -1e9)
ce_loss = CE(masked_logits, label)
```

> **关键设计**: penalty 在 pre-mask logits 上计算，CE 在 masked logits 上计算。如果只用 hard mask（设 -∞），softmax 后非法选项概率为 0，mask_violation_penalty 永远为 0，模型学不到"不要把概率分配给非法动作"。分离计算确保模型在训练时学习化学可行性，而非仅靠推理时过滤。

**Hard Mask 具体数值例子：**

```
场景: Step 2, 当前分子 = 苯环, intent = FILL_HYDROPHOBIC, exit_vector = (ortho, C_single_bond)

ReactionHead raw_logits (11维):
  [NO_REACTION, DIRECT_C_C, AMIDE_COUPLING, SNAr, SUZUKI, CLICK, ...]
  raw_logits = [-0.5, 2.1, 1.8, 0.3, -1.2, 0.5, ...]

allowed_reaction_mask (基于当前 exit vector = C_single_bond + intent = FILL_HYDROPHOBIC):
  [0, 1, 0, 0, 1, 0, ...]  ← 仅允许 DIRECT_C_C 和 SUZUKI

Step 1 — pre-mask penalty:
  softmax(raw_logits) = [0.04, 0.55, 0.41, 0.09, 0.02, 0.11, ...]
  invalid_prob = 0.04 + 0.41 + 0.09 + 0.02 + 0.11 + ... = 0.45 (约 45% 概率分配给了非法反应!)
  mask_violation_penalty = 0.45  ← 模型需要学习降低这些非法选项的概率

Step 2 — masked CE:
  masked_logits = [-1e9, 2.1, -1e9, -1e9, -1.2, -1e9, ...]
  softmax(masked_logits) = [0, 0.97, 0, 0, 0.03, 0, ...]  ← 非法选项概率为 0
  如果 GT = DIRECT_C_C (index 1):
  ce_loss = -log(0.97) = 0.03  ← 很小，说明 masked 后模型已经选对了

训练效果:
  即使 masked CE loss 很小 (0.03)，mask_violation_penalty (0.45) 仍推动模型
  将 AMIDE_COUPLING (0.41) 和 CLICK (0.11) 的概率降低。
  经过数个 epoch，模型学会不给非法反应分配概率 → penalty 降到 <0.05。
```

#### Stage 2B: 约束训练 + Scheduled Sampling (10 epochs)

| 项目 | 值 | 备注 |
|------|-----|------|
| 训练方式 | 混合 teacher forcing + 自由生成 | |
| Scheduled sampling | 0.1 → 0.3 (线性递增) | 每步有 10%-30% 概率使用模型自己的预测而非 GT |
| 额外约束 | 反应可行性 + 属性守卫激活 | |
| 数据源 | Stage2DatasetV2 + 负样本 | 负样本比例 1:3 (正:负) |

**Scheduled Sampling 详解：**

```
Step t 训练:
  if random() < sampling_ratio:
    # 自由运行: 用模型上一步的预测作为这一步的输入
    intent_pred = IntentHead(prev_hidden)        # 模型自己的预测
    fragment_pred = FragmentHead(prev_hidden)     # 可能出错 → 暴露误差
  else:
    # Teacher forcing: 用 ground truth
    intent_pred = intent_labels[t]                # 正确标签
    fragment_pred = fragment_labels[t]

sampling_ratio: epoch 1 = 0.1, epoch 10 = 0.3 (线性递增)
```

**目的**: 让 Planner 在训练时逐步适应自己的错误，而非只见过完美 GT 序列。类似 Bengio et al. (2015) Scheduled Sampling。

#### Stage 2C: Rollout Ranking (5 epochs)

| 项目 | 值 | 备注 |
|------|-----|------|
| 训练方式 | 生成 K 个候选 → 评分 → 排名 → policy-gradient-style ranking loss | |
| K (候选数) | 8 | 每步生成 K 个不同分子（通过 VAE z 采样） |
| 评分函数 | 归一化加权和（见下方） | 训练时用 surrogate score，完整 Vina 仅用于阶段性评估 |
| 数据源 | 仅正轨迹 | 负样本通过 rollout 自然产生 |

**Rollout Ranking 详解：**

```
对每个口袋:
  Step t: 用当前模型生成 K=8 个候选分子 (通过不同 z 采样)
    candidate_1: 苯环 → 吡啶 → 氨基 → terminate
    candidate_2: 苯环 → 嘧啶 → 羟基 → terminate
    ...
    candidate_8: 萘 → 氟 → terminate

  候选去重（采样层面启发式，不进入 loss）:
    - canonical SMILES 完全相同 → 仅保留 1 个, 补采样
    - scaffold 相同且取代基高度重复 → 降低重复候选的采样权重
    - 去重后仍保留 K=8 个有效候选

  对 8 个候选打分 (归一化到 [0,1]):
    score_i = 0.35 × QED_i                                      # QED ∈ [0,1], 直接使用
            + 0.25 × (1 - normalized(SA_i))                     # SA 1-10, 越低越好, 取反
            + 0.30 × surrogate_interaction_score_i               # 训练时用 WM interaction score 替代 Vina
            - clash_penalty_i                                   # 空间冲突惩罚
            - PAINS_penalty_i                                   # PAINS 警报惩罚
            - property_violation_penalty_i                      # MW/LogP 超限惩罚

  Policy-gradient-style ranking loss:
    w_i = softmax(score_i)                                     # 评分 → 权重
    L_rank = - Σ_i w_i × log P(candidate_i)                   # sequence-level weighted log-likelihood
```

> **注意**:
> - 训练时用 surrogate interaction score（WM 的 interaction scoring head）替代完整 Vina docking，因为每次 rollout 调用 Vina 成本过高。完整 Vina 仅用于阶段性评估（Phase 6）。
> - **Tanimoto similarity 不进入训练 reward。** Diversity 仅作为评估指标，不直接作为 Stage 2C 的训练目标。为避免人为鼓励结构远离或接近已知配体，Tanimoto similarity 不进入训练 reward。训练时仅使用候选去重作为采样层面的启发式处理。

**Stage 2C 具体数值例子：**

```
CDK2 口袋, K=4 候选分子 (简化, 已去重):

candidate_1: "c1ccc(-c2ccncc2)cc1" (2-苯基吡啶, 联苯-like)
  QED=0.52, SA=2.1→normalized=0.21, surrogate_interaction=0.78
  clash=0.05, PAINS=0, property_violation=0
  score_1 = 0.35×0.52 + 0.25×(1-0.21) + 0.30×0.78 - 0.05 - 0 - 0
          = 0.182 + 0.198 + 0.234 - 0.05 = 0.564

candidate_2: "Oc1ccc(-c2ccncc2)cc1" (羟基取代苯基吡啶)
  QED=0.61, SA=1.8→normalized=0.18, surrogate_interaction=0.82
  clash=0.02, PAINS=0, property_violation=0
  score_2 = 0.35×0.61 + 0.25×(1-0.18) + 0.30×0.82 - 0.02 - 0 - 0
          = 0.214 + 0.205 + 0.246 - 0.02 = 0.645 ← 最高分!

candidate_3: "Nc1ccc(-c2ccncc2)cc1" (氨基取代苯基吡啶)
  QED=0.58, SA=1.5→normalized=0.15, surrogate_interaction=0.85
  clash=0.08, PAINS=0, property_violation=0
  score_3 = 0.35×0.58 + 0.25×(1-0.15) + 0.30×0.85 - 0.08 - 0 - 0
          = 0.203 + 0.213 + 0.255 - 0.08 = 0.591

candidate_4: "c1ccc2ccccc2c1" (萘, 无杂原子)
  QED=0.35, SA=1.0→normalized=0.10, surrogate_interaction=0.45
  clash=0.01, PAINS=0, property_violation=0.1  (MW slightly over)
  score_4 = 0.35×0.35 + 0.25×(1-0.10) + 0.30×0.45 - 0.01 - 0 - 0.1
          = 0.123 + 0.225 + 0.135 - 0.01 - 0.1 = 0.373

softmax([0.564, 0.645, 0.591, 0.373]) = [0.271, 0.296, 0.281, 0.222]
  → 取对数稳定性: w = softmax(score / temperature), temperature=0.5

L_rank = -0.271×logP(c1) - 0.296×logP(c2) - 0.281×logP(c3) - 0.222×logP(c4)

解读:
  - c2 (羟基取代) 得分最高: QED 高 + SA 低 + 交互强 → 权重最大
  - c4 (萘) QED 低 + 交互弱 + property 超限 → 权重最小
  - c1 和 c3 中间, c3 交互更强但 clash 稍高
  - softmax 权重温和 (0.22-0.30)，不像 argmax 那样极端 → 梯度更稳定
  - 训练中不涉及任何 Tanimoto 计算 → 每步 rollout 计算量大幅降低
```

**目的**: 从纯监督学习过渡到基于生成质量的优化学习。Policy-gradient-style ranking loss 比直接 "用最优候选做梯度" 更稳定（离散生成 + docking score 不可直接反传）。

**Stage 2 总计: 25-30 epochs (2A: 10-15, 2B: 10, 2C: 5)**

**负样本体系（9 种类型 + negative_reason 辅助头）：**

| 类型 | 生成方式 | 教 Planner 学到什么 |
|------|----------|-------------------|
| INVALID_VALENCE | 故意产生化合价错误的分子 | 化学规则底线 |
| REACTION_INFEASIBLE | 使用不存在的反应组合 | 反应约束的边界 |
| HIGH_STRAIN | 在小环上强行放置大取代基 | 几何约束 |
| PROTEIN_CLASH | 将碎片放在与蛋白重叠的位置 | 空间约束 |
| UNSATISFIED_HOTSPOT | 终止时仍有主要 hotspot 未满足 | 完整性检查 |
| PROPERTY_DEGRADATION | MW/LogP 超出 drug-like 范围 | 属性守卫 |
| PAINS_OR_REACTIVE_ALERT | 包含 PAINS 或 Brenk 警报基团 | 药物化学安全 |
| OVERGROWN_HYDROPHOBIC | 过度填充疏水口袋导致溶解度极低 | 平衡设计 |
| WRONG_EXIT_VECTOR | 选择了化学不合理的出口方向 | 出口向量学习 |

每条负样本附带 `negative_reason` 标签，模型通过 `negative_reason_head` 学习分类错误类型 → 推理时可自动检测并回退。

**负样本具体例子：**

```
正轨迹 (CDK2): 吡啶 → 苯环(LEU83疏水) → 氨基(ASP86供体) → terminate
  SMILES: "Nc1ccnc(-c2ccccc2)c1", QED=0.55, SA=2.1, 价态合法 ✓

负轨迹 1 (INVALID_VALENCE): 故意生成超价结构
  例如：中性五价氧（5 bonds, no charge）、六价碳、或超出允许价态的任何原子
  问题: 无法通过 RDKit SanitizeMol, valence error
  生成方式: ActionMaskEngine 故意关闭化合价检查, 允许非法原子类型
  negative_reason = INVALID_VALENCE (index 0)

  > INVALID_VALENCE 负样本必须无法通过 RDKit sanitization。
  > 硝基吡啶是合法结构（如 3-硝基吡啶），不应作为 INVALID_VALENCE 示例。
  > 具体 SMILES 不重要——关键是任何导致 RDKit valence error 的原子价态组合。

负轨迹 2 (PROTEIN_CLASH): 吡啶 → 大萘环(强行放在 LEU83 + ASP86 之间)
  N4-ASP86 距离 = 1.8Å < vdw_sum (2.9Å) → 严重空间碰撞
  negative_reason = PROTEIN_CLASH (index 3)

负轨迹 3 (PROPERTY_DEGRADATION): 吡啶 → 苯环 → 萘 → 蒽 → 萘
  MW = 332, LogP = 5.8 (超 Lipinski Ro5)
  PropertyGuardHead 应在第 3 步就回退, 但负轨迹故意让它继续
  negative_reason = PROPERTY_DEGRADATION (index 5)
```

**Teacher Forcing — 具体训练过程（scaffold-based + 层次化决策）：**

```
已知: CDK2 口袋 + 一个已知活性分子 "Nc1ccnc(-c2ccccc2)c1" (4-氨基-2-苯基吡啶)

Scaffold 提取 (Murcko):
  → scaffold = "c1ccncc1" (吡啶为核心骨架)
  → 剩余碎片 = ["c1ccccc1" (苯环), "[NH2]" (氨基)]
  → SubstituentDecomposer 排序: 苯环(距离1) → 氨基(距离1)

InteractionAttribution 归因:
  Step 1 (加苯环): intent=FILL_HYDROPHOBIC, hotspot=LEU83 疏水区
  Step 2 (加氨基): intent=SATISFY_PROTEIN_ACCEPTOR_SITE, hotspot=ASP86

ReactionTemplateAnnotator 匹配:
  Step 1: reaction=DIRECT_C_C_OR_C_N_ATTACHMENT (芳香-芳香直接连接)
  Step 2: reaction=GENERIC_DIRECT_ATTACHMENT (氨基直接连接芳环, 非酰胺化)

> **注意**: Step 2 的 `[NH2]` 直接连到芳环碳上形成芳香 C-N 键（anilino 类），不是 amide coupling。Amide coupling 需要羧酸/酰氯 + 胺生成 C(=O)N。同时 `NO_REACTION_PLACE_SCAFFOLD` 仅用于 Step 0 放置骨架，不用于后续取代基添加。

ExitVectorExtractor 提取:
  Step 0 后: exit_vectors = [(ortho, C_single_bond), (para, C_single_bond)] (吡啶2个出口)
  Step 1 后: exit_vectors = [(ortho, N_single_bond)] (氨基1个出口)
  Step 2 后: exit_vectors = [] (无出口 → terminate)

MedChemTrajectoryBuilder 生成正轨迹:
  Step 0: intent=PLACE_SCAFFOLD, reaction=NO_REACTION_PLACE_SCAFFOLD, fragment="c1ccncc1"
  Step 1: intent=FILL_HYDROPHOBIC, reaction=DIRECT_C_C_OR_C_N_ATTACHMENT, fragment="c1ccccc1", exit=(ortho,C)
  Step 2: intent=SATISFY_PROTEIN_ACCEPTOR_SITE, reaction=GENERIC_DIRECT_ATTACHMENT, fragment="[NH2]", exit=(none)
  Step 3: intent=TERMINATE

> `NO_REACTION_PLACE_SCAFFOLD` 仅用于 Step 0。后续步骤即使无特定反应模板，也使用 `GENERIC_DIRECT_ATTACHMENT` 或 `LOW_CONFIDENCE_ATTACHMENT`，不复用骨架放置标签。

训练时，Step 1 的样本:
  memory = WM node_features (128, 512)    ← 冻结, "口袋记忆"
  pocket_embedding = WM pocket_emb (512,) ← 冻结
  seq_tokens = [47]                        ← 已经放了吡啶 (token_id=47)
  prev_actions = [0]                        ← 上一步意图是 PLACE_SCAFFOLD
  unmet_interaction_type_mask = [0,0,1,0,0,0,0]  ← ASP86 (protein acceptor, index 2) 尚未满足
  current_graph = (atom_types=[7,6,6,6,6,6], bond_matrix=...)  ← 吡啶环
  exit_vector_features = [(ortho,C,0.8), (para,C,0.6)]  ← 2个可用出口

  allowed_reaction_mask (11维):
    [NO_PLACE=0, DIRECT_CC=1, AMIDE=0, SNAr=0, SUZUKI=1, CLICK=0, ...]
    ← 只有 DIRECT_CC 和 SUZUKI 与 C_single_bond exit vector 兼容

  allowed_fragment_mask (~200维, 部分展示):
    ["c1ccccc1"(苯环)=1, "c1ccncc1"(吡啶)=0, "c1ccc(F)cc1"(氟苯)=1,
     "c1ccc(N)cc1"(苯胺)=1, "C1CCCCC1"(环己烷)=1, "CC(=O)N"(乙酰胺)=0, ...]
    ← 只允许 MW<200 的疏水/小芳香碎片（符合 FILL_HYDROPHOBIC 意图）
    ← 排除已有吡啶（重复）、大酰胺（不符合意图）

  模型预测 (7 个头, 全部命中 GT):
    IntentHead → FILL_HYDROPHOBIC (prob=0.72) → CE = -log(0.72) = 0.33
    ReactionHead → DIRECT_C_C_OR_C_N_ATTACHMENT (prob=0.85) → CE = -log(0.85) = 0.16
    FragmentHead → "c1ccccc1" (苯环, prob=0.65) → CE = -log(0.65) = 0.43
    ExitVectorHead → (ortho, C_single_bond) (prob=0.78) → CE = -log(0.78) = 0.25
    AttachmentHead → site=2 (prob=0.70) → CE = -log(0.70) = 0.36
    BondTypeHead → single_bond (prob=0.88) → CE = -log(0.88) = 0.13
    GeometryHead → predicted=(1.2,3.5,0.1), target=(1.3,3.4,0.0) → MSE = 0.03

  L_step1 = 1.0×0.33 + 0.8×0.16 + 1.0×0.43 + 0.5×0.25
          + 0.3×0.36 + 0.2×0.13 + 0.5×0.03 + ... (其他损失项)
         = 0.33 + 0.13 + 0.43 + 0.13 + 0.11 + 0.03 + 0.02 + ...
         ≈ 1.18

  mask_violation_penalty (pre-mask):
    ReactionHead softmax 中 AMIDE(0.12) + SNAr(0.05) + CLICK(0.08) = 0.25
    FragmentHead softmax 中 "c1ccncc1"(0.08) + "CC(=O)N"(0.04) = 0.12 (仅列出的非法项)
    → penalty ≈ 0.25 + 0.12 = 0.37 (训练数 epoch 后应降到 <0.05)
```

**VAE 隐变量的作用 — 多样性来源：**

```
同一口袋，不同 z 采样 → 不同分子:

z₁ ≈ [-0.3, 0.8, ...] → 策略偏"疏水填充"
  → 先放苯环，再放环己烷，最后加甲基
  → 生成: "CCc1ccc(-c2ccccc2)cc1" (疏水性分子)

z₂ ≈ [0.5, -0.2, ...] → 策略偏"极性互补"
  → 先放吡啶，再放羟基，最后加酰胺
  → 生成: "NC(=O)c1ccnc(O)c1" (极性分子)

z₃ ≈ [0.1, 0.1, ...] → 策略偏"形状填充"
  → 先放稠环，再放小基团填补空隙
  → 生成: "COc1ccc2[nH]ccc2c1" (稠环分子)
```

**KL Annealing 策略：**
- Epoch 1-5: β=0.01（允许模型先学习 reconstruction）
- Epoch 6-15: β 线性从 0.01 增至 0.1
- Epoch 16+: β=0.1（充分正则化）
- 科学依据: Higgins et al. (2017) β-VAE，避免 posterior collapse

**新增验证逻辑：**
- 每 epoch 末，取 10% 数据做验证
- 评估: intent accuracy, reaction accuracy, exit vector accuracy, masked fragment top-5, synthetic feasibility acc, valid step ratio, mask violation rate
- 计算 composite: `val_planner_score = 0.25×intent_acc + 0.20×reaction_acc + 0.20×masked_fragment_top5 + 0.15×exit_vector_acc + 0.10×attach_feas_acc - 0.10×mask_violation_rate`
- Early stopping 基于 `val_planner_score`（取反为 loss）

---

### 3.3 Stage 3: Diffusion Geometric Refiner

| 项目 | 值 | 备注 |
|------|-----|------|
| 可训练模块 | DiffusionGeometricRefiner | |
| 冻结模块 | World Model + Planner | |
| 数据源 | Stage3Dataset（三类数据混合，见下方） | |
| Batch size | 4 (单卡), 16 (4卡 DDP) | 每样本含配体原子坐标，显存大 |
| Epochs | 20 | |
| Optimizer | AdamW(lr=1e-5, weight_decay=0.01) | |
| Scheduler | Linear warmup (5%) → CosineAnnealing | |
| Gradient clip | 0.5 | 保守设置，扩散模型对梯度裁剪敏感 |
| Early stopping | patience=5, monitor=val_noise_loss | |

**数据源（三类混合，解决训练-推理分布错配）：**

| 来源 | 占比 | 生成方式 | 教 Refiner 学到什么 |
|------|------|----------|-------------------|
| S3-A: Crystal-pose noising | 50% | 真实晶体构象 + DDPM 高斯噪声 | 基本去噪能力（小扰动修复） |
| S3-B: RDKit/ETKDG conformer | 25% | RDKit ETKDG 生成的低质量构象 | 构象修复能力（中等偏差修复） |
| S3-C: Planner-generated coarse pose | 25% | 已训练 Stage 2 Planner 生成的粗坐标 | **对齐真实推理分布**（大偏差修复） |

> **关键设计**: S3-C 解决训练-推理分布错配问题。如果 Refiner 只见过真实晶体构象附近的小噪声（S3-A），推理时面对 Planner 输出的 ~1.5Å 偏差粗坐标，可能无法有效修复。S3-B/S3-C 让 Refiner 见过 Planner 的真实错误模式，端到端结果更稳定。

**损失函数（6 项）：**

```
L_s3 = 1.0 × MSE(ε_pred, ε)                               # 核心：噪声预测（DDPM）
     + 0.5 × MSE(refined_coords, coord_target)              # 条件：坐标重建
     + 0.3 × MSE(torsion_corrections, torsion_target)       # 条件：扭转角修正
     + 0.3 × clash_penalty                                   # 约束：蛋白-配体空间冲突惩罚
     + 0.3 × bond_geometry_penalty                           # 约束：键长/键角/芳香平面合理性
     + 0.2 × interaction_recovery_loss                       # 条件：精修后关键相互作用恢复
```

**新增损失项含义：**

| 损失 | 含义 | 计算方式 |
|------|------|----------|
| clash_penalty (0.3) | 减少蛋白-配体空间冲突 | 配体原子与口袋原子距离 < vdw_sum 的 pair 数量归一化 |
| bond_geometry_penalty (0.3) | 保持键长、键角、芳香平面合理 | 与 RDKit/MMFF 理想值的 MSE（键长 ±0.05Å, 键角 ±5°） |
| interaction_recovery_loss (0.2) | 精修后应恢复或增强关键相互作用 | 精修后 hotspot 距离 vs. 理想 H键/疏水距离的 MSE |

**坐标中心化（所有 S3 样本的前置步骤）：**
所有配体和口袋坐标在加噪前以 pocket centroid 中心化，精修后再反中心化回原坐标系。否则 DDPM 的高斯噪声会将绝对坐标向原点收缩。

```
pocket_centroid = pocket_coords.mean(dim=0)        # (3,)
x0_centered = x0 - pocket_centroid                  # 配体坐标中心化
x_t = √ᾱ_t · x0_centered + √(1-ᾱ_t) · ε           # 在中心化坐标上加噪
x_refined = model_denoise(x_t, t)                   # 去噪
x_final = x_refined + pocket_centroid               # 反中心化回原坐标系
```

**扩散训练 — 具体例子（S3-A 晶体构象加噪）：**

```
训练样本: 4-氨基-2-苯基吡啶在 CDK2 口袋中的真实构象

口袋中心 pocket_centroid = (13.0, 8.5, 4.0)

真实坐标 x_0 (8个重原子, 3D, 绝对坐标):
  N1: (12.3, 8.7, 5.1)    ← 氨基 N

中心化后:
  N1_centered = (12.3-13.0, 8.7-8.5, 5.1-4.0) = (-0.7, 0.2, 1.1)

随机采样 t = 347 (中等噪声):
  ᾱ_347 = 0.42,  √ᾱ = 0.65,  √(1-ᾱ) = 0.76
  噪声 ε (8, 3): 随机高斯噪声, e.g. ε_N1 = (0.3, -0.1, 0.2)
  加噪后: N1_t = 0.65 × (-0.7, 0.2, 1.1) + 0.76 × (0.3, -0.1, 0.2)
             = (-0.46, 0.13, 0.72) + (0.23, -0.08, 0.15)
             = (-0.23, 0.05, 0.87)  ← 中心化坐标偏离 ~1.1Å

  模型预测噪声 ε_pred → Loss = MSE(ε_pred, ε) + 0.3×clash + 0.3×bond_geom + 0.2×interact

  去噪完成后: x_final = x_refined_centered + pocket_centroid → 回到绝对坐标系
```

**扩散训练 — 具体例子（S3-C Planner 粗坐标）：**

```
训练样本: Stage 2 Planner 对 CDK2 口袋生成的粗坐标

Planner 输出 (精度 ~1.5Å):
  N4: (14.5, 7.0, 3.7)  ← 吡啶 N，偏离 ASP86 0.8Å
  C3: (14.3, 8.8, 4.0)  ← 吡啶 C，偏离 ~0.6Å

Refiner 输入: Planner 粗坐标 + DDPM 噪声
  → 此时偏差可达 2-3Å（比 S3-A 的 ~5Å 更接近推理场景）
  → 模型学习在"Planner 的真实错误"基础上去精修
  → clash_penalty 惩罚 N4 与蛋白的碰撞
  → interaction_recovery_loss 鼓励 N4 向 ASP86 靠近形成 H键
```

**推理时 Refiner 的实际工作（条件式精修，非无条件生成）：**

```
Planner 给出的粗坐标 x_coarse (精度 ~1.5Å):
  N4: (14.5, 7.0, 3.7)  ← 吡啶 N，偏离 ASP86 0.8Å

推理时采用 conditional refinement，而非从纯噪声生成:
  0. 以 pocket centroid 中心化所有坐标
  1. 取中间时间步 t_refine = 100 (非 t=1000)
  2. 对中心化后的 Planner 粗坐标加噪: x_t = √ᾱ_t · x_coarse_centered + √(1-ᾱ_t) · ε
  3. 从 x_t 开始反向去噪 10 步: t=100 → t=90 → ... → t=0
  4. 反中心化: x_final = x_refined_centered + pocket_centroid

Refiner DDPM 10 步精修:
  t=100: Planner 粗坐标 + 中等噪声 (偏离 ~1.5Å)
  t=80:  噪声降低, 粗坐标特征保留
  t=60:  N4 向 ASP86 靠近
  t=40:  N4 与 ASP86 形成 H键几何 (距离 2.9Å)
  t=20:  精细调整角度, H键距离 2.85Å, 角度 168°
  t=0:   最终精修坐标

最终输出:
  N4: (14.2, 7.3, 3.9)  ← 精修后与 ASP86 形成完美 H键
  整体 RMSD vs. 真实: 0.8Å (vs. Planner 的 1.5Å)
  clash_penalty 从 0.35 降到 0.02
  interaction_recovery_loss 从 0.41 降到 0.08
```

> **关键**: 推理时从 Planner coarse pose 的中间噪声态开始精修，而非从 t=1000 纯高斯噪声开始。这样 Planner 的粗坐标发挥起点作用，Refiner 做的是 "distribution-aligned refinement"，而非 "unconditional generation"。训练时 S3-C 数据源（Planner 粗坐标 + 噪声）确保 Refiner 见过此分布。

**条件式精修 vs 无条件生成 — 具体数值对比：**

```
Planner 粗坐标 N4 = (14.5, 7.0, 3.7), ASP86 羧基氧 = (14.0, 7.5, 3.5)

方案 A (无条件, t=1000 纯噪声起点):
  x_1000 = 完全随机高斯噪声 → (2.1, -5.3, 8.7)  ← 口袋外!
  去噪 10 步后:
    x_0 ≈ (13.8, 7.1, 3.3)  ← 找到了大致区域，但 N4-ASP86 距离 = 3.5Å (不够近)
    问题: Refiner 需要从纯噪声中重新定位到口袋区域，10 步太少
    原因: 训练时 S3-A 只见过晶体构象附近的小噪声 (偏离 ~2Å)，
          从未见过 Planner 的真实偏差模式 (偏离 ~1.5Å 但方向有化学规律)

方案 B (条件式, t=100 中间噪声起点, 当前方案):
  ᾱ_100 = 0.88, √ᾱ = 0.94, √(1-ᾱ) = 0.35
  x_100 = 0.94 × (14.5, 7.0, 3.7) + 0.35 × (0.2, -0.1, 0.1)
        = (13.7, 6.6, 3.5)  ← 保留了 Planner 粗坐标的大部分信息!
  去噪 10 步后:
    x_0 ≈ (14.2, 7.3, 3.9)  ← 精确修正, N4-ASP86 距离 = 2.85Å (完美 H键)
    优势: Refiner 只需微调 ~0.5Å，而非从头定位
    原因: S3-C 训练数据让 Refiner 见过 Planner 的真实偏差 + 这种偏差上的噪声

对比:
  方案 A: RMSD 1.5Å → 1.2Å (改善 0.3Å) — 10 步不够从头生成
  方案 B: RMSD 1.5Å → 0.8Å (改善 0.7Å) — 精修为主, 效率更高
```

---

### 3.4 Joint Finetune（两阶段）

> 不要一开始全模型解冻。先调接口层，确认端到端指标改善后再全模型微调。

#### Joint-A: Interface-only Finetune (3 epochs)

| 项目 | 值 | 备注 |
|------|-----|------|
| **可训练模块** | 仅接口层（见下方列表） | 其余全部冻结 |
| 冻结模块 | WM early SE(3) encoder, Planner token embedding, Refiner low-level denoise blocks | |
| 数据源 | 混合 DataLoader：50% S1 + 30% S2 + 20% S3 | |
| Batch size | 4 | |
| Epochs | 3 | |
| Optimizer | AdamW(lr=1e-6, weight_decay=0.01) | |

**可训练接口层（仅解冻这些）：**

| 模块 | 解冻层 | 冻结层 |
|------|--------|--------|
| World Model | `final_proj` (输出投影) | SE(3) encoder 8 层 attention blocks |
| Planner | `cross_attention_layers`, `geometry_head` | token embedding, fragment/action heads 基础参数 |
| Refiner | `pocket_cross_attention` layers | 低层 denoise blocks (1-3) |

**损失函数（与 v1 相同的混合 batch，降权）：**

```
每个 batch 包含 50% S1 + 30% S2 + 20% S3 样本:

S1 样本:
  L_s1_joint = 0.1 × CE(hotspot_scores, hotspot_labels)    # 降权 10x
             + 0.05 × MSE(intensity, intensity_labels)

S2 样本:
  L_s2_joint = 0.1 × CE(intent_logits, intent_labels)      # 降权 10x
             + 0.1 × CE(fragment_logits, fragment_labels)

S3 样本:
  L_s3_joint = 0.05 × noise_loss                            # 降权 20x

L_joint_a = L_s1_joint + L_s2_joint + L_s3_joint
```

**Joint-A 混合 batch 具体例子：**

```
Batch size = 4, 混合比例 50/30/20:

sample_1 (S1): CDK2 口袋 128 原子 → hotspot CE=0.15, intensity MSE=0.08
  梯度流向: WM final_proj, SE(3) encoder (冻结, 梯度被截断)

sample_2 (S1): EGFR 口袋 96 原子 → hotspot CE=0.22, intensity MSE=0.11
  梯度流向: WM final_proj

sample_3 (S2): CDK2 + 苯环已放 → intent CE=0.18, fragment CE=0.35
  梯度流向: Planner cross_attention_layers, geometry_head
  WM node_features 作为输入, 但 requires_grad=False, 无梯度传回 WM

sample_4 (S3): CDK2 + 完整配体 8 原子 → noise MSE=0.12
  梯度流向: Refiner pocket_cross_attention layers

L_batch = 0.1×(0.15+0.22)/2 + 0.05×(0.08+0.11)/2     # S1 降权
        + 0.1×(0.18+0.35)/2                             # S2 降权
        + 0.05×0.12                                     # S3 降权
       = 0.019 + 0.005 + 0.027 + 0.006
       = 0.057  ← 比 Stage 1 单独训练的 loss (~0.5) 小 10x

解读:
  - S1 样本: 只有 WM final_proj 收到梯度, encoder 内部被冻结
  - S2 样本: Planner cross_attn 收到梯度, WM 输出作为常数
  - S3 样本: Refiner pocket_cross_attn 收到梯度
  - 损失降权 10-20x: 防止 Joint 阶段覆盖各 Stage 学到的最优参数
  - 3 个 epoch 后, 接口层已微调对齐 → 可评估是否进入 Joint-B
```

**Joint-A 的目的**: 只调"接口"——WM 输出的投影、Planner 的交叉注意力、Refiner 的口袋注意力。让三层之间的通信协议对齐，而不改变各自的内部表征。类似三支团队修改各自的 API 接口格式，不动核心业务逻辑。

#### Joint-B: Full Low-lr Finetune (2 epochs)

| 项目 | 值 | 备注 |
|------|-----|------|
| **条件** | Joint-A 后端到端指标有改善 | Joint-A 接受标准：端到端 validity、interaction satisfaction、clash rate 在验证集上有改善，且 QED/SA 不退化。若不满足，跳过 Joint-B，使用 Joint-A checkpoint |
| 可训练模块 | 全部 World Model + Planner + Refiner | |
| 冻结模块 | 无 | |
| 数据源 | 同 Joint-A | |
| Batch size | 4 | |
| Epochs | 2 | |
| Optimizer | AdamW(lr=5e-7, weight_decay=0.01) | 比 Joint-A 更低的 lr |

**梯度监控（必须开启）：**

```python
# 每个 batch 记录各模块梯度范数
grad_norm_world_model = torch.nn.utils.clip_grad_norm_(world_model.parameters(), max_norm=float('inf'))
grad_norm_planner = torch.nn.utils.clip_grad_norm_(planner.parameters(), max_norm=float('inf'))
grad_norm_refiner = torch.nn.utils.clip_grad_norm_(refiner.parameters(), max_norm=float('inf'))

# 异常检测: 如果某模块梯度范数 > 其他模块 10x 以上，暂停该模块的 loss
if grad_norm_world_model > 10 * grad_norm_planner:
    logger.warning(f"WM grad norm too high: {grad_norm_world_model:.2f}, reducing S1 loss weight")
```

**直觉解释 — 两阶段 Joint 的逻辑：**

```
三个阶段各自训练后，可能出现"接口不匹配":

  Stage 1 WM 输出的 node_features 最适合 Stage 1 的损失
  Stage 2 Planner 在"理想化"的 memory 上训练，没见过真实的 WM 噪声
  Stage 3 Refiner 在 GT 坐标上训练，没见过 Planner 的"笨拙"粗坐标

Joint-A (接口微调):
  只解冻接口层 (WM final_proj, Planner cross_attn, Refiner pocket_cross_attn)
  3 个 epoch 让三层之间的通信格式对齐
  风险极低: 内部表征不变，只改"说话方式"

Joint-B (全模型微调, 仅当 Joint-A 成功):
  全模型 lr=5e-7 微调 2 个 epoch
  梯度监控防止某一模块主导
  如果 Joint-A 后指标下降 → 跳过 Joint-B，用 Joint-A 的 checkpoint

比喻: 三个专家分别训练后
  - Joint-A: 开协调会，统一沟通格式 (接口对齐)
  - Joint-B: 做一个真实项目，边做边微调配合 (全模型微调)
    如果协调会就出了问题 → 不做项目，回去改各自的方案
```

**损失权重降 10x 的原因：**
- 如果 joint 时用原始权重，WM 会被"拉回" Stage 1 的最优点，丢失 Stage 2/3 需要的特征
- 降权 10x + lr 降 100x = 每步参数更新仅为原来的 0.1%，确保只做微调

**需修复：**
- 当前 joint finetune 未使用 AMP，导致显存浪费
- 添加 `torch.autocast` + `GradScaler`（与 Stage 1/2/3 一致）

---

## 四、Affinity Predictor 和 Scoring System 的训练策略

### 4.1 SurrogateAffinityPredictor

**当前状态：** 接受但从未训练。推理时使用。

**训练方案（独立于 4 阶段，可选）：**
- 使用 PDBbind 的 binding_affinity 标签
- 输入：WM 编码的 pocket features + ligand graph embedding
- 损失：MSE(predicted_affinity, true_pKd)
- 数据：PDBbind refined (~4,800) + general (~19,000)
- 建议在 Stage 1 完成后、Stage 2 开始前独立训练
- Epochs: 30, lr: 1e-4, 有验证和 early stopping

**本次训练建议：** **暂不训练**。Affinity predictor 可在推理时使用规则函数（如 Vina score）替代。如需训练，在 Stage 1 之后单独进行。

### 4.2 MolecularScoringSystem

**当前状态：** `dimension_weights` 为 learnable Parameter，但从未更新。

**训练方案：**
- Scoring system 的 `dimension_weights` 可通过 ranking loss 学习
- 输入：生成分子的 8 维评分 + 真实 binding affinity 作为 oracle
- 损失：pairwise ranking loss（正样本得分 > 负样本得分）
- 但此训练需要 Stage 2 已训练好的 Planner 生成分子，属于 **迭代训练**（不在初版训练中）

**本次训练建议：** **使用均匀权重**（8 维各 1/8），不做学习。

---

## 五、评估指标体系

> 评估分三层：先证明生成合法，再证明药物化学质量，最后证明结合能力。另加 Planner 专项指标证明规划能力。

### 5.1 各阶段内部评估（训练时监控）

| Stage | 指标 | 计算方式 | 目标值 |
|-------|------|----------|--------|
| S1 | Hotspot Accuracy | 7-class accuracy | >0.70 |
| S1 | Hotspot Macro-F1 | macro F1 across 7 classes | >0.60 |
| S1 | Interaction-type Macro-F1 | 7-class interaction type F1 | >0.55 |
| S1 | H-bond Role Accuracy | donor/acceptor/none 3-class | >0.65 |
| S1 | Intensity Spearman | rank correlation | >0.5 |
| S1 | Ligand-distance Spearman | pred vs. true distance to ligand centroid | >0.6 |
| S1 | Top-K Hotspot Recovery | Top-K predicted hotspots ∩ true binding sites / K | >0.7 (K=10) |
| S1 | Contact-map Recovery | predicted contact map vs. true ligand contact | >0.5 |
| S2 | Intent Accuracy | 12-class top-1 | >0.6 |
| S2 | Reaction Accuracy | 11-class top-1 (masked) | >0.5 |
| S2 | Fragment Accuracy | ~200-class top-1 (masked) | >0.3 |
| S2 | Fragment Top-5 | ~200-class top-5 | >0.6 |
| S2 | Exit Vector Accuracy | top-1 | >0.5 |
| S2 | Geometry MSE | coord prediction | 趋势下降 |
| S2 | Synthetic Feasibility Acc | binary | >0.7 |
| S2 | Mask Violation Rate | 被 mask 选项的预测频率 | <5% |
| S3 | Noise Loss | MSE(ε_pred, ε) | 趋势下降 |
| S3 | Coord RMSD | vs. GT coords | <2.0 Å |
| S3 | Clash Penalty | protein-ligand vdW clash rate | 趋势下降 |
| S3 | Bond Geometry | bond length/angle deviation from ideal | 趋势下降 |
| S3 | Interaction Recovery | hotspot distance vs. ideal H-bond distance | 趋势下降 |
| S3 | S3-C vs S3-A RMSD | Planner coarse vs. crystal input RMSD gap | <0.5 Å 差距 |

### 5.2 端到端评估（推理时，三层体系）

#### 5.2.1 Layer 1: 生成合法性

> 证明模型不是生成化学垃圾。

| 指标 | 工具 | 目标值 | 含义 |
|------|------|--------|------|
| Validity | RDKit MolFromSmiles | >80% | SMILES 可解析为合法分子 |
| Sanitization success | RDKit SanitizeMol | >80% | 通过 RDKit 标准化检查 |
| Valence error rate | RDKit 原子化合价检查 | <5% | 每个原子化合价合法 |
| Aromaticity error rate | RDKit 芳香性检查 | <5% | 芳香环电子规则正确 |
| Fragment attachment validity | 自定义检查 | >90% | 碎片连接位点化学合法 |
| Reaction feasibility rate | ReactionTemplateAnnotator | >70% | 所用连接方式有对应反应 |
| Mask violation rate | ActionMaskEngine | 0% | 模型未预测被 mask 的选项 |

#### 5.2.2 Layer 2: 药物化学质量

> 证明模型不是只刷 docking 分数。

| 指标 | 工具 | 目标值 | 含义 |
|------|------|--------|------|
| QED | RDKit QED | >0.3 (均值) | 综合药物相似性 |
| SA Score | RDKit sascorer | <5 (均值) | 合成可及性 (1-10, 越低越好) |
| Lipinski Ro5 | RDKit Descriptors | >70% 通过率 | MW<500, LogP<5, HBD≤5, HBA≤10 |
| PAINS filter | RDKit FilterCatalog | 0% 命中 | 排除 Pan-Assay Interference Compounds |
| Brenk filter | RDKit FilterCatalog | <5% 命中 | 排除已知毒性/反应性基团 |
| Fsp3 | RDKit | >0.4 (均值) | sp3 碳比例, 与临床成功率正相关 |
| cLogP | RDKit CLogP | 集中 1-3 | 口服药物最佳亲脂性区间 |
| TPSA | RDKit TPSA | 60-140 | 拓扑极性表面积, 影响渗透性 |
| HBD / HBA | RDKit Descriptors | HBD≤5, HBA≤10 | 氢键供/受体数 |
| Rotatable bonds | RDKit | ≤10 | 可旋转键数, 影响口服生物利用度 |
| Aromatic ring count | RDKit | ≤3 | 芳环数, 过多影响溶解度 |
| Molecular weight distribution | RDKit MW | 200-500 Da 集中 | 分子量分布 |
| Strain energy | MMFF 力场 | <10 kcal/mol | 构象张力能 |
| Clash rate | 自定义 vdW 检查 | <5% | 蛋白-配体空间碰撞率 |

#### 5.2.3 Layer 3: 结构结合质量

> 证明生成分子确实利用了口袋相互作用。

| 指标 | 工具 | 目标值 | 含义 |
|------|------|--------|------|
| Vina affinity | AutoDock Vina | > -6.0 kcal/mol (均值) | 对接亲和力 |
| Pose clustering stability | Vina 10x docking | 最大簇 >50% | 对接构象稳定性 |
| IFP Tanimoto | 自定义 | >0.3 (vs. 原始配体) | 相互作用指纹相似度 |
| Contact map overlap | 自定义 | >0.4 | 蛋白接触图重叠率 |
| Interaction satisfaction | WM scoring | >0.5 | 口袋交互满足度 |
| Hotspot coverage | WM hotspot 检查 | >60% | Top-K 热点被覆盖比例 |
| H-bond geometry recovery | 距离+角度检查 | >30% 合格 | H键距离 2.5-3.5Å, 角度 >120° |
| Hydrophobic contact recovery | 距离检查 | >40% 合格 | 疏水接触距离 <4.5Å |
| pi-pi / ionic interaction recovery | 距离+角度检查 | >20% 合格 | 芳环堆叠 3.5-5.0Å, 盐桥 <4.0Å |

### 5.3 Planner 专项评估指标（Stage 2 专用）

> 专门证明 Planner 有药物化学决策能力，不只是碎片预测。

| 指标 | 计算方式 | 目标值 | 含义 |
|------|----------|--------|------|
| Intent Accuracy | 12-class top-1 | >0.6 | 意图预测能力 |
| Reaction Accuracy | 11-class top-1 (masked) | >0.5 | 反应选择能力 |
| Exit Vector Accuracy | top-1 | >0.5 | 出口向量学习质量 |
| Masked Fragment Top-5 | ~200-class top-5 (masked) | >0.6 | 碎片选择能力（必须 masked，否则无意义） |
| Synthetic Feasibility Rate | 生成分子的合成可行性评估 | >70% | 不是只选碎片，还要能合成 |
| Valid Step Ratio | 每步生成的化学合法性 | >80% | 规划过程中每步都合法 |
| Interaction Delta Spearman | 逐步添加碎片后交互得分变化趋势 | >0.3 | Planner 知道"加了碎片后交互变好" |
| Property Delta MAE | MW/LogP/SA 变化量预测 vs. 真实 | 趋势下降 | PropertyGuard 头的预测精度 |
| Trajectory Confidence | 模型对整条轨迹的平均置信度 | >0.6 | 模型知道自己在做什么 |

> **不要只报 fragment top-5 accuracy。** fragment top-5 只能说明它会预测碎片，不能说明它会做药物化学规划。以上 9 个指标综合证明 Planner 的层次化决策能力。

---

## 六、硬件与运行

### 6.1 硬件配置

| 项目 | 规格 |
|------|------|
| GPU | 4×48GB NVIDIA RTX 5880 Ada |
| CUDA | 12.0+ |
| 分布式 | DDP (torchrun) |
| 精度 | bf16-mixed |
| 预计显存峰值 | Stage 1: ~32GB/卡, Stage 2: ~40GB/卡, Stage 3: ~28GB/卡, Joint: ~44GB/卡 |

### 6.2 预计训练时间

| Stage | Epochs | 每 Epoch (4卡) | 总计 |
|-------|--------|---------------|------|
| S1 | 50 | ~15 min | ~12.5 h |
| S2A | 10-15 | ~30 min | ~5-7.5 h |
| S2B | 10 | ~35 min | ~5.8 h |
| S2C | 5 | ~45 min | ~3.75 h |
| S3 | 20 | ~20 min | ~6.7 h |
| Joint-A | 3 | ~35 min | ~1.75 h |
| Joint-B | 2 (条件通过) | ~40 min | ~1.3 h |
| **总计** | | | **~37-39 h** |

### 6.3 Checkpoint 管理

```
checkpoints/
  stage1_epoch49.pt          # S1 best model
  stage2a_epoch14.pt         # S2A best model (supervised)
  stage2b_epoch9.pt          # S2B best model (scheduled sampling)
  stage2c_epoch4.pt          # S2C best model (rollout ranking)
  stage3_epoch19.pt          # S3 best model
  joint_a_epoch2.pt          # Joint-A best model (interface-only)
  joint_b_epoch1.pt          # Joint-B best model (full, if passed)
  best_overall.pt            # 复制最佳验证指标的 checkpoint
```

Checkpoint 格式:
```python
{
    "world_model": world_model.state_dict(),
    "planner": planner.state_dict(),
    "refiner": refiner.state_dict(),
    "epoch": epoch,
    "stage": "stage1",
    "config": config_dict,
}
```

---

## 七、需要实现的代码改动

### 7.1 P0: 训练前必须完成

| 编号 | 文件 | 改动 | 工作量 |
|------|------|------|--------|
| D-1 | `molego/data/pdbbind_dataset.py` | `_complex_to_sample` 扩展为 v2，生成 ligand-conditioned hotspot (7类)、interaction type、hbond label、ligand distance target | 中 |
| D-2 | `molego/data/split_utils.py` | 新建：random / protein-level / scaffold-level split 实现 | 小 |
| D-3 | `molego/data/exit_vectors.py` | 新建 `ExitVectorExtractor`：从分子图提取未饱和原子作为出口向量，编码方向+类型 | 中 |
| D-4 | `molego/data/substituent_decomposer.py` | 新建 `SubstituentDecomposer`：从完整配体生成 scaffold + substituent steps（基于 Murcko scaffold） | 中 |
| D-5 | `molego/data/interaction_attribution.py` | 新建 `InteractionAttribution`：为每一步添加 intent_label 和 interaction_delta_target | 中 |
| D-6 | `molego/data/reaction_templates.py` | 新建 `ReactionTemplateAnnotator`：为每一步添加 reaction-like label 和 label_confidence | 中 |
| D-7 | `molego/data/stage2_dataset_v2.py` | 新建 `Stage2DatasetV2`：整合上述模块，输出 intent、reaction、fragment、exit_vector、mask、geometry、property_delta 等全部字段 | 大 |
| D-8 | `molego/data/action_masks.py` | 新建 `ActionMaskEngine`：约束价态、芳香性、连接位点、键型、环大小、不稳定结构 | 中 |
| D-9 | `molego/data/stage3_dataset_v2.py` | 新建 `Stage3DatasetV2`：包含 crystal noising (S3-A)、RDKit conformer (S3-B)、Planner coarse pose (S3-C) 三类输入 | 中 |
| D-10 | `molego/training/trainer.py` | 重写为 TrainerV2：支持 Stage2A/2B/2C 分段训练、scheduled sampling、rollout ranking、Joint-A/B 两阶段、梯度监控 | 大 |

### 7.2 P1: 正式实验前完成

| 编号 | 文件 | 改动 | 工作量 |
|------|------|------|--------|
| D-11 | `molego/training/eval_planner.py` | 新建 Planner 专项评估：Intent accuracy、reaction accuracy、exit vector accuracy、valid step ratio、interaction delta、property delta、trajectory confidence | 中 |
| D-12 | `molego/training/eval_e2e.py` | 新建端到端三层评估：Layer 1 合法性 (7 指标)、Layer 2 药物化学 (14 指标)、Layer 3 结合质量 (9 指标) | 大 |
| D-13 | `molego/training/ablation.py` | 新建消融脚本：no hotspot、no reaction constraint、no Refiner、no VAE、no mask、BRICS vs scaffold | 中 |
| D-14 | `molego/training/grad_monitor.py` | 新建梯度监控：joint finetune 中记录 WM/Planner/Refiner 各模块 grad norm，异常检测 | 小 |

### 7.3 模型结构改动

| 编号 | 文件 | 改动 | 工作量 |
|------|------|------|--------|
| D-15 | `molego/planner/fragment_generator.py` | 新增 7 个预测头：IntentHead (12), ReactionHead (11), FragmentHead (~200), ExitVectorHead, AttachmentHead, BondTypeHead, PropertyGuardHead。每个头包含 hard mask 接口 | 大 |
| D-16 | `molego/planner/fragment_generator.py` | 新增 `SyntheticFeasibilityPredictor`：预测反应可行性 BCE | 小 |
| D-17 | `molego/world_model/pocket_encoder.py` | hotspot_proj 输出维度 4→7（七类热点） | 小 |
| D-18 | `molego/training/trainer.py` | KL annealing (β schedule) | 小 |
| D-19 | `configs/training/default.yaml` | 补充所有 stage (含 2A/2B/2C/Joint-A/B) 的完整配置 | 小 |

---

## 八、风险与缓解

| 风险 | 影响 | 概率 | 缓解措施 |
|------|------|------|----------|
| MedChemTrajectory 质量差，S2 学不到有效策略 | Planner 生成分子质量低 | 中 | 3 条正轨迹 + 9 种负轨迹 + rollout ranking 自动筛选；Go/No-Go #1 验证 |
| S1 hotspot 标签过于简化（基于阈值） | WM 无法准确识别真实相互作用 | 中 | 用 InteractionExtractor 的真实 h-bond/hydrophobic 对作为标签来源 |
| Intent/Reaction 标注不准确 | 层次化决策学习偏差 | 中 | InteractionAttribution + ReactionTemplateAnnotator 双重验证；label_confidence 加权 loss |
| Hard mask 过于严格，限制探索 | Planner 多样性降低 | 低 | 默认推理使用 hard mask 确保化学合法性；仅在 ablation 或 diversity stress test 中 soft relax，且生成分子必须经过 RDKit sanitization + ActionMaskEngine 二次过滤；Stage 2C rollout ranking 补偿多样性 |
| Stage 2B scheduled sampling 导致训练不稳定 | 损失震荡 | 中 | 采样比例从 0.1 缓慢递增到 0.3；梯度裁剪 1.0 |
| Stage 2 posterior collapse（KL→0） | VAE 失去多样性，planner 模式坍缩 | 中 | KL annealing + free bits (0.25 nats) |
| Stage 3 坐标系不一致（WM 坐标更新 vs. 真实坐标） | Refiner 学不到有效精修 | 低 | 确保 S3 输入坐标与 S1 输出坐标系一致 |
| Stage 3 训练-推理分布错配 | Refiner 只会修小扰动，面对 Planner 大偏差时失效 | 中 | S3-C 数据源（Planner 粗坐标）占比 25%，确保 Refiner 见过 Planner 的真实错误模式 |
| 44GB 显存不足以跑 Joint | Joint finetune 无法执行 | 低 | Gradient accumulation (4步) 有效等价 batch_size=16 |
| CrossDocked 数据质量参差不齐 | 噪声标签影响训练 | 中 | 使用 PDBbind refined 作为主数据集，CrossDocked 仅做 S1 预训练 |

---

## 九、执行顺序

```
Week 0: Data and Trajectory Go/No-Go (1 周内完成)
  ├── 1. 验证 PDBbindDataset v2 字段完整性 — D-1 加载数据, 检查 batch dict 所有字段
  ├── 2. 验证 protein/scaffold split 可用 — D-2 加载 split, 检查 train/val/test 无泄漏
  ├── 3. 验证 MedChemTrajectoryBuilder 可标注性 — D-4+D-5+D-6 取 100 complex, 标注 intent/reaction/exit_vector
  │         成功标准: ≥75% intent 可分配, ≥60% reaction 可分配, ≥80% exit vectors 合法
  │         失败响应: 增强 InteractionAttribution / ReactionTemplateAnnotator 规则
  ├── 4. 验证 action mask 下随机生成合法性 — D-8 随机权重 + mask 生成 1000 分子
  │         成功标准: validity >70%, sanitization >70%, valence <5%, aromaticity <5%, mask violation 0%
  │         失败响应: 修复 vocabulary / mask / attachment mapping bug
  └── 5. 人工检查 20 条 trajectory — 计算化学研究生判断药物化学合理性
          成功标准: ≥70% 轨迹被判断为合理

Week 0 末: Go/No-Go 决策点
  ├── 全部通过 → 进入 Phase 1
  ├── 任一失败 → 按失败响应处理后重测
  └── 两个以上失败 → 暂停, 重新评估项目方向

Phase 1: Stage 1 Training — Ligand-Conditioned Interaction World Model
  ├── D-17: hotspot_proj 4→7
  ├── D-19: 更新 config
  ├── 训练 50 epochs (或 early stopping, protein-level split)
  ├── 验证: hotspot macro-F1 >0.6, Top-K recovery >0.7, ligand-distance Spearman >0.6
  └── 保存: stage1_epoch{N}.pt

Phase 2A: Planner Supervised Pretraining (10-15 epochs)
  ├── D-15: 模型新增 7 个预测头
  ├── D-18: KL annealing
  ├── D-7: Stage2DatasetV2 接入
  ├── 训练 intent / reaction / fragment / exit vector / geometry (teacher forcing)
  ├── 验证: intent acc >0.6, reaction acc >0.5, fragment top-5 >0.6
  └── 保存: stage2a_epoch{N}.pt

Phase 2B: Constraint-Aware Scheduled Sampling (10 epochs)
  ├── D-8: ActionMaskEngine 激活 hard mask
  ├── D-16: SyntheticFeasibilityPredictor 激活
  ├── scheduled sampling ratio 0.1→0.3
  ├── 训练加入 action mask + synthetic feasibility + property_delta
  ├── 验证: mask violation rate <5%, synthetic feasibility acc >0.7
  └── 保存: stage2b_epoch{N}.pt

Phase 2C: Rollout Ranking Fine-Tuning (5 epochs)
  ├── 每步生成 K=8 候选分子
  ├── 评分: QED×0.35 + (1-SA_norm)×0.25 + surrogate_interaction_score×0.30 - clash - PAINS - property_violation
  ├── 注: 完整 Vina 仅用于 Phase 6 阶段性评估；Tanimoto 不进入训练 reward；候选去重仅作采样启发式
  ├── 用完整生成分子质量做 ranking loss
  ├── 验证: 生成分子 QED + SA 综合分提升
  └── 保存: stage2c_epoch{N}.pt

Phase 3: Refiner Training (20 epochs)
  ├── D-9: Stage3DatasetV2 (S3-A/B/C 三类数据源)
  ├── 训练 S3-A(50%) + S3-B(25%) + S3-C(25%)
  ├── 验证: noise loss + clash + bond geometry + interaction recovery 趋势下降
  └── 保存: stage3_epoch{N}.pt

Phase 4: Interface-Only Joint Finetune (3 epochs)
  ├── D-10: TrainerV2 Joint-A 模式
  ├── 仅解冻 WM final_proj + Planner cross_attention + Refiner pocket_cross_attention
  ├── 验证: 端到端 Layer 1-3 指标 vs. 未 joint 基线
  └── 保存: joint_a_epoch{N}.pt

Phase 5: Full Low-Lr Joint Finetune (2 epochs, 条件)
  ├── 条件: Phase 4 端到端指标有改善
  ├── D-14: 梯度监控激活
  ├── 全模型 lr=5e-7 微调
  ├── 监控: grad_norm WM/Planner/Refiner, 异常则暂停
  └── 保存: joint_b_epoch{N}.pt

Phase 6: End-to-End and Ablation Evaluation
  ├── D-11: Planner 专项评估 (9 个指标)
  ├── D-12: 端到端三层评估
  │   ├── Layer 1 合法性 (7 指标)
  │   ├── Layer 2 药物化学 (14 指标)
  │   └── Layer 3 结合质量 (9 指标)
  ├── D-13: 消融实验
  │   ├── no hotspot
  │   ├── no reaction constraint
  │   ├── no Refiner
  │   ├── no VAE
  │   ├── no mask
  │   └── BRICS vs scaffold
  └── 输出: 完整评估报告 + 论文图表数据
```

---

## 十、待用户审批决策

1. ~~**Stage 2 数据策略**~~: 已改为 scaffold-based + 层次化决策（intent→reaction→fragment→exit_vector）。
2. **Affinity Predictor**: 本次是否训练？建议暂不训练，推理时用 Vina 替代。
3. **CrossDocked 使用**: 仅用于 S1 预训练还是也用于 S2/S3？
4. **KL annealing 终值**: β_max=0.1 还是 0.01？论文常用 0.1。
5. ~~**评估分子数**~~: 已确定 1000 分子 + Vina docking top 100 + M-5 药物化学指标 + M-9 反向对接验证 + 10 个 Planner 专项指标。
6. **DDP 实现**: 使用 torchrun 还是 PyTorch Lightning？当前 trainer 是原生 PyTorch。
7. **热点标签 7 类**: M-4 已扩展（none/donor/acceptor/hydrophobic/ionic/pi_stacking/cation_pi），是否需要调整类别？
8. **Go/No-Go 阈值**: 轨迹质量 ≥75%/60%/80%、过拟合 <15%、validity >70% 是否可接受？
9. **Stage 2 子阶段比例**: 2A(10-15 epoch) + 2B(10 epoch) + 2C(5 epoch) = 25-30 epoch，总时长略增 ~3h，是否可接受？
10. **负样本 9 种类型**: INVALID_VALENCE, REACTION_INFEASIBLE, HIGH_STRAIN, PROTEIN_CLASH, UNSATISFIED_HOTSPOT, PROPERTY_DEGRADATION, PAINS_OR_REACTIVE_ALERT, OVERGROWN_HYDROPHOBIC, WRONG_EXIT_VECTOR。是否需要调整？
11. **Rollout Ranking K 值**: K=8-16 候选分子，显存增加约 8x。建议 K=8 先试，是否可接受？
12. **PropertyGuard 阈值**: MW_delta > +150 或 LogP_delta > +2.0 或 SA_delta > +1.5 时回退。阈值是否合理？
13. **Stage 3 数据比例**: S3-A(50%) + S3-B(25%) + S3-C(25%)。S3-C 需要 Stage 2 训练完成，是否可接受先 S1→S2→S3 的串行依赖？
14. **Joint 两阶段**: Joint-A(3 epoch, 接口层) + Joint-B(2 epoch, 条件通过)。Joint-B 如果 Joint-A 后指标不改善则跳过。是否可接受？

---

## 十一、科学家视角可行性审查

> 基于 bio-research 插件的 Scientific Problem Selection 框架
> 参考: Fischbach & Walsh, "Problem choice and decision trees in science and engineering", Cell, 2024

### 11.1 项目定位（Optimization Function）

**MoLego 是什么类型的项目？**

MoLego 本质上是一个 **Technology Development** 项目——它试图构建一个新的计算工具来解决药物分子设计问题。

| 评估轴 | 评分 | 理由 |
|--------|------|------|
| X 轴: 广泛使用潜力 | **Medium** | 基于结构的分子生成工具（TargetDiff, Pocket2Mol, DecompDiff）已有开源实现，用户群有限（计算药物化学领域 ~500-1000 个活跃组）。MoLego 需要证明显著优于现有方法才能获得广泛采用。 |
| Y 轴: 关键性 | **Medium-High** | 如果 MoLego 能生成比 TargetDiff 更高质量的分子（更高的 Vina affinity + QED），它对 SBDD 领域有实质贡献。但目前无证据支持此假设。 |

**结论: 在"技术开发"框架下，MoLego 处于 Medium / Medium-High 区间。需要至少在一条轴上拿到 High 才值得投入 ~37 小时训练 + 数月实验。**

### 11.2 风险评估矩阵（Risk Assessment）

按照 bio-research Skill 2 的框架，提取 MoLego 的所有关键假设并评分：

#### Type A: 关于科学现实的假设

| # | 假设 | 类型 | 风险 | 验证时间 | 说明 |
|---|------|------|------|----------|------|
| A1 | 口袋原子的相互作用类型可以用 7 类热点标签充分描述 | Bio | **2** | 6个月 | 已扩展为 7 类（含盐桥、π-π 堆积、阳离子-π），覆盖主要非共价相互作用。仍有卤键、金属配位等未覆盖，但风险从 3 降至 2。 |
| A2 | ReactionTemplateAnnotator 的 reaction-like label 是否可靠 | Bio | **4** | 3个月 | reaction label 基于产物结构模式反推（如看到 C(=O)N 标记为 amide coupling），不是实验验证的真实合成路线。无法匹配的步骤降级为 GENERIC_DIRECT_ATTACHMENT。标签噪声可能影响 ReactionHead 学习。 |
| A3 | 9 种负样本类型是否覆盖真实失败模式 | Bio | **3** | 3个月 | 负样本覆盖了化学错误（价态、反应不可行）、几何错误（碰撞、张力）和药物化学错误（PAINS、属性退化）。但未覆盖选择性差、代谢不稳定等临床失败模式。可通过后续扩展 negative_reason head 增加类型。 |
| A4 | SE(3) 等变编码器能捕获关键几何信息 | Bio | **2** | 6个月 | SE(3) 等变网络在蛋白质结构预测（AlphaFold2）和分子生成（E3Bind）中已有成功先例。 |
| A5 | 生成的分子在湿实验室中确实有活性 | Bio | **5** | 18个月+ | 这是所有计算药物设计方法的终极假设。即使 Vina docking score 好，真实活性的概率仍然很低（典型 hit rate: 0.1-1%）。 |

#### Type B: 关于技术能力的假设

| # | 假设 | 类型 | 风险 | 验证时间 | 说明 |
|---|------|------|------|----------|------|
| B1 | 4,800 个 PDBbind complex 足以训练 20M 参数的口袋编码器 | Tech | **3** | 1个月 | 数据/参数比 ≈ 0.0002。AlphaFold2 用了 ~170k 结构。数据量偏少，有高过拟合风险。 |
| B2 | MedChemTrajectoryBuilder 的 scaffold-substituent 轨迹 + InteractionAttribution/ReactionTemplateAnnotator 标注是否足够训练 Planner | Tech | **4** | 2个月 | Stage 2 轨迹质量是整个项目成败的核心。Murcko scaffold 拆解比 BRICS 更符合药物化学实践，但轨迹质量仍取决于 ReactionTemplateAnnotator 和 ExitVectorExtractor 的准确性，未经大规模验证。Go/No-Go #1 将验证可标注性。 |
| B3 | SwiGLU Transformer Decoder 能学习 12 种化学操作的决策 | Tech | **3** | 3个月 | 自回归生成在分子 SMILES 上已被证明可行（ChemGPT, MolGPT），但碎片级生成的文献较少。 |
| B4 | DDPM 从粗坐标精修到 <2Å RMSD | Tech | **3** | 4个月 | TargetDiff 报告了类似精度，但依赖于其特定的条件架构。MoLego 的 DenoiseBlock 有所不同。 |
| B5 | Stage 2/3 的冻结接口不会导致信息瓶颈 | Tech | **3** | 3个月 | WM 输出的 node_features (512 维) 是 Planner 唯一的口袋信息来源。如果此向量信息不足，Planner 无法弥补。 |
| B6 | 44GB 显存足以跑 Joint Finetune | Tech | **2** | 1周 | 可通过 gradient accumulation 缓解，非致命问题。 |
| B7 | VAE 不会出现 posterior collapse | Tech | **3** | 2个月 | β-VAE 在分子生成中有 collapse 的先例（JT-VAE 需要 free bits）。KL annealing 降低风险但不消除。 |

#### 风险概况

```
Total Assumptions: 12
High Risk (4-5):   2 个 (A2, B2) [A3 已从 4 降至 3]
Late High Risk (>18mo): 1 个 (A5: 湿实验室验证)
Critical Path:     B2 → B3 → B5 → A5
Overall Assessment: 🟡 YELLOW → 🟢 GREEN (Go/No-Go 已纳入执行计划)
```

**红旗标记（已缓解）:**
1. ~~"驼鸟模式"风险~~: 已在 Week 0 加入 3 个并行 Go/No-Go 实验，Phase 0 前即验证关键假设
2. **依赖链**: B2 → B3 → B5 仍是 3 级链，但 B2 已在 Week 0 测试（MedChemTrajectory 可标注性验证）
3. ~~单一成功路径~~: 已使用 scaffold-based 替代 BRICS（M-6 已应用），Murcko scaffold 比 BRICS 更符合药物化学实践

### 11.3 Go/No-Go 实验设计

按照 Skill 2 Phase 6 的要求，为 Top 3 高风险假设设计关键实验：

#### Go/No-Go #1: MedChem Trajectory 可标注性（B2 风险 4，最先测试）

| 项目 | 内容 |
|------|------|
| **问题** | MedChemTrajectoryBuilder 生成的轨迹是否可以被标注为有意义的层次化决策序列？ |
| **实验** | 取 100 个 PDBbind complex → 提取 Murcko scaffold + substituent steps → 对每一步标注 intent_label、reaction_label、exit_vector_label → 人工检查 20 条轨迹 |
| **成功标准** | ① ≥75% substituent steps 可以分配明确 interaction intent ② ≥60% substituent steps 可以分配明确 reaction-like transformation ③ ≥80% exit vectors 合法 ④ ≤10% steps 属于 LOW_CONFIDENCE / GENERIC_ATTACHMENT ⑤ 人工检查中 ≥70% 轨迹被判断为药物化学合理 |
| **失败响应** | intent 标注失败 → 增强 InteractionAttribution 规则; reaction 标注失败 → 降级为 generic attachment + synthetic feasibility mask; exit vector 失败 → 修正 scaffold decomposition / atom mapping |
| **时间** | 1 周 |
| **资源** | 1 名计算化学研究生 + RDKit |

#### Go/No-Go #2: S1 数据量与泛化（风险 3，2 周内测试）

| 项目 | 内容 |
|------|------|
| **问题** | 仅用 S1 的核心损失（hotspot CE + intensity MSE），在不同数据划分下训练 10 epoch，泛化表现如何？ |
| **实验** | 用 PDBbindDataset 分别在三种 split 下训练 10 epoch，记录 train/val loss 和各项指标 |
| **成功标准** | ① Random split: val_loss 持续下降（代码 debug 通过）② Protein split: hotspot macro-F1 不低于 random split 过多（无严重 target leakage）③ Scaffold split: ligand-distance Spearman 保持正相关（无 scaffold memorization） |
| **失败响应** | Random split 失败 → 增加数据/降低参数; Protein split 失败 → 需要更多独立靶标数据; Scaffold split 失败 → 模型可能在记 scaffold 而非学交互 |
| **时间** | 1-2 天（三组小规模训练） |
| **资源** | 1 块 GPU |

> **关键**: Random split 仅用于代码调试，不用于论文主结果。所有报告的模型性能必须基于 protein-level 和 scaffold-level splits。否则容易被审稿人质疑 scaffold memorization 或 target leakage。

#### Go/No-Go #3: 随机权重 + Action Mask 合法性（风险 4，与 #1 并行）

| 项目 | 内容 |
|------|------|
| **问题** | 未训练的 Planner（随机权重）在 hard action mask 约束下，生成的分子是否化学合法？Mask 本身是否正确？ |
| **实验** | 用未训练的 Planner（随机权重）+ 完整 action mask，对 10 个口袋各生成 100 个分子，统计 validity + mask violation + 化学错误类型 |
| **成功标准** | ① Validity >70% ② Sanitization success >70% ③ Valence error <5% ④ Aromaticity error <5% ⑤ Reaction-mask violation = 0% |
| **失败响应** | 如果随机权重在 mask 下仍大量非法 → vocabulary / action mask / attachment mapping 有 bug，必须先修代码再训练。不应该用训练来"修复"代码 bug |
| **时间** | 半天 |
| **资源** | 1 块 GPU + RDKit |

### 11.4 药物科学家视角的修改建议

以下建议来自计算药物化学家的实践视角：

#### 修改 #1: 热点标签从 4 类扩展到 7 类

**问题**: 4 类（none/donor/acceptor/hydrophobic）不足以描述真实的蛋白-配体相互作用。药物化学家关心的是：
- 盐桥（ionic）: ASP/GLU 的羧基与配体的胺基
- π-π 堆积: PHE/TRY/TYR 的芳香环与配体芳香环
- 阳离子-π: LYS/ARG 与配体芳香环
- 卤键: 配体卤素与蛋白 backbone C=O

**修改**: 将 hotspot_labels 从 4 类扩展到 7 类: `[none, hbond_donor, hbond_acceptor, hydrophobic, ionic, pi_stacking, cation_pi]`。同时更新 `hotspot_proj` 的输出维度从 4 到 7。

**影响**: `SE3PocketEncoder.hotspot_proj` 和 `InteractionWorldModel` 的输出维度需修改。损失函数的 `view(-1, 4)` 需改为 `view(-1, 7)`。

#### 修改 #2: ~~Stage 2 数据策略重构~~ （已应用 ✅）

**原问题**: BRICS pseudo-trajectory 是"分析性分解"，不代表正向合成。

**已应用**: 已用 **scaffold + 逐步修饰** 策略（Murcko scaffold + SubstituentDecomposer + InteractionAttribution + ReactionTemplateAnnotator）替代 BRICS 轨迹。详见 Section 2.3 Stage 2 数据管线。

#### 修改 #3: Stage 1 增加口袋-配体距离预测辅助任务

**问题**: 当前 S1 的 hotspot 任务只看口袋内部，不直接涉及配体位置。但 WM 的最终目的是为 Planner 提供"在哪里放什么"的信息。

**修改**: 增加一个辅助损失：
```
L_aux = 0.2 × MSE(predicted_ligand_distance, true_ligand_distance)
```
- `predicted_ligand_distance`: WM 预测每个口袋原子到配体质心的距离
- `true_ligand_distance`: 真实距离（PDBbind 数据中可计算）

**理由**: 这个辅助任务迫使 WM 学习"口袋哪些区域被配体占据"，这比单纯的 hotspot 分类更直接有用。类似 AlphaFold2 的 LDDT 辅助损失。

#### 修改 #4: 评估指标增加药物化学标准指标

**问题**: 当前评估只看 validity/uniqueness/novelty，但药物化学家更关心：
- **Lipinski Rule of 5**: MW<500, LogP<5, HBD≤5, HBA≤10
- **PAINS filter**: 排除 Pan-Assay Interference Compounds
- **Brenk filter**: 排除已知毒性/反应性基团
- **LogP 分布**: 生成分子的 LogP 应集中在 1-3（口服药物最佳区间）
- **Fsp3**: sp3 碳比例（>0.4 更可能成为临床候选物）

**修改**: 在评估指标中增加：
```
drug_likeness = fraction_passing_Lipinski + penalty_for_PAINS + fsp3_bonus
```

#### 修改 #5: Joint Finetune 数据应包含 S2/S3 样本

**问题**: 当前 Joint Finetune 只用 Stage 1 的数据（口袋原子+标签），但联合训练的目的是让三层端到端协调。只用 S1 数据训练 S1 损失，S2/S3 分支的参数只被 S1 损失的梯度间接更新，效果有限。

**修改**: Joint Finetune 使用一个混合 DataLoader，每个 batch 包含：
- 50% S1 样本（口袋编码训练）
- 30% S2 样本（规划器训练）
- 20% S3 样本（精修器训练）

#### 修改 #6: 增加生成分子的"反向对接"验证

**问题**: 论文中需要证明生成的分子确实结合在目标口袋。仅靠 Vina docking 不够（Vina 可能给出假阳性 pose）。

**建议**: 在评估阶段增加：
1. **Vina pose clustering**: 对每个分子做 10 次 docking，聚类 pose，取最大簇
2. **Contact map comparison**: 比较生成分子的蛋白接触图与原始配体的接触图
3. **Interaction fingerprint (IFP)**: 计算 Tanimoto 相似度

### 11.5 逆向思考：如果这个项目失败了，还有什么价值？

按照 Skill 6 (Adversity Planning) 的"Ensemble View"框架，MoLego 即使在主要目标上失败，也有以下"降级路径"：

```
核心主题: 用深度学习理解蛋白-配体相互作用并生成分子

路径 1 (原始计划): 完整 MoLego 系统 → ICML 论文
  成功条件: 所有 4 个阶段训练成功

路径 2 (S1 成功但 S2 失败): WM 作为口袋编码器
  价值: 可用于 pocket similarity search、binding site prediction
  发表: 化学信息学杂志（J Chem Inf Model）
  风险: 低（AlphaFold2 的 pocket embedding 已有先例）

路径 3 (S2 成功但质量低): 分析 planner 的错误模式
  价值: 揭示 fragment-based 生成的系统性缺陷
  发表: 机器学习 workshop paper
  风险: 低

路径 4 (全部失败但数据管线有用): 开源数据处理工具
  价值: PDBbind/CrossDocked 处理 + BRICS trajectory 生成管线
  发表: 软件论文（J Chem Inf Model Software）
  风险: 极低

路径 5 (学到"什么不该做"): 否定性结果
  价值: 告诉社区"碎片级 AR 生成 + SE(3) pocket encoder 在 X 数据量下不 work"
  发表: workshop / 预印本
  风险: 极低
```

**关键洞察: 无论主目标是否成功，MoLego 都不会完全白做。但如果只追求路径 1 而忽略其他路径的价值，投入产出比可能不合理。**

### 11.6 与现有方法的对比分析

| 方法 | 口袋编码 | 分子生成 | 3D 精修 | 数据需求 | 已验证 |
|------|----------|----------|---------|----------|--------|
| **MoLego v2** | SE(3) equivariant | Hierarchical Intent→Reaction→Fragment→ExitVector + Hard Mask + VAE | DDPM | ~24k complexes | 未验证 |
| TargetDiff (2023) | EGNN | Diffusion (3D) | 内置 | ~4k (CrossDocked) | Vina -7.2 |
| Pocket2Mol (2022) | GVP | Autoregressive (3D) | 无 | ~100k (CrossDocked) | Vina -6.5 |
| DecompDiff (2023) | EGNN | 逐步扩散 | 内置 | ~4k | Vina -7.8 |
| DiffSBDD (2023) | EGNN | Diffusion (3D) | 内置 | ~4k | Vina -7.1 |
| REINVENT (2017) | 无 | SMILES RNN | 无 | 强化学习 | 已用于工业 |

**科学家视角的关键问题:**
- MoLego 的三层架构比 TargetDiff/DecompDiff 的单模型更复杂，但复杂性是否带来性能增益？
- 论文中需要 ablation 证明每一层的贡献（plan.md 的 E-2 已设计了消融实验）
- 如果 MoLego 不能在 Vina affinity 上超越 DecompDiff (-7.8 kcal/mol)，论文的卖点是什么？

### 11.7 审查结论与修改清单

#### 总体评估

| 维度 | 评分 | 说明 |
|------|------|------|
| 科学创新性 | **High** | SE(3) pocket encoder + interaction-driven reaction-constrained fragment planning + DDPM 的组合是新的，三层解耦训练是亮点。Stage 2 的层次化决策框架（意图→反应→碎片→出口向量）和 hard masking 机制是核心创新 |
| 技术可行性 | **Medium** | 关键风险在 S2 数据质量（B2=4）和数据量（B1=3），有可测试的 Go/No-Go 实验 |
| 影响力潜力 | **Medium** | 需要证明优于 DecompDiff，否则只是又一个 SBDD 方法 |
| 风险分布 | **🟡 Yellow** | 2 个高风险假设 (A2, B2)，均可在 3 个月内通过 Go/No-Go 验证 |
| 投入产出比 | **Medium** | ~37h 训练 + 数月实验 vs. 不确定的论文结果 |

#### 已完成修改（v2→v2.3，全部已应用）

| 编号 | 修改 | 状态 |
|------|------|------|
| M-1 | 热点标签扩展到 7 类 (none/donor/acceptor/hydrophobic/ionic/pi_stacking/cation_pi) | ✅ 已完成 |
| M-2 | S2 升级为 scaffold-based + hierarchical planner (12 intent + 11 reaction + 7 heads) | ✅ 已完成 |
| M-3 | reaction labels 明确为 reaction-like labels，非真实合成路线 | ✅ 已完成 |
| M-4 | intent 命名改为 SATISFY_PROTEIN_*（基于蛋白原子角色） | ✅ 已完成 |
| M-5 | hard mask 与 mask_violation_penalty 分离计算 (pre-mask penalty + masked CE) | ✅ 已完成 |
| M-6 | S3 条件式精修 (t_refine=100) + 坐标中心化 | ✅ 已完成 |
| M-7 | S1 增加口袋-配体距离辅助损失 | ✅ 已完成 |
| M-8 | Joint Finetune 拆分为 A(接口) + B(全模型) + 混合 batch | ✅ 已完成 |
| M-9 | 评估体系重组为三层 (30+ 指标) + Planner 专项 9 指标 | ✅ 已完成 |
| M-10 | Stage 2C 评分归一化 + policy-gradient ranking loss + surrogate score | ✅ 已完成 |
| M-11 | Stage 2 early stopping 改为 composite val_planner_score | ✅ 已完成 |
| M-12 | 风险矩阵更新 (A2/A3/B2 重新评估) | ✅ 已完成 |

#### 剩余训练前必做（代码实现 + 验证）

| 编号 | 任务 | 优先级 |
|------|------|--------|
| R-1 | Go/No-Go #1: MedChem trajectory 可标注性 (≥75% intent, ≥60% reaction, ≥80% exit vector) | **P0** |
| R-2 | Go/No-Go #2: S1 三级 split 泛化测试 | **P0** |
| R-3 | Go/No-Go #3: 随机权重 + action mask 生成合法性 (validity >70%, mask violation 0%) | **P0** |
| R-4 | D-1~D-10 代码实现 (P0 任务) | **P0** |
| R-5 | Stage2DatasetV2 字段完整性验证 | P1 |
| R-6 | ActionMaskEngine 单元测试 | P1 |
| R-7 | Stage3DatasetV2 三源输入验证 | P1 |

#### 建议的执行顺序

```
Week 0: Data and Trajectory Go/No-Go
  ├── 1. PDBbindDataset v2 字段完整性
  ├── 2. protein/scaffold split 可用性
  ├── 3. MedChemTrajectoryBuilder 可标注性 (≥75% intent, ≥60% reaction, ≥80% exit vector)
  ├── 4. action mask 下随机生成合法性 (validity >70%, mask violation 0%)
  └── 5. 人工检查 20 条 trajectory (≥70% 合理)

Week 0 末: Go/No-Go 决策点

Phase 1: Stage 1 — Ligand-Conditioned Interaction World Model (50 epochs)
Phase 2A: Planner Supervised Pretraining (10-15 epochs)
Phase 2B: Constraint-Aware Scheduled Sampling (10 epochs)
Phase 2C: Rollout Ranking Fine-Tuning (5 epochs)
Phase 3: Refiner Training — Crystal + RDKit + Planner coarse pose (20 epochs)
Phase 4: Interface-Only Joint Finetune (3 epochs)
Phase 5: Full Low-Lr Joint Finetune (2 epochs, 条件)
Phase 6: End-to-End and Ablation Evaluation
  ├── Layer 1 合法性 (7 指标)
  ├── Layer 2 药物化学 (14 指标)
  ├── Layer 3 结合质量 (9 指标)
  ├── Planner 专项 (9 指标)
  └── 消融实验 (6 组)
```
