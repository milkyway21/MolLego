# MoLego：交互驱动的几何分子世界模型 — 项目详细介绍

## 一、项目概述

### 1.1 项目背景与动机

基于结构的药物设计（Structure-Based Drug Design, SBDD）是现代计算药物学的核心范式。其基本思路是：已知靶标蛋白的三维结构（通常通过X射线晶体学或冷冻电镜获得），设计能够与蛋白结合口袋（binding pocket）特异性结合的小分子配体。传统方法依赖于分子对接（如AutoDock Vina）进行虚拟筛选，从已有化合物库中挑选候选分子。然而，这种方法受限于化学空间的覆盖率——已知化合物的数量（约10^8个可购买分子）相对于理论上可合成的小分子空间（约10^60）只是沧海一粟。

近年来，基于深度学习的分子生成方法（如DiffSBDD、TargetDiff、Pocket2Mol等）开辟了新的范式：直接从蛋白口袋的三维结构出发，"从头"（de novo）生成配体分子。这些方法通常采用等变图神经网络（Equivariant GNN）编码口袋，再通过自回归（Autoregressive）或扩散模型（Diffusion Model）生成配体的原子类型和三维坐标。

**MoLego（Molecular Lego）** 在此基础上提出了一个更根本的视角转换：**不是在口袋中"生成分子"，而是在相互作用场（interaction field）中逐步"完成"结合状态（binding state）的物理需求**。分子是相互作用场需求满足后的物理载体——这一理念类似于乐高积木：每一块积木（碎片/fragment）必须精确地填补口袋中某个未满足的相互作用需求。

### 1.2 核心创新点

MoLego 的核心创新可以概括为三点：

1. **相互作用场驱动的生成范式**：不是先生成分子再评估结合力，而是先感知口袋的相互作用场需求，再按需"组装"分子。模型首先学习"口袋需要什么样的相互作用"，然后每一步生成都是在填补某个具体的相互作用缺口。

2. **三层解耦架构**：将"感知-规划-构建"三个阶段完全解耦，每一层可以独立训练和迭代，避免端到端训练中的梯度消失和模态坍塌问题。

3. **AR + Diffusion 混合生成**：自回归（AR）负责离散的化学决策（选择哪种操作、添加哪个碎片），扩散模型（Diffusion）负责连续的三维几何精修。这种分工符合化学直觉：分子的拓扑结构是离散的（有键/无键、几价键），但原子坐标是连续的。

### 1.3 系统规模

MoLego 当前实现包含 51 个 Python 模块，约 11,863 行代码，总计约 77.49M（7749万）可训练参数。项目使用 PyTorch 作为主框架，配合 PyTorch Geometric（图神经网络）、RDKit（化学信息学）、Hydra（配置管理）、WandB（实验追踪）等工具链。

---

## 二、系统架构详解

MoLego 采用三层解耦架构，每层独立承担特定职责：

```
┌─────────────────────────────────────────────────────────┐
│                 第一层：Interaction World Model           │
│  SE(3) Pocket Encoder → Interaction Field Analyzer →     │
│  Multi-Hotspot Exploration Engine                        │
│  参数量：~21.94M                                         │
├─────────────────────────────────────────────────────────┤
│                 第二层：Molecular Planner                 │
│  SwiGLU Transformer Decoder (AR) → Chemical Action       │
│  System → Fragment Vocabulary → Graph Encoder            │
│  参数量：~44.52M                                         │
├─────────────────────────────────────────────────────────┤
│                 第三层：Geometric Constructor             │
│  Constraint Engine (8 validators) → Diffusion Refiner →  │
│  Molecular Validation System                             │
│  参数量：~7.97M                                          │
├─────────────────────────────────────────────────────────┤
│                 支撑模块                                  │
│  Tree Search (Beam + MCTS) → Scoring System →            │
│  Surrogate Affinity Predictor → VinaDock Engine          │
│  参数量：~3.06M                                          │
└─────────────────────────────────────────────────────────┘
```

---

## 三、核心数据结构

### 3.1 MolecularState — 统一状态对象

`MolecularState`（定义于 `molego/core/molecular_state.py`，466行）是 MoLego 系统的中枢数据结构。它是一个 Python dataclass，贯穿系统的每一个模块——世界模型产生它、规划器修改它、构造器精修它、搜索引擎克隆它、评分系统读取它、对接引擎使用它。

**核心字段分类：**

- **分子语言序列**：`fragment_smiles`（每个碎片的SMILES字符串列表）、`chemical_action_sequence`（每步的化学操作名称列表）、`fragment_tokens`（FragmentToken对象列表）
- **原子级分子图**：`molecular_graph`（MolecularGraph实例，支持环融合操作）
- **SE(3)几何**：`atom_positions`（N×3张量，原子坐标）、`atom_types`（N维张量，原子序数）、`bond_matrix`（N×N张量，键级矩阵）
- **口袋信息**：`pocket_embedding`（SE(3)口袋嵌入）、`pocket_atoms`（口袋原子坐标）、`pocket_types`（口袋原子类型）
- **热点信息**：`active_hotspot_idx`（当前活跃热点索引）、`hotspot_assignments`（热点分配列表）
- **能量与评分**：`conformational_energy`（构象能）、`strain_energy`（应变能）、`interaction_completion_score`（交互完成度评分）、`predicted_affinity`（预测亲和力）、`qed`（药物相似性）、`sa_score`（合成可及性）
- **约束状态**：`is_valid`（是否通过化学校验）、`constraint_violations`（违反约束列表）
- **生成历史**：`step_count`（生成步数）、`generation_history`（每步历史记录列表）

**关键方法详解：**

`add_bond(atom_idx_1, atom_idx_2, bond_order)` 在 `bond_matrix` 的对称位置设置键级值。如果原子索引超出范围则返回 False。此方法被碎片追加和环融合操作调用。

`get_bonds()` 遍历 `bond_matrix` 的上三角，提取所有键级大于零的 (i, j, order) 三元组。返回值被约束引擎和 RDKit 转换函数使用。

`append_fragment(fragment_positions, fragment_atom_types, fragment_bonds, attachment_bond)` 是碎片追加的核心方法。它首先记录现有原子数 `existing_n`，然后将新碎片的坐标和原子类型拼接到状态末尾，接着将 `bond_matrix` 扩展为 (existing_n + new_n) 的方阵，最后将碎片内键（偏移 existing_n）和连接键写入新矩阵。

`to_smiles()` 优先使用 `molecular_graph.to_smiles()` 生成SMILES（图级表示能正确处理环融合），回退到 RDKit 的 `CombineMols` 将碎片SMILES逐个合并。后者是简化方案——只做物理拼接而非化学键连接。

`to_rdkit_mol(embed_conformer)` 优先从 `molecular_graph` 转换（保留正确的环信息和键拓扑），回退到 SMILES 重建。如果 `embed_conformer=True`，使用 ETKDGv3 算法生成三维构象并用 MMFF 力场优化 200 步。如果有 `atom_positions`，则用其替换 RDKit 生成的构象。

`init_molecular_graph()` 延迟初始化 MolecularGraph：从现有的 `atom_positions`、`atom_types` 和 `bond_matrix` 构建图结构。这是环融合操作的前提——只有 MolecularGraph 才能追踪环系统和融合关系。

`fuse_ring(target_ring_idx, new_ring_name, shared_edge, fusion_type)` 执行环融合操作。它创建 `RingFusionEngine` 实例，调用 `plan_fusion` 生成融合计划，再调用 `execute_fusion` 执行。执行成功后，通过 `_sync_from_graph()` 将图结构的变化同步回 `atom_positions`、`atom_types` 和 `bond_matrix`，确保下游模块（约束引擎、扩散精修器）看到的数据一致。

`compute_composite_score()` 计算加权综合评分，权重默认为：interaction（0.35）、coverage（0.15）、hbond_diversity（0.10）、qed（0.10）、sa（0.05）、diversity（0.10）、energy_penalty（0.15）。如果 `is_valid=False`，直接返回 -1e9（极大负值），确保无效分子被排到最后。

### 3.2 FragmentToken — 分子语言词汇

`FragmentToken`（定义于 `molego/core/fragment_token.py`）是分子语言的基本词汇单元。每个 token 代表一个可独立添加到分子上的化学碎片。

**核心字段：**

- `token_id`：唯一标识符
- `name`：人类可读名称（如 "benzene", "amide", "-OH"）
- `smiles`：SMILES 表达式
- `atom_topology`：原子类型列表（原子序数）
- `bond_topology`：邻接矩阵（键级）
- `conformer_coords`：三维构象坐标 (K, 3)
- `attachment_points`：可连接的原子在碎片内的索引
- `attachment_bond_types`：连接点对应的键类型
- `pharmacophore`：药效团属性字典（donor, acceptor, hydrophobic, aromatic, ionic）
- `hybridization`：每个原子的杂化类型
- `h_bond_type`：氢键类型（"donor", "acceptor", "both", "none"）
- `chemical_action_type`：对应的 ChemicalAction 枚举值

`generate_3d_conformer()` 方法使用 RDKit 从 SMILES 生成完整三维信息：通过 `AllChem.EmbedMolecule`（ETKDGv3算法）生成初始构象，`MMFFOptimizeMolecule` 优化 200 步，然后提取重原子的坐标、原子类型、键拓扑、杂化态、价态约束和连接点信息。

`get_bond_length_for_attachment(attachment_idx, target_atom_type, bond_order)` 通过查表返回预期键长。表中包含 20 种常见键组合的典型键长值（如 C-C 单键 1.54Å、C=C 双键 1.34Å、C≡C 三键 1.20Å、C-N 单键 1.47Å、C=O 双键 1.23Å 等）。

### 3.3 ChemicalAction — 化学操作枚举

`ChemicalAction` 定义了 14 种化学操作类型，是自回归规划器在每一步预测的目标：

| 操作 | 含义 | 典型碎片 |
|------|------|----------|
| ADD_DONOR | 添加氢键供体 | -OH, -NH2, -NH- |
| ADD_ACCEPTOR | 添加氢键受体 | C=O, 吡啶N, 醚O |
| EXTEND_LINKER | 延伸连接基 | -CH2CH2-, 酰胺, 磺酰胺 |
| CLOSE_RING | 闭合成环 | 环戊烷, 环己烷, 哌啶 |
| ADD_AROMATIC | 添加芳香环 | 苯, 吡啶, 噻吩, 呋喃 |
| FORM_AMIDE | 形成酰胺键 | -CONH- |
| ADD_HYDROPHOBIC | 添加疏水基团 | 甲基, 异丙基, 叔丁基 |
| BRANCH | 分支连接 | 分支点 |
| REPLACE_ATOM | 原子替换 | N替换C, O替换C |
| ADD_PI_STACKING | 添加π堆积环 | 苯, 萘, 吡啶 |
| ADD_IONIC | 添加离子基团 | 羧酸根, 胍基 |
| FUSE_RING | 稠环融合 | 苯+苯→萘 |
| SPIRO_CONNECT | 螺环连接 | 环己烷+环戊烷→螺环 |
| TERMINATE | 终止生成 | — |

### 3.4 MolecularGraph — 原子级分子图

`MolecularGraph`（定义于 `molego/core/molecular_graph.py`，571行）是传统碎片 SMILES 列表的升级替代。它维护完整的原子-键图结构，支持环系统追踪和融合操作。

**原子和键的表示：**

`Atom` dataclass 包含：`idx`（全局索引）、`atomic_num`（原子序数）、`formal_charge`（形式电荷）、`hybridization`（杂化态）、`is_aromatic`（是否芳香）、`degree`（连接度，动态更新）、`ring_membership`（所属环系统索引列表）、`position`（三维坐标）。

`Bond` dataclass 包含：`begin`/`end`（两个端点原子索引）、`bond_order`（键级：1=单键，2=双键，3=三键，4=芳香键）、`is_aromatic`（是否芳香键）、`in_ring`（是否在环内）、`ring_indices`（所属环系统索引列表）。

**环系统追踪：**

`RingSystem` dataclass 表示一个环系统：`atom_indices`（构成环的原子索引）、`is_aromatic`（是否芳香环）、`ring_size`（环大小）、`fused_neighbors`（与之稠合的其他环索引）、`shared_atoms`（每个邻居环的共享原子列表）、`spiro_atom`（螺环共享原子）。

`detect_rings()` 方法将分子图转换为 RDKit Mol 对象，调用 `GetRingInfo().AtomRings()` 获取环信息，然后为每个环创建 `RingSystem`。它遍历每个环的原子，标记原子的 `ring_membership`，检查环的芳香性（所有原子都芳香则环为芳香环），并标记环内键。最后调用 `_detect_fusion()` 检测环间关系：两个环共享>=2个原子则为稠环，共享1个原子则为螺环。

**增量子图构建：**

`add_fragment(atom_nums, positions, internal_bonds, aromatic_atoms)` 方法将一个完整碎片添加到图中。它先添加所有原子并建立局部到全局的索引映射，然后添加碎片内键。返回映射字典供调用者引用。

`fuse_ring(existing_ring_idx, new_ring_atoms, shared_edge, aromatic)` 执行稠环融合：在已有环的共享边上融合新环。共享边的两个原子来自已有环，新环只需提供非共享原子。新环内所有键使用芳香键（order=4）或单键。执行后更新两个环系统的 `fused_neighbors` 和 `shared_atoms`。

`add_spiro_ring(existing_ring_idx, new_ring_atoms)` 执行螺环融合：新环与已有环共享一个原子。新环的键形成闭环后，两个环仅在共享原子处相连。

**格式转换：**

`to_rdkit_mol()` 使用 `Chem.RWMol` 动态构建 RDKit 分子对象，添加原子和键后调用 `Chem.SanitizeMol` 校验。`to_smiles()` 将 RDKit Mol 转为 SMILES 字符串。`to_edge_index()` 将键列表转为 PyG（PyTorch Geometric）的 `(2, E)` edge_index 格式，每条边携带 `(bond_order, is_aromatic, in_ring)` 三元组属性。`get_node_features()` 返回每个原子的 7 维特征字典（atomic_num, degree, formal_charge, hybridization, is_aromatic, num_rings, is_in_ring），供 GNN 编码器使用。

### 3.5 RingFusionEngine — 环融合引擎

`RingFusionEngine`（定义于 `molego/core/ring_fusion.py`，365行）负责规划和执行环融合操作。

**环模板库：** `RING_TEMPLATES` 字典包含 20 种常见环模板，分为芳香环（苯、吡啶、嘧啶、咪唑、噻吩、呋喃、吡咯、三唑等）和非芳香环（环丙烷、环丁烷、环戊烷、环己烷、哌啶、哌嗪、吗啉、吡咯烷等）。每个模板定义了原子类型列表和默认芳香性。

**融合规划：** `plan_fusion(graph, target_ring_idx, new_ring_name, fusion_type, shared_edge_idx)` 方法验证输入（环模板存在、目标环有效），自动生成共享边（如果未指定），构建 `FusionPlan` 对象。对于稠环（ORTHO），默认选择目标环的第一条边作为共享边；对于螺环（SPIRO），默认选择目标环的第一个原子作为共享原子。

**融合执行：** `execute_fusion(graph, plan)` 根据融合类型分发到具体方法：

- `_execute_ortho_fusion`：添加非共享原子，在新环原子间和与共享原子间建立键，注册新 RingSystem，更新两个环的融合关系。
- `_execute_spiro_fusion`：添加新环原子，形成从共享原子出发再回到共享原子的闭环。
- `_execute_bridged_fusion`：桥环融合，共享两个不相邻的原子。

**融合验证：** `validate_fusion(graph, new_ring_idx)` 检查三项：环大小>=3、每个原子的价态不超过最大允许值（C=4, N=3, O=2, S=6）、芳香环的连续性（相邻原子间必须有芳香键）。

实验验证：苯 + 苯 → 萘（SMILES: `c1ccc2ccccc2c1`），苯 + 吡啶 → 唑类杂环融合物（SMILES: `c1ccc2ncccc2c1`），环己烷 + 环戊烷 → 螺[4.5]化合物（SMILES: `C1CCC2(CC1)CCCCC2`）。

---

## 四、第一层：Interaction World Model（相互作用世界模型）

### 4.1 SE3PocketEncoder — SE(3) 等变口袋编码器

`SE3PocketEncoder`（定义于 `molego/world_model/pocket_encoder.py`，255行，~20.47M参数）是世界模型的主干网络。它将蛋白结合口袋的原子数据编码为全局嵌入和逐节点特征，同时保持 SE(3) 等变性。

**SE(3) 等变性的含义：** 如果将输入坐标整体旋转或平移，输出的标量特征（如口袋嵌入）不变（invariant），而输出的坐标更新遵循相同的旋转（equivariant）。这对于分子系统至关重要——蛋白口袋的旋转不应该改变模型对其相互作用场的判断。

**RotationInvariantAttentionBlock（旋转不变注意力块）：**

这是编码器的基本构建单元，采用双流架构：

1. **标量流（Scalar Stream）**：标准的多头自注意力机制，但注意力权重通过成对距离的高斯展开（Gaussian Smearing）进行调节。高斯展开将标量距离 d 映射到 `num_gaussians` 维向量（默认 64 维），使用 `exp(-0.5 * ((d - μ_k) / σ)^2)` 计算每个高斯核的激活值。这种设计保证标量特征在全局旋转和平移下不变——距离本身是旋转不变量。

2. **方向流（Direction Stream）**：计算每对原子间的单位方向向量 `d_ij = (r_j - r_i) / ||r_j - r_i||`，用注意力权重加权求和得到坐标更新量。这种设计保证坐标更新是 SE(3) 等变的——输入坐标旋转 θ，方向向量也旋转 θ，因此输出坐标的旋转角度一致。

每个块还包含 Pre-Norm LayerNorm、FFN（GELU激活）和残差连接。

**SE3PocketEncoder.forward()：**

输入：`atom_types (B, N)` 原子类型索引，`coords (B, N, 3)` 坐标，`features (B, N, 6)` 额外特征（电荷、疏水性、氢键供体、氢键受体等），`mask (B, N)` 填充掩码。

首先通过 `atom_embedding`（Embedding层，100类→512维）和 `feature_mlp`（Linear(6→512)→GELU→Linear(512→512)）得到初始节点特征。然后经过 8 层 `RotationInvariantAttentionBlock`，每层同时更新节点特征和坐标。

最终输出包含五个分量：
- `pocket_embedding (B, H)`：全局口袋嵌入，通过对节点特征求均值得到，再经 `pocket_proj` 投影。
- `interaction_field (B, N, H)`：逐节点交互场特征，经 `field_proj` 投影。
- `hotspot_scores (B, N, 4)`：每个原子的热点得分（4分类：无、供体/受体、疏水、π堆积），经 `hotspot_proj` 投影。
- `coords (B, N, 3)`：等变更新后的坐标。
- `node_features (B, N, H)`：最终的逐节点原始特征。

### 4.2 InteractionFieldAnalyzer — 相互作用场分析器

`InteractionFieldAnalyzer`（定义于 `molego/world_model/interaction_analyzer.py`，144行）将编码器输出的原始节点特征解析为更结构化的相互作用信息。

**四个预测头：**

1. **强度头（intensity_head）**：`Linear(H, H/2) → GELU → Linear(H/2, 1) → Sigmoid`。输出每个原子的交互强度标量值 [0,1]。强度越高表示该位置的相互作用需求越强烈。

2. **类型头（type_head）**：`Linear(H, H/2) → GELU → Linear(H/2, 7)`。输出 7 种交互类型的分类 logits：氢键供体、氢键受体、疏水、π堆积、离子、卤键、金属配位。

3. **氢键头（hbond_head）**：`Linear(H, H/4) → GELU → Linear(H/4, 3)`。输出氢键三分类 logits：无、供体、受体。

4. **优先级头（priority_head）**：`Linear(H+7, H/2) → GELU → Linear(H/2, 1)`。输入拼接了节点特征和交互类型 logits，输出综合优先级分数。

`build_interaction_field()` 方法将模型输出转换为 `InteractionField` 数据结构，包含热点对象列表和各类交互计数（氢键数、疏水数、π堆积数、离子数）。

### 4.3 MultiHotspotExplorationEngine — 多热点并行探索引擎

`MultiHotspotExplorationEngine`（定义于 `molego/world_model/hotspot_engine.py`，147行）从口袋中识别 Top-N 最有潜力的交互热点。

**HotspotScorer** 使用三层 MLP（Linear→GELU→Dropout→Linear→GELU→Linear）为每个原子位置打分。

**FragmentMatcher** 将热点特征与碎片词汇库进行匹配。给定热点特征向量和碎片特征矩阵，输出每个热点-碎片对的兼容性分数。

**MultiHotspotExplorationEngine.forward()**：首先用 `HotspotScorer` 为所有原子打分，通过 `torch.topk` 选取前 `top_n` 个（默认 10），提取其特征和坐标。`cluster_proj`（Linear(H, H/4)）将热点嵌入降维，用于后续的碎片匹配和聚类。

`get_anchor_points()` 方法返回热点锚点列表，每个锚点包含：`hotspot_idx`、`score`、`position`（3D坐标）、`feature`（特征向量）、可选的 `matched_fragments`（如果提供碎片词汇特征）。

### 4.4 InteractionWorldModel — 统一入口

`InteractionWorldModel`（定义于 `molego/world_model/world_model.py`，113行）将三个子模块组合为统一的前向传播：

```
Input → SE3PocketEncoder → node_features, coords, pocket_embedding
                            ↓
              InteractionFieldAnalyzer → intensity, interaction_types, hbond, priority
                            ↓
          MultiHotspotExplorationEngine → top_hotspot_indices, features, coords, embeddings
                            ↓
                         合并输出 dict
```

`get_interaction_field()` 方法对单个样本运行完整前向传播后，构建结构化的 `InteractionField` 对象供下游使用。

---

## 五、第二层：Molecular Planner（分子规划器）

### 5.1 LanguageGuidedFragmentGenerator — 语言引导碎片自回归生成器

`LanguageGuidedFragmentGenerator`（定义于 `molego/planner/fragment_generator.py`，425行）是规划器的核心，采用 SwiGLU Transformer Decoder 进行自回归生成。

**SwiGLU 激活函数：** `SwiGLU(x_gate, x_up) = SiLU(x_gate) ⊙ x_up`。相比标准 ReLU 或 GELU，SwiGLU 在大语言模型中已被证实具有更好的性能（PaLM、LLaMA 等采用）。在 MoLego 中，`SwiGLUFeedForward` 实现为：`W_down(SiLU(W_gate(x)) ⊙ W_up(x))`，其中 SwiGLU FFN 维度取 `(2/3 * 4 * d_model)` 并对齐到 64 的倍数。

**SwiGLUTransformerDecoderLayer：**

采用 Pre-Norm 架构（先归一化再做注意力/FFN），包含三个子层：

1. **因果自注意力（Causal Self-Attention）**：标准多头注意力，使用上三角掩码（`torch.triu(..., diagonal=1)`）确保每个位置只能关注到之前的位置。实现方式：Q/K/V 线性投影 → reshape 为 (B, H, N, D) 的多头格式 → 计算注意力分数 `Q·K^T / √D` → softmax → dropout → 加权求和 → 输出投影。

2. **交叉注意力（Cross-Attention）**：查询来自解码器（分子增长序列），键和值来自世界模型的记忆（口袋编码输出）。这种设计使每一步生成都能"看到"口袋的完整信息。

3. **SwiGLU FFN**：如前所述。

为了兼容 `nn.TransformerDecoder`（PyTorch 内置），SwiGLUTransformerDecoderLayer 提供了兼容性垫片（`self_attn.batch_first = True`）和 `**kwargs` 接收器。

**条件投影：** `cond_proj = nn.Linear(3, hidden_dim)` 将三维条件向量（热点强度、当前构象能量、当前交互分数）投影到隐藏维度，加到序列嵌入上。

**子模块：**

- `ChemicalActionPredictor`：预测下一步化学操作。使用 Transformer 解码器层 + action_head。
- `FragmentSelector`：根据上下文、口袋嵌入和操作类型选择最佳碎片。输入拼接维度为 `hidden_dim * 2 + 64`。
- `AttachmentPredictor`：预测连接位点和键类型。
- `GeometryPredictor`：预测初始三维构象坐标（max_atoms×3 维）、扭转角和能量。
- `InteractionScorePredictor`：预测交互改善分数（Sigmoid 激活）。

**generate_step()（推理用单步生成）：**

输入：`memory`（口袋记忆张量）、`current_seq`（当前序列 token 列表）、`prev_action_id`（上一步操作ID）以及各种条件参数。

流程：
1. 将输入包装为 batch=1 的张量
2. 调用 `forward()` 得到所有预测头的输出
3. 对 fragment_logits 进行 Top-p/Top-k 采样（先排序，累积概率截断至 top_p=0.9，保留前 top_k=50 个，归一化后多项式采样）
4. 对 action_logits 取 argmax 得到化学操作 ID
5. 如果操作是 FUSE_RING 或 SPIRO_CONNECT，标记 ring_fusion_type
6. 返回包含 action_id、fragment_id、ring_fusion_type、fragment_prob、predicted_coords、predicted_conf_energy、predicted_strain_energy、interaction_improvement 的字典

### 5.2 ChemicalActionSystem — 化学操作系统

`ChemicalActionSystem`（定义于 `molego/planner/chemical_action.py`，131行）管理化学操作的预测、验证与执行。

**ACTION_TO_FRAGMENT_TYPES 映射** 将每种操作映射到兼容的碎片类型列表。例如 ADD_DONOR 映射到 ["hydroxyl", "amino", "amide_nh", "sulfonamide_nh"]，FUSE_RING 映射到 ["benzene", "pyridine", "pyrimidine", "imidazole", "thiophene", "furan", "pyrrole", "triazole"]。

`validate_action(action, current_smiles, available_attachment_points)` 验证操作可执行性：TERMINATE 始终合法；无连接点时仅允许 TERMINATE；CLOSE_RING 要求分子长度>=5。

### 5.3 FragmentVocabulary — 碎片词汇系统

`FragmentVocabulary`（定义于 `molego/planner/fragment_vocab.py`，107行）包装 `fragment_database.py` 中的碎片数据，提供按化学操作分类的查询接口。

### 5.4 FragmentDatabase — 碎片词汇库

`fragment_database.py`（1222行）是项目最大的单文件，包含 201 个碎片，分为 12 个类别：

1. **BRICS 标准碎片**（~25个）：基于 BRICS 断键规则的碎片，涵盖芳香环（苯、吡啶、嘧啶、吡嗪、噻吩、呋喃、吡咯、咪唑等）和非芳香环（环己烷、环戊烷、哌啶、哌嗪、吗啉等）。

2. **氢键供体碎片**（HBD）：羟基、伯胺、仲胺、酰胺NH等。

3. **氢键受体碎片**（HBA）：羰基、醚氧、吡啶氮、硝基等。

4. **疏水碎片**：甲基、乙基、异丙基、叔丁基、环己基。

5. **芳香环模块**：单环和简单杂环。

6. **极性基团**：羧基、磺酰胺、酰胺、酯、脲。

7. **药效团碎片**：空间功能模式。

8. **环系统/核心积木**：单环、稠环（萘、吲哚、喹啉、异喹啉、苯并噻唑、苯并咪唑等 23 种）、螺环/桥环（8种）。

9. **连接基团**：乙撑、丙撑、酰胺连接子、磺酰胺、醚、酯、脲、氨基甲酸酯、三唑等。

每个 `FragmentToken` 都配置了 `chemical_action_type`、`random_sampling_weight`、`interaction_matching_types` 和 `pharmacophore` 属性。

### 5.5 InteractionPlanningController — 交互规划控制器

`InteractionPlanningController`（定义于 `molego/planner/planner_controller.py`，118行）协调规划模块的交互完成度。它通过潜在空间编码当前交互完成状态，为碎片选择提供条件信号。

### 5.6 MolecularPlanner — 统一规划器入口

`MolecularPlanner`（定义于 `molego/planner/molecular_planner.py`，161行）将碎片生成器、化学操作系统、碎片词汇和规划控制器组合为统一接口。`forward()` 方法接受口袋记忆、序列 token、热点信息和条件参数，返回包含所有预测头输出的字典。

### 5.7 MolecularGraphEncoder — 分子图 GNN 编码器

`MolecularGraphEncoder`（定义于 `molego/planner/graph_encoder.py`，317行）是图神经网络编码器，将 MolecularGraph 编码为节点级和图级嵌入。

**架构：** SchNet-style 消息传递 + 注意力池化。

**AtomEmbedding** 将原子特征（原子类型、度数、电荷、杂化态、芳香性、环归属数）嵌入并投影为 hidden_dim 维向量。

**InteractionLayer** 实现 SchNet 的距离滤波消息传递：
1. 计算成对距离，通过 GaussianSmearing 编码
2. 距离特征经 MLP 投影为滤波权重
3. 应用余弦截断（cutoff=5.0Å）：`0.5 * (1 + cos(πd/cutoff))`
4. 消息 = 源节点特征 × 滤波权重 × 截断权重
5. 通过 scatter_add 聚合消息
6. 更新：`x_new = x + MLP(concat[x, aggregated])`

**AttentionPooling** 使用门控注意力进行图级池化：`gate = MLP(features)`，`weights = softmax(gate)`，`graph_emb = Σ(features * weights)`。

`encode_molecular_graph(mol_graph)` 是便捷方法，从 MolecularGraph 对象直接构建输入张量并执行前向传播，返回 node_embeddings (N, H) 和 graph_embedding (1, H)。

---

## 六、第三层：Geometric Constructor（几何构造器）

### 6.1 GeometryEnergyConstraintEngine — 几何能量约束引擎

`GeometryEnergyConstraintEngine`（定义于 `molego/constructor/constraint_engine.py`，761行，~7.97M参数中的主要可学习参数部分）是构造器的物理约束层，包含 8 个独立的校验器。

**ConstraintConfig 配置：** 包含所有约束阈值：键长范围（0.8-2.0Å）、键角范围（60-180°）、位阻阈值（1.5Å）、构象能上限（100 kcal/mol）、应变能上限（50 kcal/mol）、氢键几何（2.5-3.5Å, 120-180°）。

**8 个校验器：**

1. **ValenceChecker**：校验原子价态。定义了 `MAX_VALENCES` 字典（H=1, C=4, N=3, O=2, F/Cl/Br/I=1, P=5, S=6）。遍历每个原子，统计其参与的键级之和，超过最大价态则报错。

2. **BondLengthChecker**：校验键长。遍历所有键，计算两端原子的欧几里得距离，检查是否在 `[min_len, max_len]` 范围内。

3. **BondAngleChecker**：校验键角。接收角度三元组 `(a, center, b)`，计算向量夹角，检查是否在范围内。

4. **StericClashDetector**：检测位阻冲突。计算所有非键合原子对（跳过直接邻居 i+1）的距离，低于阈值则标记为冲突。

5. **BondGeometryValidator**：键几何校验。包含 `BOND_LENGTH_TABLE`（26项，覆盖 C-C、C-N、C-O、C-S、C-卤素、N-N、N-O、O-O 等在各种键级下的标准键长）。`validate_fragment_attachment()` 不仅校验，还会调整碎片坐标以达到理想键长。

6. **ConformationalEnergyEstimator**：构象能估计。使用谐振子模型计算键伸缩能 `0.5*k*(d-d0)²`，角弯曲能类似。应变能 = `max(0, conf_energy - 20.0)`。

7. **HBondAngleValidator**：氢键角度校验。检查供体-H...受体角度是否在 [120°, 180°] 之间。如果未提供 H 坐标，可以根据供体位置估算。

8. **AromaticityValidator**：芳香性校验。Hückel 4n+2 规则：有效 π 电子数 = {2, 6, 10, 14, 18}。

9. **RingValidityChecker**：环有效性校验。环大小必须在 [3, 12] 之间，桥环需>=5，螺环需>=3。

**validate() 方法：** 按顺序执行所有校验器，统计通过/总数，收集违规信息，计算构象能和应变能。

**mask_invalid_actions() 方法：** 如果当前状态无效，只允许 TERMINATE 操作（mask 所有其他 logits 为 -inf）；如果能量过高，将复杂度增加的操作权重降低 0.5。

可学习参数：`energy_threshold` 和 `strain_threshold` 作为 `nn.Parameter`，初始化为 config 值，允许训练过程中自适应调整约束宽松度。

### 6.2 DiffusionGeometricRefiner — 扩散几何精修器

`DiffusionGeometricRefiner`（定义于 `molego/constructor/diffusion_refiner.py`，416行）参考 TargetDiff 的最后 10 步采样策略，使用 DDPM（Denoising Diffusion Probabilistic Models）对自回归规划器生成的初始构象进行精修。

**时间步嵌入：** `SinusoidalPositionTimestepEmbedding` 使用标准 Vaswani 正弦编码，将时间步 t 映射为 256 维向量。

**噪声调度：** 线性 beta 调度，从 1e-4 到 0.02，共 1000 个时间步。计算累积 alpha 值 `ᾱ_t = Π(1-β_i)` 并注册为 buffer。

**DenoiseBlock（去噪块）：**

每个块包含：
- `time_mlp`：将时间嵌入投影到 hidden_dim
- `distance_bias_mlp`：AlphaFold2 风格的成对距离注意力偏置——将距离映射为每头一个标量偏置，加到注意力分数上
- `coord_mlp`：输入 `[coords, time_feat, node_feat]`（3 + 2*H 维），输出 3D 坐标更新
- `torsion_mlp`：同样输入，输出标量扭转角校正
- 标准 Q/K/V 投影 + 多头自注意力 + `out_proj`
- `pocket_gate`：Sigmoid 门控的交叉注意力，口袋特征向配体特征传播信息
- `ffn`：两层 FFN + GELU

前向传播流程：
1. 计算成对距离，生成注意力偏置
2. 通过门控交叉注意力注入口袋信息
3. 带距离偏置的自注意力
4. 坐标更新（如有约束掩码则缩放）
5. 返回更新后的特征、坐标和扭转校正

**DiffusionGeometricRefiner.forward()：**

- **训练模式**（`use_full_diffusion=True`）：随机采样时间步 t，执行前向扩散 `x_t = √ᾱ_t · x_0 + √(1-ᾱ_t) · ε`，预测噪声，计算 MSE 损失。

- **推理模式**（`use_full_diffusion=False`）：在 t=T-1 添加噪声，然后执行 `refine()` 仅用最后 10 步进行去噪。每步：预测噪声 → 估计 x0（clamp 到 [-10, 10]）→ 应用约束掩码 → DDPM 反向步。最后再做一次扭转角校正预测。

### 6.3 MolecularValidationSystem — 分子验证系统

`MolecularValidationSystem`（定义于 `molego/constructor/validator.py`，86行）是约束引擎的轻量封装。

`validate(state)` 方法从 MolecularState 提取坐标和原子类型（默认全碳），如果未提供键信息则通过 `_infer_bonds()` 从坐标推断。`_infer_bonds(coords, threshold=1.6)` 遍历所有原子对，距离在 (0.8, 1.6) Å 范围内的推断为单键。1.6Å 阈值比约束引擎的 2.0Å 默认最大键长更严格，以减少虚假键。

验证完成后直接更新 state 的 `is_valid`、`constraint_violations`、`conformational_energy` 和 `strain_energy`。

---

## 七、搜索与评分系统

### 7.1 TreeSearchEngine — 树搜索引擎

`TreeSearchEngine`（定义于 `molego/search/tree_search.py`，278行）提供两种搜索策略。

**Beam Search（束搜索）：**

`beam_search(initial_state, expand_fn, score_fn)` 迭代执行 max_depth（默认20）轮：
1. 对当前 beam 中的每个状态，调用 expand_fn 生成子状态
2. 对每个子状态调用 score_fn 评分
3. 排序并保留前 beam_width（默认10）个
4. step_count >= 3 的子状态加入候选集
5. 最终将 beam 中有效且有步数的状态也加入候选

当没有自定义 expand_fn 时，使用 `_default_expand()` 降级方案：从预定义的 7 类操作（add_donor, add_acceptor, extend_linker, add_aromatic, add_hydrophobic, branch, close_ring）中随机选 3 个，每类随机选一个碎片 SMILES，克隆状态并追加碎片。能量变化通过高斯随机扰动模拟，交互完成度根据操作类型递增不同幅度。

**MCTS（蒙特卡洛树搜索）：**

`mcts(initial_state, expand_fn, score_fn)` 执行 num_simulations（默认100）次迭代：
1. **选择（Select）**：从根节点出发，使用 UCB1 公式选择子节点，epsilon-greedy 概率（默认 0.1）随机选择以增加探索
2. **扩展（Expand）**：对选中节点调用 expand_fn 生成子节点
3. **模拟（Simulate）**：从随机子节点开始，反复调用 _default_expand 直到终止状态
4. **回传（Backpropagate）**：沿路径更新每个节点的 visit_count 和 total_reward

最终返回访问次数最多的子节点对应的状态。

**SearchNode：** 包含 state、parent、children、visit_count、total_reward、depth。`ucb_score(exploration)` 计算 UCB1 分数：`avg_reward + exploration * √(ln(parent_visits) / visit_count)`。

### 7.2 MolecularScoringSystem — 分子评分系统

`MolecularScoringSystem`（定义于 `molego/scoring/scoring_system.py`，151行）计算多维度加权评分。

**8 个评分维度：**

1. `interaction_satisfaction`：交互满意度，由内部 `InteractionSatisfactionScorer`（三层 MLP + Sigmoid）计算
2. `qed`：药物相似性（QED score），由 `QEDCalculator` 基于 RDKit 计算
3. `sa_score`：合成可及性，由 `SACalculator` 基于分子量和 LogP 启发式计算
4. `pocket_occupancy`：口袋占据率
5. `hbond_diversity`：氢键多样性
6. `diversity`：分子多样性
7. `conf_energy_penalty`：构象能惩罚（负贡献）
8. `strain_penalty`：应变能惩罚（负贡献）

权重为可学习参数 `nn.Parameter`（初始化为均匀 1/8），推理时通过 softmax 归一化。

---

## 八、亲和力预测与对接

### 8.1 SurrogateAffinityPredictor — 代理亲和力预测器

`SurrogateAffinityPredictor`（定义于 `molego/affinity/surrogate_predictor.py`，177行，~2.40M参数）基于 EquiBind 架构。

**GraphMatchingLayer：** 简化的图消息传递。将节点特征扩展为成对组合，拼接邻接信息，通过两层 MLP，邻居平均，GRU 更新。

**EquiBindBackbone：** 包含蛋白编码器（两层 MLP + GELU）、配体编码器、4 层 GraphMatchingLayer、交叉注意力（MultiheadAttention，配体查询关注蛋白键值）、亲和力预测头（MLP 3 层：hidden_dim*2 → hidden_dim → hidden_dim//2 → 1）和交互势预测头（MLP 2 层 + Sigmoid）。

前向传播：编码蛋白/配体特征 → GNN 消息传递 → 交叉注意力 → 全局池化（masked mean）→ 预测亲和力和交互势。毫秒级单分子预测，支持实时推理。

### 8.2 VinaDockEngine — Vina 对接引擎

`VinaDockEngine`（定义于 `molego/affinity/vinadock_engine.py`，278行）包装 AutoDock Vina 作为子进程调用。

`dock(state, receptor_pdbqt, center, size)` 流程：
1. `_prepare_ligand(state, output_path)` 将 MolecularState 转为 PDBQT 文件
2. 构建 Vina 命令行
3. 以 300 秒超时执行子进程
4. `_parse_output(log_file)` 解析 Vina 输出表格，提取最佳（最负）亲和力值

`_mol_to_pdbqt(mol)` 将 RDKit Mol 转为 PDBQT 格式：映射原子类型（HD, A, NA, OA, F, P, SA, Cl, Br, I），计算 Gasteiger 电荷，生成 ROOT/ENDROOT 块和 BRANCH/ENDBRANCH（可旋转键）记录。

---

## 九、推理流水线

`InferencePipeline`（定义于 `molego/inference/pipeline.py`，330行）是端到端推理的入口。

**run() 方法的 7 个步骤：**

1. **世界模型编码**：将口袋原子类型、坐标、特征输入 `InteractionWorldModel`，得到 pocket_embedding、node_features 等。

2. **树搜索规划**：创建初始 MolecularState，调用 `tree_search.beam_search()`，以 `_expand_state` 为扩展函数，以 `compute_composite_score()` 为评分函数。

3. **扩散精修**：对每个候选状态，构建原子特征张量（使用 eye 矩阵将原子类型映射到 feat_dim 维），调用 `refiner(features, coords)` 得到精修坐标。

4. **约束校验**：调用 `validator.validate(state)` 检查化学有效性。

5. **评分**：调用 `scoring(state)` 计算 QED、SA、交互满意度。

6. **亲和力预测**：调用 `affinity_predictor(pocket_features, ligand_features, pocket_coords, ligand_coords)`。

7. **VinaDock（可选）**：对前 5 个分子调用 `vinadock.batch_dock()`。

最终按综合评分降序排列返回。

**_expand_state() 方法的环融合支持：**

当 planner 预测 FUSE_RING 或 SPIRO_CONNECT 操作时，从模板字典（14 种环类型）中选择环名称，在 molecular_graph 上执行 `fuse_ring()`。如果融合成功，同步更新状态的图结构信息。融合失败则回退到普通碎片添加。

---

## 十、数据处理与训练

### 10.1 数据处理

**ProteinLigandComplex：** 存储蛋白-配体复合物的完整信息：蛋白原子坐标/类型/电荷/疏水性/氢键属性、配体坐标/类型/SMILES/亲和力、口袋残基和原子索引。

**PocketExtractor：** `extract(protein_coords, ligand_coords, cutoff=10.0)` 使用 `torch.cdist` 计算蛋白-配体距离矩阵，选择距离任何配体原子 10Å 以内的蛋白原子作为口袋。

**InteractionExtractor：** 四个静态方法提取非共价相互作用标签：
- `extract_h_bonds()`：距离<3.5Å 且角度>120° 的供体-受体对
- `extract_hydrophobic_contacts()`：非极性原子（C, S）距离<4.5Å
- `extract_pi_stacking()`：芳香环质心对距离<5.0Å
- `extract_ionic_interactions()`：相反电荷原子对距离<5.0Å

**LigandDecomposer：** `brics_decompose(smiles)` 使用 RDKit BRICS 规则分解配体。`murcko_scaffold(smiles)` 提取 Murcko 母核。

**PseudoTrajectoryBuilder：** 构建伪轨迹作为 AR 规划器的训练数据：
1. BRICS 分解配体
2. 正样本 scaffold-first 轨迹：Murcko 母核优先，其余碎片按序添加
3. 正样本随机排序轨迹（多条）
4. 负样本轨迹：高能量、低交互分数

每条轨迹记录碎片序列、化学操作、键类型、能量、交互分数和热点分配。

**PDBbindProcessor / CrossDockedProcessor：** 解析 PDBbind 和 CrossDocked2020 数据集。加载蛋白 PDB（BioPython PDBParser）、配体 SDF/MOL2（RDKit），计算原子特征（元素类型、Kyte-Doolittle 疏水性标度、氢键标志），提取结合口袋。

### 10.2 分阶段训练策略

**Stage 1: Interaction Foundation（50 epochs, lr=1e-4, bs=16）**

训练 InteractionWorldModel。7 个损失项：
- hotspot：热点分类交叉熵
- intensity：交互强度 MSE（权重 0.5）
- field：交互场特征 MSE（权重 0.3）
- itype：交互类型 7 分类交叉熵（权重 0.3）
- hbond：氢键 3 分类交叉熵（权重 0.2）
- geometry：几何可行性二元交叉熵（权重 0.1）
- matching：匹配分数 MSE（权重 0.2）

使用 AdamW + CosineAnnealingLR 调度器。

**Stage 2: AR Planner（30 epochs, lr=5e-5, bs=8）**

冻结世界模型，训练 MolecularPlanner。9 个损失项：
- action：化学操作分类交叉熵
- fragment：碎片分类交叉熵
- geometry：坐标预测 MSE（权重 0.5）
- torsion：扭转角预测 MSE（权重 0.3）
- energy：能量预测 MSE（权重 0.2）
- interaction：交互改善 MSE（权重 0.2）
- attachment：连接位点交叉熵（权重 0.3）
- bond_type：键类型交叉熵（权重 0.2）
- kl：PlanningController 的 KL 散度正则化（可选）

使用 teacher-forcing：输入真实序列 token，世界模型以 `torch.no_grad()` 提供记忆。

**Stage 3: Diffusion Refiner（20 epochs, lr=1e-5, bs=4）**

冻结世界模型和规划器，训练 DiffusionGeometricRefiner。3 个损失项：
- noise：扩散噪声预测损失
- torsion：扭转校正 MSE（权重 0.3）
- coord_recon：坐标重建 MSE（权重 0.5）

**Joint Finetune（5 epochs, lr=1e-6, bs=4）**

解冻所有模块，用缩减权重联合训练：
- Stage 1 损失 × 0.05-0.1
- Stage 2 损失 × 0.1
- Stage 3 损失 × 0.05

每阶段训练后保存 checkpoint 到 `{output_dir}/{stage}_epoch{epoch}.pt`。

---

## 十一、工具模块

### 11.1 工具函数

**geometry.py（140行）：** SE(3) 几何工具函数：`compute_bond_length`（键长）、`compute_bond_angle`（键角，返回角度制）、`compute_dihedral_angle`（二面角）、`compute_pairwise_distances`（距离矩阵）、`align_coords_to_reference`（Kabsch 算法坐标对齐）、`rotation_matrix_from_axis_angle`（轴角→旋转矩阵）、`se3_transform`（SE(3) 变换）、`clamp_coords_to_box`（坐标截断到盒子内）。

**chem_utils.py（200行）：** 化学工具函数：`validate_smiles`（SMILES 有效性检查）、`smiles_to_rdkit_mol` / `mol_to_smiles`（转换）、`canonicalize_smiles`（规范化）、`compute_molecular_descriptors`（分子描述符：分子量、LogP、HBD/HBA、TPSA、旋转键数）、`fragment_smiles_to_mol`（碎片转 Mol）、`merge_fragments`（碎片合并）、`mol_to_pdbqt_string`（Mol 转 PDBQT 字符串）。

**tensor_utils.py（138行）：** 张量工具：`safe_log`（避免 log(0)）、`safe_softmax`（数值稳定 softmax）、`top_p_filtering` / `top_k_filtering`（采样过滤）、`masked_mean` / `masked_max`（带掩码的聚合）、`batched_index_select`（批量索引选择）、`scatter_mean`（散射均值聚合）。

**logging_utils.py（104行）：** 日志工具：`get_logger`（获取配置好的 logger）、`Timer`（上下文管理器计时器）、`log_model_summary`（打印模型参数摘要）。

### 11.2 打包模块

`PackageBuilder`（定义于 `molego/packaging/builder.py`，137行）支持将 MoLego 打包为独立可执行程序。`build()` 方法使用 PyInstaller 生成单文件可执行程序（--onefile 模式），`build_docker()` 方法构建 Docker 镜像（Python 3.11 slim 基础镜像，安装依赖并复制源码）。

---

## 十二、Web 界面

MoLego 提供基于 FastAPI 的 Web 管理界面（`web/server.py`，754行），支持：

- `/api/status`：系统状态（CPU、内存、GPU 使用率，通过 nvidia-smi 获取）
- `/api/project`：项目结构和代码统计
- `/api/config`：Hydra 配置读取
- `/api/fragments`：碎片浏览（RDKit SVG 渲染）
- `/api/tasks`：训练/推理任务管理（子进程启动和监控）
- `/api/architecture`：模型架构信息
- `/ws`：WebSocket 实时日志流

前端 SPA（`web/index.html`，1732行）包含 8 个标签页：项目介绍、架构图、参数统计、碎片库、图库、训练、推理、日志、配置。

---

## 十三、总结

MoLego 是一个完整的基于结构的药物分子生成系统，从蛋白口袋的三维结构出发，通过"相互作用场感知→化学规划→几何构建→校验评估"的全流程生成候选药物分子。

其核心设计理念是**将分子生成重构为相互作用场需求的逐步满足过程**：世界模型学习口袋的交互需求，规划器按需选择化学操作和碎片，构造器保证三维几何的物理合理性。三层解耦架构确保了每个组件的独立可训练性和可迭代性。原子级分子图和环融合引擎使系统能够处理复杂的稠环、螺环等药物化学常见拓扑。

当前系统框架完整，端到端推理 pipeline 可运行。下一步工作包括在 PDBbind/CrossDocked 数据集上进行实际训练、设计消融实验验证各组件贡献，以及撰写论文初稿。
