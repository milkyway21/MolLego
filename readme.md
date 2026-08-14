# MoLego

## Interaction-driven Geometric Molecular World Model

**相互作用驱动的几何分子世界模型**

---

## 人机协作入口（先读这里）

| 文件 | 作用 |
|------|------|
| [`PROJECT.md`](PROJECT.md) | 研究问题、当前阶段、事实来源、验收标准 |
| [`AGENTS.md`](AGENTS.md) | Agent 读写边界、验证流程、实验产物落盘规则 |
| [`RESEARCH_DIARY.md`](RESEARCH_DIARY.md) | 科研日记（单一文件，按日期追加） |

目录地图摘要：`molego/` 实现 · `scripts/` 入口 · `configs/` 参数 · `data/` 数据 · `experiments/` 实验日志 · `results/EXP-XXX/` 产物 · `docs/` 项目文档 · `literature/` 外部文献。

正式实验须登记于 `experiments/registry.csv`，产物不得散落根目录。

---

## 目录

- [项目简介](#项目简介)
- [核心思想](#核心思想)
- [系统架构](#系统架构)
- [模型细节](#模型细节)
- [数据处理](#数据处理)
- [训练方法](#训练方法)
- [推理流程](#推理流程)
- [项目结构](#项目结构)
- [环境配置](#环境配置)
- [快速开始](#快速开始)

---

## 项目简介

MoLego 是一个以蛋白质口袋相互作用场（interaction field）为核心的 **Interaction-driven Geometric Molecular World Model**。它不是传统的分子生成器，而是一个基于相互作用规划、实时物理硬约束、几何分子世界模型的药物构建代理（molecular planning agent）。

### 核心目标

在蛋白质口袋形成的相互作用场中，逐步寻找一个稳定、低能、满足药效团需求的结合态分子。分子本身并非核心，而是满足相互作用场需求的一种物理实现。

### 核心优势

| 特性 | 说明 |
|------|------|
| 生成时实时硬约束 | 每一步实时保证化学合法性、空间合理性、键长键角合规、构象/应变能阈值 |
| AR + Diffusion 混合架构 | AR 负责离散化学操作与碎片规划，Diffusion 负责连续 3D 几何精修 |
| 多热点并行规划 | 全口袋多作用位点覆盖，提升相互作用满足度与结合态多样性 |
| 交互完成度隐空间 | 基于 interaction completion latent 动态调整规划策略 |
| 分阶段模块化训练 | 三阶段独立训练 + 轻量联合优化，避免端到端训练不稳定 |
| Linux 原生 + 多卡优化 | 专为 4×48GB NVIDIA RTX 5880 Ada Generation 优化 |
| 可封装部署 | 支持封装为独立可执行程序，命令行调用 |

---

## 核心思想

MoLego 不走"大数据暴力路线"。protein-ligand 3D 数据本身非常稀缺，即使 PDBbind 和 CrossDocked，真正高质量、适合几何生成和 interaction learning 的数据也只有十万级左右。因此 MoLego 的核心路线是：

> **强几何归纳偏置 + pseudo trajectory 扩增 + interaction-centric learning**

核心理论是 **interaction planning（相互作用规划）**，所有模块（热点检测、片段生长、MCTS 搜索、多位点覆盖、能量约束、RL 优化等）均围绕这一核心统一展开。

### 与传统方法的区别

```
传统方法:  SE(3) 基于 fragment 的自回归分子生成器 / SMILES 生成器
           ↓
           "生成分子"

MoLego:    基于相互作用规划 + 实时物理硬约束 + 几何分子世界模型
           ↓
           "在 interaction field 中逐步完成 binding state"
           ↓
           分子是相互作用场需求的物理载体
```

**Binding State** 不应理解为真实物理结合轨迹，而应理解为 **interaction completion latent（相互作用完成度隐空间）**——当前部分分子距离理想结合态还有多远。模型学习的不是"真实 binding dynamics"，而是"哪些中间 interaction state 具有继续演化成高质量结合态的潜力"。

---

## 系统架构

MoLego 采用三层模块化解耦结构，所有模块围绕"相互作用规划"核心理论与分阶段模块化训练策略展开。

```
┌─────────────────────────────────────────────────────────────┐
│                    MoLego 系统架构                           │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌───────────────────────────────────────────────────────┐  │
│  │  第一层：Interaction World Model（相互作用世界模型）    │  │
│  │                                                       │  │
│  │  ┌─────────────────┐  ┌─────────────────────────────┐│  │
│  │  │ SE(3) Pocket    │  │ Interaction Field           ││  │
│  │  │ Encoder         │→│ Analyzer                    ││  │
│  │  │ (SE3-Transformer│  │ (相互作用场分析)             ││  │
│  │  │  /Equiformer)   │  └─────────────────────────────┘│  │
│  │  │ 20.47M            │  ┌─────────────────────────────┐│  │
│  │  └─────────────────┘  │ Multi-Hotspot Parallel      ││  │
│  │                       │ Exploration Engine          ││  │
│  │                       │ (多热点并行探索)             ││  │
│  │                       └─────────────────────────────┘│  │
│  └───────────────────────────────────────────────────────┘  │
│                           ↓                                 │
│  ┌───────────────────────────────────────────────────────┐  │
│  │  第二层：Molecular Planner（分子规划器）                │  │
│  │                                                       │  │
│  │  ┌─────────────────────────────────────────────────┐  │  │
│  │  │ Language-Guided Fragment Generator (AR 模块)     │  │  │
│  │  │ → 预测 chemical action + 碎片词汇               │  │  │
│  │  └─────────────────────────────────────────────────┘  │  │
│  │  ┌──────────────┐ ┌──────────────┐ ┌───────────────┐  │  │
│  │  │ Chemical     │ │ Fragment     │ │ Interaction   │  │  │
│  │  │ Action       │ │ Vocabulary   │ │ Planning      │  │  │
│  │  │ System       │ │ System       │ │ Controller    │  │  │
│  │  └──────────────┘ └──────────────┘ └───────────────┘  │  │
│  └───────────────────────────────────────────────────────┘  │
│                           ↓                                 │
│  ┌───────────────────────────────────────────────────────┐  │
│  │  第三层：Geometric Constructor（几何构建器）            │  │
│  │                                                       │  │
│  │  ┌─────────────────────────────────────────────────┐  │  │
│  │  │ Geometry & Energy Constraint Engine              │  │  │
│  │  │ (几何/能量约束引擎 — 实时硬约束核心)             │  │  │
│  │  └─────────────────────────────────────────────────┘  │  │
│  │  ┌─────────────────────────────────────────────────┐  │  │
│  │  │ Diffusion-based Geometric Refinement Module      │  │  │
│  │  │ (Diffusion 几何精修 — AR+Diffusion 混合)        │  │  │
│  │  └─────────────────────────────────────────────────┘  │  │
│  │  ┌──────────────────┐  ┌───────────────────────────┐  │  │
│  │  │ Molecular        │  │ VinaDock Evaluation       │  │  │
│  │  │ Validation       │  │ Engine                    │  │  │
│  │  │ System           │  │ (最终亲和力评估)           │  │  │
│  │  └──────────────────┘  └───────────────────────────┘  │  │
│  └───────────────────────────────────────────────────────┘  │
│                                                             │
│  ┌───────────────────────────────────────────────────────┐  │
│  │  支撑模块                                              │  │
│  │  ┌────────────┐ ┌────────────┐ ┌────────────────────┐│  │
│  │  │ Tree       │ │ Scoring    │ │ Surrogate Affinity ││  │
│  │  │ Search     │ │ System     │ │ Predictor          ││  │
│  │  │ Engine     │ │            │ │ (EquiBind)         ││  │
│  │  └────────────┘ └────────────┘ └────────────────────┘│  │
│  │  ┌────────────┐ ┌────────────┐ ┌────────────────────┐│  │
│  │  │ Training   │ │ Inference  │ │ Data               ││  │
│  │  │ Pipeline   │ │ Pipeline   │ │ Processing         ││  │
│  │  └────────────┘ └────────────┘ └────────────────────┘│  │
│  └───────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

---

## 模型细节

### 一、Interaction World Model（相互作用世界模型）

对应分阶段训练第一阶段的 Interaction Foundation Model。学习蛋白-配体相互作用场（interaction field）与空间物理规律（interaction physics）。

#### 1.1 SE(3) Pocket Encoder（SE(3) 口袋编码器）

| 属性 | 说明 |
|------|------|
| Backbone | SE(3)-Transformer (双流架构：旋转不变标量流 + SE(3) 等变方向流) |
| 参数规模 | **20.47M** (hidden_dim=512, 8层, 8头注意力) |
| 核心能力 | 旋转平移不变的 3D 几何表示 |
| 输入 | 口袋原子坐标、类型、电荷、疏水性、H-bond 供/受体信息、相互作用场强度 |
| 输出 | 等变口袋嵌入、相互作用场分布、Top-N 热点候选集、H-bond 热点特征 |
| 多卡支持 | 4×48GB NVIDIA RTX 5880 Ada 并行加速 |

#### 1.2 Interaction Field Analyzer（相互作用场分析器）

实时解析口袋相互作用场的强度、分布与优先级：

- 氢键（H-bond donor/acceptor）
- 疏水相互作用（hydrophobic）
- π-堆积（pi-stacking）
- 离子相互作用（ionic）

输出：相互作用场特征图、热点分布、优先级排序。

#### 1.3 Multi-Hotspot Parallel Exploration Engine（多热点并行探索引擎）

基于相互作用场特征，精准识别口袋内所有有效相互作用位点，输出 Top-N 多热点集合：

- H-bond donor/acceptor hotspots（细分类型，标注相互作用强度）
- Hydrophobic hotspots
- π-stacking hotspots
- Ionic interaction hotspots

每个热点标注：位点类型、空间坐标、SE(3) 几何特征、匹配碎片类型、氢键供/受体属性、相互作用强度。

---

### 二、Molecular Planner（分子规划器）

对应分阶段训练第二阶段的 Autoregressive Molecular Planner。负责高层药效团规划和未来相互作用策略。

#### 2.1 Molecular Language Vocabulary System（分子语言词汇系统）

以"适应相互作用场需求"为核心，将分子数据转换为语言结构：

**碎片（词汇）必备属性：**

| 属性 | 说明 |
|------|------|
| atom topology | 原子拓扑 |
| bond topology | 键拓扑 |
| 3D conformer template | SE(3) 几何对齐，适配空间相互作用 |
| attachment points | 语言序列连接位点 |
| pharmacophore properties | 适配药效团规划需求 |
| hybridization information | 杂化信息 |
| valence constraints | 价态约束 |
| intrinsic conformational energy | 固有构象能量 |
| strain energy threshold | 应变能阈值 |
| hydrogen bond type | 氢键类型（供体/受体） |
| random sampling weight | 随机采样权重 |
| interaction matching ability | 相互作用匹配能力 |
| chemical action type | 化学操作类型 |

**碎片示例：**

- 常规碎片：benzene、pyridine、amide、piperidine、sulfonamide、linker fragments、fused rings
- 氢键专属碎片：-OH（羟基）、-NH₂（氨基）、-NH-（亚氨基）、酰胺 N-H（供体）；C=O（羰基）、吡啶 N、醚氧、磺酰氧、硝基（受体）
- 化学操作相关碎片：donor 片段、linker 片段、芳香环片段

#### 2.2 Language-Guided Fragment Generator（语言引导碎片自回归生成器）

作为 Molecular Planner 的核心离散决策组件，融合 SE(3) 等变几何特征 + 分子语言结构 + 能量先验 + 可控随机性 + 氢键多样化规划 + 相互作用场需求。

**不是预测 token，而是：**
1. 预测 **chemical action**（如 add_donor、extend_linker、close_ring、add_aromatic、form_amide 等）
2. 预测该操作对应的碎片词汇
3. 预测连接位点与键型
4. 预测 SE(3) 初始构象
5. 预测构象/应变能
6. 预测相互作用改善分数

**Chemical Action 类型：**

| Action | 说明 |
|--------|------|
| add_donor | 增加氢键供体 |
| add_acceptor | 增加氢键受体 |
| extend_linker | 扩展连接基团 |
| close_ring | 闭合环结构 |
| add_aromatic | 增加芳香区域 |
| form_amide | 形成酰胺键 |
| add_hydrophobic | 增加疏水基团 |
| branch | 分支操作 |
| replace_atom | 原子替换 |
| add_pi_stacking | 增加 π-堆积位点 |
| add_ionic | 增加离子相互作用 |
| terminate | 终止生成 |

#### 2.3 Interaction Planning Controller（相互作用规划控制器）

统一协调各规划模块，基于相互作用完成度隐空间（interaction completion latent），动态调整规划策略。适配分阶段训练各阶段需求。

#### 2.4 Tree Search Engine（树搜索引擎）

- Beam Search + MCTS + ε-greedy 随机探索
- 节点：分子语言序列 + 化学操作序列 + SE(3) 几何 + 能量 + 热点归属 + 氢键模式 + 交互完成度评分
- 支持多热点并行规划分支管理与跨位点连接
- 引导生成器主动探索未被覆盖的作用位点和多样化氢键结合模式

---

### 三、Geometric Constructor（几何构建器）

#### 3.1 Geometry & Energy Constraint Engine（几何/能量约束引擎）

**MoLego "生成时实时硬约束" 核心卖点的核心体现。**

实时强制每一步分子规划与构建符合：

| 约束项 | 说明 |
|--------|------|
| valence checking | 价态校验 |
| hybridization constraints | 杂化约束 |
| bond length constraints | 键长约束（0.8~2.0 Å） |
| bond angle constraints | 键角约束（60°~180°） |
| steric clash detection | 空间碰撞检测 |
| aromaticity validation | 芳香性校验 |
| ring validity checking | 环结构合法性 |
| SE(3) geometric invariance check | 等变几何不变性校验 |
| atomic stability check | 原子稳定性校验 |
| conformational energy & threshold | 构象能量 + 阈值限制 |
| strain energy & threshold | 应变能 + 阈值限制 |
| hydrogen bond geometric constraint | 氢键几何约束（键长 2.5~3.5 Å，键角 120°~180°） |
| random geometric transformation validation | 随机几何变换校验 |
| cross-hotspot fragment connection validation | 跨热点碎片连接校验 |
| interaction compatibility check | 相互作用兼容性校验 |
| chemical action feasibility check | 化学操作可行性校验 |

**非法结构在规划阶段直接 mask 屏蔽，拒绝生成后修复。**

#### 3.2 Diffusion-based Geometric Refinement Module（Diffusion 几何精修模块）

对应分阶段训练第三阶段核心模块，与 AR 模块形成 **"AR Planner + Diffusion Refiner"** 混合系统。

参考 **TargetDiff** 最后十步采样策略，负责：
- 3D 几何精修
- 扭转角去噪
- 局部构象优化
- 全局几何一致性
- 约束感知去噪

**关键原则：** Diffusion 不负责 fragment selection、medicinal chemistry logic、planning。只负责 geometry refinement、torsion denoising、local optimization、geometric consistency。

#### 3.3 Molecular Validation System（分子验证系统）

对构建完成的分子进行最终物理约束校验，确保其满足相互作用场需求、能量合规、结构稳定。

#### 3.4 VinaDock Evaluation Engine（VinaDock 评估引擎）

采用 AutoDock Vina 作为结合态亲和力的标准化评估工具，验证相互作用规划的有效性，作为各阶段训练效果的重要评估标准。

---

### 四、Surrogate Affinity Predictor（代理亲和力预测器）

基于 **EquiBind**（ICLR 2022）SE(3) 等变几何深度学习架构优化：

- 整合 GMN（图匹配网络）+ E(3)-GNN
- 单步前向传播实现快速预测
- 推理速度比传统对接方法快 100 倍以上
- 参数规模控制在百万级
- 输出：predicted binding affinity + interaction potential score
- 单分子预测时间控制在毫秒级
- 支持批量亲和力预测（单批次 1024+ 分子并行）
- 可独立训练后融入系统
- 最终评估以 VinaDock 为准

---

### 五、Scoring System（分子评分系统）

每一步 chemical action 与碎片词汇添加后完成快速轻量化评分。

**评分维度：**

| 维度 | 说明 |
|------|------|
| QED | 药物相似性 |
| SA score | 合成可及性 |
| steric clash penalty | 空间碰撞惩罚 |
| pocket occupancy | 口袋占用率 |
| pharmacophore matching | 药效团匹配 |
| interaction satisfaction | 相互作用满足度（核心） |
| predicted affinity | 预测亲和力 |
| molecular language validity | 分子语言序列合法性 |
| atomic stability score | 原子稳定性评分 |
| conformational energy penalty | 构象能量惩罚 |
| strain energy penalty | 应变能惩罚 |
| interaction coverage score | 多位点覆盖率评分 |
| hydrogen bond diversity score | 氢键多样性评分 |
| diversity penalty | 多样性惩罚 |
| interaction completion score | 相互作用完成度评分（核心） |
| future interaction potential score | 未来相互作用潜力评分 |
| chemical action effectiveness score | 化学操作有效性评分 |

---

## 数据处理

### 数据集

| 数据集 | 说明 |
|--------|------|
| PDBbind（精炼集/核心集） | 高分辨率复合物结构 |
| CrossDocked | 提供最终静态结合构象 |

两类数据集合计高质量数据约十万级，通过 pseudo trajectory 扩增可扩展至百万级甚至千万级。

### 核心支持功能

- **protein-ligand complex parsing**：蛋白-配体复合物解析
- **pocket extraction**：口袋提取
- **ligand decomposition**：正向拆解与反向拆解，用于构建伪轨迹
- **interaction extraction**：提取口袋/配体相互作用特征
- **molecular-to-language conversion**：分子→语言结构转换
- **conformational energy calculation**：构象能量标注
- **multi-hotspot labeling**：多作用位点标注（按氢键、疏水、π-堆积、离子分类）
- **hydrogen bond fragment annotation**：氢键专属碎片标注
- **interaction field mapping**：相互作用场映射
- **pseudo trajectory construction**：伪轨迹构建（数据扩增核心）

### 伪轨迹构建（Pseudo Trajectory）

从最终配体反向拆解生成碎片生长序列：

- 一个 ligand 可拆解出多条 growth trajectory
- 多种 attachment order
- 正负样本
- clash/noise trajectory
- 每一步标注相互作用信息

---

## 训练方法

### 分阶段模块化训练策略

MoLego 本质不是单一模型，而是由 Interaction World Model、Autoregressive Molecular Planner、Geometry Refiner、Tree Search 和 Affinity Predictor 组成的复杂系统。若直接联合训练，SE(3) 等变计算、3D attention、多分支搜索和能量约束会导致训练极不稳定。

**训练策略：先分别训练核心模块，再逐步进行轻量联合优化。**

```
┌─────────────────────────────────────────────────────────────────┐
│                      分阶段训练流程                              │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Stage 1: Interaction Foundation Model (50 epochs)              │
│  ├── SE(3) Pocket Encoder                                       │
│  ├── Interaction Field Analyzer                                 │
│  ├── Multi-Hotspot Detection Engine                             │
│  └── Loss: hotspot CE + intensity MSE                           │
│                                                                 │
│              ↓ 冻结 Stage 1 参数                                │
│                                                                 │
│  Stage 2: Autoregressive Molecular Planner (30 epochs)          │
│  ├── Language-Guided Fragment Generator                         │
│  ├── Chemical Action Predictor                                  │
│  ├── Fragment Selector                                          │
│  └── Loss: action CE + fragment CE (teacher forcing)            │
│                                                                 │
│              ↓ 冻结 Stage 1 + 2 参数                            │
│                                                                 │
│  Stage 3: Diffusion Geometric Refiner (20 epochs)               │
│  ├── Diffusion Denoiser                                         │
│  ├── Torsion Predictor                                          │
│  └── Loss: noise MSE + torsion MSE                              │
│                                                                 │
│              ↓ 轻量联合优化                                     │
│                                                                 │
│  Joint Finetune (5 epochs, lr=1e-6)                             │
│  └── 禁止完全端到端重训（显存和稳定性会崩）                      │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### Stage 1: Interaction Foundation Model

**训练目标：** 学习蛋白-配体相互作用场与空间物理规律。

**训练模块：**
- SE(3) Pocket Encoder
- Interaction Field Analyzer
- Multi-Hotspot Detection Engine

**损失函数：**
- Hotspot 分类交叉熵损失
- 相互作用场强度 MSE 损失

**数据需求：** SE(3) 口袋图 + 相互作用场特征 + 热点标签

### Stage 2: Autoregressive Molecular Planner

**训练目标：** 学习药物化学规划策略，预测 chemical action 与碎片序列。

**训练模块：**
- Language-Guided Fragment Generator
- Chemical Action Predictor
- Fragment Selector

**训练方式：** Teacher forcing 监督学习

**损失函数：**
- 化学操作交叉熵损失
- 碎片词汇交叉熵损失

**训练时间：** 1~2 周

**数据需求：** 碎片语言序列 + 化学操作标签 + SE(3) 口袋嵌入 + 热点特征

### Stage 3: Diffusion Geometric Refiner

**训练目标：** 学习连续 3D 几何精修与扭转角优化。

**训练模块：**
- Diffusion Denoiser（参考 TargetDiff 最后十步采样策略）
- Torsion Predictor

**损失函数：**
- 噪声预测 MSE 损失
- 扭转角预测 MSE 损失

**数据需求：** 原子特征 + 3D 坐标 + 噪声

### Joint Finetune

**仅进行轻量联合优化。** 禁止完全端到端重训，否则显存和稳定性会崩溃。

---

### 硬件配置

| 项目 | 配置 |
|------|------|
| GPU | 4×48GB NVIDIA RTX 5880 Ada Generation |
| 系统 | Linux |
| 训练分工 | Stage 1: Pocket Encoder + Interaction Field + Hotspot Detector → 4 卡并行 |
|  | Stage 2: AR Planner + Action Predictor + Fragment Generator → 4 卡并行 |
|  | Stage 3: Diffusion Refiner + Geometric Denoiser → 4 卡并行 |
| 推理分工 | 4 卡分别处理不同热点分支 |

---

## 推理流程

### 完整流程

```
输入: 蛋白质口袋 PDB
        │
        ▼
┌──────────────────────────────┐
│ Step 1: 世界模型感知          │
│ • SE(3) 口袋编码              │
│ • 相互作用场分析              │
│ • 多热点识别 (Top-N)          │
└──────────────────────────────┘
        │
        ▼
┌──────────────────────────────┐
│ Step 2: 多热点并行规划        │
│ • 热点 → 化学操作 → 碎片选择  │
│ • AR 自回归生成               │
│ • Beam Search + MCTS 探索     │
│ • 交互完成度动态调整策略      │
└──────────────────────────────┘
        │
        ▼
┌──────────────────────────────┐
│ Step 3: 实时硬约束校验        │
│ • 价态/杂化/键长/键角         │
│ • 空间碰撞检测                │
│ • 构象/应变能阈值             │
│ • 氢键几何约束                │
│ • 非法结构直接 mask 屏蔽      │
└──────────────────────────────┘
        │
        ▼
┌──────────────────────────────┐
│ Step 4: Diffusion 几何精修    │
│ • 3D 构象优化                 │
│ • 扭转角去噪                  │
│ • 局部构象调整                │
│ • TargetDiff 最后十步策略     │
└──────────────────────────────┘
        │
        ▼
┌──────────────────────────────┐
│ Step 5: 分子验证 + 评分       │
│ • 最终物理约束校验            │
│ • QED / SA / 交互满足度评分   │
│ • 代理亲和力预测 (EquiBind)   │
└──────────────────────────────┘
        │
        ▼
┌──────────────────────────────┐
│ Step 6: VinaDock 最终评估     │
│ • AutoDock Vina 亲和力评估    │
│ • 结合态排序                  │
└──────────────────────────────┘
        │
        ▼
输出: Top-K 结合态分子（按综合评分排序）
```

### 统一状态对象（MolecularState）

整个系统全部围绕同一个 MolecularState 对象流动：

```
planner → diffusion → search → scoring → affinity → docking
```

所有模块共享同一状态，这是整个架构稳定性的关键。

---

## 项目结构

```
molego/
├── configs/                          # Hydra 配置系统
│   ├── config.yaml                   # 主配置（GPU、精度、种子）
│   ├── model/default.yaml            # 模型参数配置
│   ├── training/default.yaml         # 分阶段训练配置
│   └── data/default.yaml             # 数据集配置
│
├── molego/
│   ├── core/                         # 核心数据结构
│   │   ├── molecular_state.py        # 统一状态对象（贯穿全系统）
│   │   ├── fragment_token.py         # 碎片词汇 & ChemicalAction 定义
│   │   └── interaction_field.py      # 相互作用场 & Hotspot 定义
│   │
│   ├── world_model/                  # 第一层：相互作用世界模型
│   │   ├── pocket_encoder.py         # SE(3) Pocket Encoder (SE3-Transformer/Equiformer)
│   │   ├── interaction_analyzer.py   # Interaction Field Analyzer
│   │   ├── hotspot_engine.py         # Multi-Hotspot Parallel Exploration Engine
│   │   └── world_model.py            # 统一入口
│   │
│   ├── planner/                      # 第二层：分子规划器
│   │   ├── fragment_generator.py     # Language-Guided Fragment Generator (AR)
│   │   ├── chemical_action.py        # Chemical Action System
│   │   ├── fragment_vocab.py         # Fragment Vocabulary System
│   │   ├── planner_controller.py     # Interaction Planning Controller
│   │   └── molecular_planner.py      # 统一入口
│   │
│   ├── constructor/                  # 第三层：几何构建器
│   │   ├── constraint_engine.py      # Geometry & Energy Constraint Engine
│   │   ├── diffusion_refiner.py      # Diffusion-based Geometric Refiner
│   │   └── validator.py              # Molecular Validation System
│   │
│   ├── search/                       # 树搜索
│   │   └── tree_search.py            # Beam Search + MCTS + ε-greedy
│   │
│   ├── scoring/                      # 评分系统
│   │   └── scoring_system.py         # 多维度加权评分
│   │
│   ├── affinity/                     # 亲和力预测
│   │   ├── surrogate_predictor.py    # EquiBind 代理亲和力预测器
│   │   └── vinadock_engine.py        # VinaDock 最终评估引擎
│   │
│   ├── data/                         # 数据处理
│   │   └── dataset.py                # PDBbind/CrossDocked/伪轨迹构建
│   │
│   ├── training/                     # 训练
│   │   └── trainer.py                # 分阶段训练管理器
│   │
│   ├── inference/                    # 推理
│   │   └── pipeline.py               # 全流程推理流水线
│   │
│   └── utils/                        # 工具函数
│
├── scripts/
│   └── main.py                       # CLI 入口
│
├── setup.py                          # 包安装
├── requirements.txt                  # 依赖
└── README.md                         # 本文档
```

---

## 环境配置

### 系统要求

| 项目 | 要求 |
|------|------|
| 操作系统 | Linux |
| Python | 3.11+（推荐 3.12+） |
| GPU | 4×48GB NVIDIA RTX 5880 Ada Generation |
| CUDA | 12.0+ |

### 安装

```bash
# 克隆项目
git clone <repo-url>
cd molego

# 创建虚拟环境
python -m venv .venv
source .venv/bin/activate

# 安装依赖
pip install -r requirements.txt

# 安装项目
pip install -e .
```

### 核心依赖

| 包 | 用途 |
|----|------|
| PyTorch 2.x | 深度学习框架 |
| PyTorch Geometric | 图神经网络 |
| PyTorch Lightning | 训练框架 |
| RDKit | 化学信息学工具 |
| Hydra | 配置管理 |
| WandB | 实验监控 |
| DeepSpeed/FSDP | 分布式训练 |
| ONNX/TensorRT | 推理优化（可选） |

---

## 快速开始

### 训练

```bash
# 使用 Hydra 配置
python scripts/main.py train --device cuda --checkpoint-dir ./checkpoints

# 分阶段训练（推荐）
# Stage 1: Interaction Foundation Model
python -m molego.training.trainer --stage 1 --epochs 50

# Stage 2: Autoregressive Molecular Planner
python -m molego.training.trainer --stage 2 --epochs 30

# Stage 3: Diffusion Geometric Refiner
python -m molego.training.trainer --stage 3 --epochs 20

# Joint Finetune
python -m molego.training.trainer --stage joint --epochs 5
```

### 推理

```bash
python scripts/main.py infer --device cuda --checkpoint ./checkpoints/stage3_epoch19.pt
```

### Python API

```python
from molego import (
    InteractionWorldModel,
    MolecularPlanner,
    DiffusionGeometricRefiner,
    GeometryEnergyConstraintEngine,
    MolecularValidationSystem,
    MolecularScoringSystem,
    SurrogateAffinityPredictor,
    TreeSearchEngine,
    InferencePipeline,
)
import torch

# 构建模型
world_model = InteractionWorldModel(hidden_dim=512, num_layers=8)
planner = MolecularPlanner(hidden_dim=512, num_layers=6)
refiner = DiffusionGeometricRefiner(hidden_dim=256, num_layers=6)
constraint = GeometryEnergyConstraintEngine()
validator = MolecularValidationSystem()
scoring = MolecularScoringSystem()
affinity = SurrogateAffinityPredictor(hidden_dim=256)
search = TreeSearchEngine(beam_width=10)

# 构建推理流水线
pipeline = InferencePipeline(
    world_model=world_model,
    planner=planner,
    refiner=refiner,
    constraint_engine=constraint,
    validator=validator,
    scoring=scoring,
    affinity_predictor=affinity,
    tree_search=search,
    device="cuda",
)

# 加载权重
# checkpoint = torch.load("checkpoints/stage3_epoch19.pt")
# world_model.load_state_dict(checkpoint["world_model"])
# ...

# 推理
atom_types = torch.randint(0, 100, (1, 256))
coords = torch.randn(1, 256, 3) * 10
features = torch.randn(1, 256, 6)

results = pipeline.run(
    atom_types=atom_types,
    coords=coords,
    features=features,
    num_molecules=10,
    temperature=1.0,
)

# 输出结果
for i, state in enumerate(results):
    print(f"Molecule {i+1}: score={state.compute_composite_score():.4f}, "
          f"qed={state.qed:.3f}, affinity={state.predicted_affinity:.2f}")
```

---

## 引用

如果 MoLego 对您的研究有帮助，请引用本项目。

---

## 许可证

本项目仅供研究使用。
