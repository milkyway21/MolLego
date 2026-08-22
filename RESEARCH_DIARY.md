# RESEARCH_DIARY

> 本文件是**唯一**科研日记住址，与 `PROJECT.md` / `AGENTS.md` 并列于仓库根目录。  
> **不要**创建 `research_diary/` 目录，也不要按日拆成多个文件。  
> 新条目以二级标题 `## YYYY-MM-DD` 追加。每条区分 Facts / Interpretation / Questions / Next Actions。  
> AI 可协助整理结构，研究者必须确认内容真实；不得编造未发生的实验或想法。  
> 数值与命令以 `experiments/EXP-XXX_*.md` 和 `results/EXP-XXX/` 为准，日记不能替代实验日志。

### 条目字段提示

- Today’s Goal / Work Completed / Key Observations（可选）
- **Facts** — 可由文件核验
- **Interpretation** — 当前解释与竞争解释
- **Questions** — 未解决问题
- **Next Actions** — 下一步
- Related Experiments / Related Git Commits

---

## 2026-08-01

### Today’s Goal

完成 M0：按 0.2/0.3/0.4 课程约定为人机共用科研仓库补齐目录地图、`PROJECT.md`、`AGENTS.md` 与单一科研日记文件；登记基线盘点实验 `EXP-000`（无训练指标）。

### Work Completed

- 新增 `data/`、`experiments/`、`results/`、`prompts/`、`environments/`、`literature/`、`docs/decisions/`
- 撰写 `PROJECT.md`、`AGENTS.md`、本日记文件
- 根目录设计长文迁入 `docs/`
- 登记 `EXP-000` scaffold inventory

### Key Observations

- 代码骨架已在初始提交中存在；此前缺少制度层与实验落盘约定
- `molego/data/` 与 `configs/data/` 仍缺失，真实训练尚不能启动

### Facts

- Git commit（编排前基线）：`84e7277f8ef062d2a7e011feb7b456c30c88b800`
- 实验登记：`experiments/registry.csv` 含 `EXP-000`
- 实验日志：`experiments/EXP-000_scaffold_inventory.md`
- 产物说明：`results/EXP-000/`
- **未**运行任何正式训练；无 Validity / Docking 等模型指标

### Interpretation

当前优先级应是“可追踪的仓库 + 数据管线”，而不是继续堆模型代码或事后补写虚假实验路线。制度层就位后，Agent 才有稳定上下文。

### Questions

- `molego/data` 最小实现应覆盖哪些数据集字段才能支撑 Stage 1 smoke？
- Windows 开发机与 Linux 训练机之间，环境与路径如何在实验日志中统一记录？

### AI Assistance

- Agent 根据课程模板与仓库扫描起草目录与说明书；负责人需审阅目标、验收标准与边界是否符合意图。

### Next Actions

1. 人工审阅 `PROJECT.md` / `AGENTS.md`
2. 实现 `molego/data` 与 `configs/data/default.yaml`
3. 规划并登记 `EXP-001` 数据/训练 smoke（真实命令与输出）

### Related Experiments

- `EXP-000`

### Related Git Commits

- `84e7277f8ef062d2a7e011feb7b456c30c88b800`（编排前基线；本编排提交后更新本条 commit）

---

### Facts（同日追加：PROJECT / AGENTS 按 0.3 重写）

- 依据课程材料 `D:\AIclass\course_materials\chapter_00\0.3_PROJECT_AGENTS_CLAUDE\`（讲稿 + PPT 核心分工）与 0.4 实验/日记约定，重写了根目录 `PROJECT.md`、`AGENTS.md`；`CLAUDE.md` 收为薄指针。
- 概念分工落盘为明文：`PROJECT.md` = 项目事实 / 阶段 / 验收 / 事实来源；`AGENTS.md` = 可读可验的工作方式（边界、验证、停止询问、实验落盘、Tool Preferences）；`CLAUDE.md` 不另立权限百科。
- 纠正过时表述：`molego/data/` 与 `configs/data/default.yaml` 骨架已存在（Dataset 仍为 `NotImplementedError`）；`results/EXP-001/smoke_env.json` 显示环境 smoke（torch `2.11.0+cu128`，RTX 5080）——**非**训练指标。
- 本追加**未**新跑训练或数据管线实验；未 `git commit`（用户未要求）。

### Interpretation

- 旧版两文件内容正确性尚可，但职责边界偏糊、进展表述滞后，容易让 Agent 把“计划”当成“已完成”或重复百科。按 0.3 收紧后更利于理解测试与后续 M1。

### Next Actions（与制度相关）

1. 负责人做一次 Agent 理解测试（只读 PROJECT/AGENTS 复述目标与边界）
2. 核对 `experiments/registry.csv` 是否已含 `EXP-001`（日志与产物已在）
3. 实现 Dataset 后登记**新**数据 smoke EXP（勿复用 EXP-001 含义）

### Facts（同日追加：AGENTS.md 按工程协作模板重写）

- 按用户给定的 AGENTS 编写指南（角色头 + 必选模块：Overview / Setup / Testing / Code Style / Boundaries；✅⚠️🚫 分级；指令前置与代码示例；细节外置）重写了根目录 `AGENTS.md`。
- 角色设定落盘为：AIDD、药学与计算机交叉的科研人员与项目开发协作者；科学结论仍由研究者验收。
- 科研硬规则（EXP 落盘、`data/raw` 只读、日记只追加、禁止伪造指标）保留在 §5–§6，未弱化。
- `CLAUDE.md` 同步为薄指针（指向新 `AGENTS.md` 结构）。未 `git commit`。

### Facts（同日追加：PROJECT.md 改为现状板）

- 按用户要求，将 `PROJECT.md` 收束为四块：**当前状况**、**脚本任务与位置**、**数据/实验产物住址**、**待完成看板**；长背景/验收百科外置到 `docs/` 与 `AGENTS.md`。
- 待办 P0 仍指向：Dataset 实现、raw 数据登记、新 EXP 数据 smoke（勿复用 EXP-001）。

### Facts（同日追加：EXP-001 依赖收尾）

- 卡住的批量 `pip install -r` 已中止；按已装跳过 + `--no-cache-dir` 补齐后：`pytest` 安装成功，`pip install --no-deps -e .` 成功。
- 新增产物：`results/EXP-001/smoke_import.json`（`import molego` + rdkit `2026.03.4` + cuda true）。
- 环境侧 EXP-001 关闭；下一阻塞仍是 **Dataset 实现 + raw 数据**（新 EXP，勿复用 001）。

### Facts（同日追加：仓库实勘 → 同步 PROJECT.md）

- 对仓库做了实现状态审计：NN/化学模块（core / world_model / planner v1 / constructor / scoring / affinity / search / utils）有真实实现；`molego/data/*` 全部为 `NotImplementedError` stub；`data/raw/` 无正式数据集。
- CLI 集成问题属实：`scripts/main.py` 调用不存在的 `trainer.train()` 与 `pipeline.generate()`（trainer 仅有 `train_stage*`；pipeline 入口为 `run()`）；Hydra YAML 存在但 `main.py` 未接线；`configs/experiments/` 空。
- pytest 约 155/162（7 项已知失败）；无模型训练指标或 checkpoint 证据。
- 已同步根目录 `PROJECT.md`：§1 补代码成熟度/能跑不能跑/设计债；§2 补脚本可跑性；§5 展开 P0 / P0.5 / P1 / P2 / P3 + TRAINING_DESIGN v2 设计债分列。
- 已将 `docs/plan.md` P2-4 从误标 `[x]` 改回 `[ ]`（注明当前为 M1 stub）。本追加**未**改代码、**未**下载数据、**未**新开 EXP、**未** `git commit`。

### Interpretation

- 瓶颈仍是「数据管线 + CLI 接线」，不是继续堆模型模块；`TRAINING_DESIGN` v2 与当前 v1 代码是两套叙事，现状板必须显式分列以免 Agent 按文档假装已实现。

### Next Actions

1. 实现 `PDBbindDataset` + collate，下载/登记 `data/raw/pdbbind`
2. 登记 **EXP-002** 数据管线 smoke（勿复用 EXP-001）
3. 修复 `scripts/main.py` train/infer 方法名与参数对齐

---

## 2026-08-02

### Today's Goal

继续 Cursor 中的工作：实现 M1 数据管线核心组件（PDBbindDataset + collate）、修复 CLI 集成断裂、登记 EXP-002 数据 smoke。

### Facts

- 读取了 Cursor 对话文件（3 个主对话 + 4 个子 agent），确认环境状态与 Cursor 中的记录一致：WSL2 + conda molego + RTX 5080 + PyTorch 2.11.0+cu128，EXP-001 验收通过。
- WSL + Conda 环境**已搭建完毕**，无需修复。
- 实现了 `molego/data/pdbbind_dataset.py`：
  - `PDBbindDataset`: 从 PDBbind 格式数据加载蛋白-配体复合物，提取口袋原子，生成 hotspot_labels 和 intensity_labels
  - `MockPDBbindDataset`: 随机生成 pocket 数据，无需下载 PDBbind 即可验证训练管线
  - `collate_variable_length`: 将变长 pocket 样本 pad 成 batched tensors
- 改善了 `molego/data/dataset.py` 和 `stage2_dataset.py` 的 stub 错误消息，明确标注 Stage 1 不依赖这些类
- 修复了 `scripts/main.py` CLI 集成断裂：
  - `train()`: `trainer.train()` -> `trainer.train_stage1/2/3()`；添加了 Stage 3 分支；修复了 build_models() 返回键名与 trainer 参数名不匹配
  - `infer()`: `pipeline.generate()` -> `pipeline.run()`；修复了 dict vs tensor 参数传递；修复了 pipeline 构造参数名映射
- 修复了 `scripts/extract_and_train.py` 路径：`data/pdbbind/` -> `data/raw/pdbbind/`
- 修复了 `scripts/run_full_training.py`：直接导入 collate_variable_length，删除多余包装函数
- 登记 `EXP-002` (data_pipeline_smoke) 到 `experiments/registry.csv`，创建 `experiments/EXP-002_data_pipeline_smoke.md`
- 创建 `scripts/run_data_smoke.py` 数据管线 smoke 脚本
- 更新 `data/README.md` 添加数据集登记表和 Mock 数据使用说明
- **未**运行训练或 smoke（需用户在 WSL 中执行）；**未**下载 PDBbind 数据；**未** `git commit`

### Interpretation

- 环境层（EXP-001）已完全打通，本次工作聚焦于数据管线和 CLI 集成。
- PDBbindDataset 实现了从 PDB+SDF 解析口袋、基于距离生成标签的完整逻辑，但尚未在真实数据上验证。
- MockPDBbindDataset 提供了不依赖数据下载的管线测试路径，使 EXP-002 可以立即执行。
- CLI 修复解决了 3 个关键问题：方法名不匹配、参数名映射、Stage 分支缺失。
- 仍需用户手动在 WSL 中执行 smoke 脚本并验证结果。

### Next Actions

1. 用户在 WSL 中执行 `python scripts/run_data_smoke.py --mock --exp-id EXP-002`
2. 验证 smoke 结果，更新 EXP-002 状态和 registry.csv
3. 下载 PDBbind v2020 数据到 `data/raw/pdbbind/`
4. 用真实数据重新执行 smoke，登记 EXP-003 (Stage 1 training on real data)
5. 修复 pytest 已知失败项（7 项）
6. 考虑 git commit 这些变更

---

## 2026-08-10

### Today's Goal

将 MoLego 的分子生成主循环实现为模型无关的自回归设计环境：世界模型提供口袋条件，Planner 提出候选动作，统一构建/评估环境返回候选分子证据，再由 Planner 显式选择并允许有界分叉。

### Facts

- 新增 `molego/design/protocol.py`：版本化 `DesignState`、`MolecularAction`、`ActionObservation`、`BranchDecision`、`Transition` 及严格 JSON 序列化；14 个既有 `ChemicalAction` 映射到独立的图操作语义。
- 新增 `molego/constructor/action_executor.py`：由 RDKit 执行片段连接、闭环、原子替换、稠合、螺环与终止动作；父分支状态不原地修改。
- 新增 `molego/design/evaluation.py`：统一工具证据格式、required/optional 语义、tier 顺序与预算；当前接入 RDKit 结构、RDKit 理化性质和可选几何约束工具。
- 新增 `molego/planner/backends.py`：同一接口下实现 Local AR 适配器、provider-neutral API 适配器和测试用 Scripted Planner；API 响应执行严格字段校验、有限重试、大小限制与敏感字段脱敏。
- 新增 `molego/design/episode.py`：实现 propose → build → evaluate → decide 循环、硬分支/步数/提案上限及可回放 JSONL 轨迹；Episode ID 禁止路径穿越，已有轨迹默认不覆盖。
- 新增 `molego/inference/design_pipeline.py` 和 `scripts/main.py design`：将世界模型热点序列化为协议状态，再运行统一 Episode；旧 `InferencePipeline` 保留，未被破坏性替换。
- 新增 Hydra 配置组：`configs/design/`、`configs/planner_backend/`、`configs/evaluation/`。商业 API 客户端未写死，需由应用层注入 transport。
- 同步修复了会阻断该主循环的既有基础问题：Kabsch、`scatter_mean`、beam 状态复制、空 SMILES、动作 mask、芳香 N/H-bond 边界以及 FragmentGenerator 最后时间步采样/输出键。
- 验证命令：WSL conda `molego` 中执行 `pytest -q tests/`，最终真实结果为 **209 passed**；`python -m compileall -q molego scripts/main.py` 与 `python scripts/main.py design --help` 退出码均为 0。
- 静态检查器 `ruff` 未安装，因此未宣称 Ruff 通过；`git diff --check` 仅报告本次任务前已存在的 `CLAUDE.md` Markdown 硬换行空格，未改动该用户内容。
- 本次未运行正式训练、推理或评估 EXP，未生成亲和力/有效率等科学指标，未修改 `experiments/registry.csv`，未 `git commit`。

### Interpretation

- 目前已具备“可互换 Planner + 同一物理/化学执行环境”的工程协议与闭环，但 Local AR 的候选选择头仍明确标记为未校准；通过单测只证明接口、约束与状态流可执行，不代表分子设计质量。
- 世界模型当前提供的是 learned interaction prior；尚未接入受体结构验证、docking 或高成本亲和力工具，因此不能将热点满足或构建成功解释为结合能力提升。
- API 后端现在是 provider-neutral 接口，不包含任何商业供应商 SDK、密钥或真实调用，这保留了公平对照和后续注入空间。

### Questions

- Stage 2C 应如何构造分支偏好标签并校准 `CandidateSelectionHead`，需由研究者确定训练目标与验收指标。
- 7 类口袋相互作用先验与当前 Local AR 的 4 类条件编码如何重训对齐，仍需正式数据与消融设计。
- Tier-2 docking/affinity 工具的预算、失败语义和科学验收阈值尚待确定。

### Next Actions

1. 先完成并关闭 `EXP-002` 数据管线 smoke，再登记新的设计环境 smoke EXP；不要把本次单元测试写成正式生成实验。
2. 基于真实复合物反向构造 State–Action–Observation 专家轨迹，训练/校准 Local AR 分支选择器。
3. 在不改变协议的前提下，分别注入商业 API transport 与 docking/affinity 工具，设计 Local/API/Rule-based 的公平对照实验。

### Related Experiments

- 无新增；`EXP-002` 仍为 planned。

### Related Git Commits

- 未提交；工作区仍包含任务开始前的用户改动。

### Stage 2 implementation addendum

#### Facts

- 实现 `molego/planner/tamgen_ar.py`：Stage 1 node memory 投影、action-level causal AR、cross-attention、8 类热点条件，以及只按名称与形状精确加载的 TamGen checkpoint 审计报告。未下载或验证官方权重。
- 实现 `molego/planner/openai_transport.py`：Responses strict JSON schema（`store=false`）优先、可配置 Chat Completions fallback、环境变量密钥、有界超时/大小/重试和无密钥请求元数据。分支历史在本地按祖先路径隔离，不依赖 provider conversation ID。
- 实现 RDKit 确定性 pseudo trajectory 与 `Stage2DatasetV2`；轨迹可 canonical replay，显式标记 `is_synthetic_route=false`，当前拒绝 disconnected/stereo 输入。
- Episode 默认增量记录 `generation_trace.jsonl`，结束后以不覆盖方式发布原子 `generation_trace.json`；两者都有严格读取测试。
- 新增配置 `tamgen_ar.yaml`、`openai_compatible.yaml` 和 Stage 2 pseudo-supervision 参数；实现说明见 `docs/STAGE2_BACKENDS.md`。
- 本次只运行单元测试和静态编译检查，没有正式训练、真实 provider 请求或正式 EXP；`experiments/registry.csv` 未修改。

#### Interpretation

- 当前结论仅是接口、约束、重放与 tensor shape 可执行；不能解释为 TamGen 已复现、Stage 2 已训练或生成分子具有活性。
- 原子级 deterministic pseudo labels 是 Stage 2 工程启动监督，不等同于碎片反应路线；真实训练前仍需研究者确认 action/fragment 标签语义和验收指标。

#### Next Actions

1. 在单独登记的 EXP 中下载并校验官方 TamGen 权重，保存 checkpoint mapping report，不把部分映射标记为复现成功。
2. 先完成真实 PDBbind Stage 1 checkpoint，再进行 Stage 2 mock smoke 与正式训练。
3. 有 provider 凭据时登记独立 API smoke EXP，验证目标 provider 对 Responses strict schema 和 fallback 的实际兼容性。

#### Verification

- WSL conda `molego`：`python -m compileall -q molego tests scripts/main.py` 退出码 0。
- WSL conda `molego`：`pytest -q tests/` 真实结果为 **255 passed in 2.99s**。
- 未运行正式 EXP，未修改 registry，未 commit/push。

### Facts（Stage 1 Interaction World Model 修复追加）

- 确认已解压 PDBbind 数据包含 19,037 个索引条目与 19,037 个蛋白结构目录，真实层级为 `P-L/P-L/<year>/<pdb_id>`。
- Stage 1 新增 ligand-defined cavity query、10 类 required-ligand-feature 标签、静态 widest-path/bottleneck、growth-side filter、PocketContext JSON 与英文报告。
- Pocket encoder 改为固定受体坐标的局部注意力；回归测试证明 Stage 1 objective 能覆盖全部 world-model 可训练参数。
- 新增版本化预处理 shards、排除原因、schema 和 exact-sequence-group split；raw 数据未修改。
- EXP-002 因 FP16 mask overflow 失败并保留；EXP-003 修复后 mock AMP smoke 通过。
- EXP-004/005 因 WSL/NTFS 递归索引性能超时并保留；改为 release-aware `os.scandir` 与直接 index resolution。
- EXP-006 真实数据 smoke 通过：4/4 样本预处理成功，CUDA FP16 forward loss=3.7766。该 loss 来自随机初始化，只证明工程链路可执行。

### Interpretation（Stage 1）

- 模型现在学习蛋白环境对 native ligand 占据位置与互补药效团的统计支持，不再把蛋白原子坐标当作片段落点。
- 静态入口瓶颈只代表单一晶体构象的几何约束，不代表真实结合动力学或蛋白柔性。

### Next Actions（Stage 1）

1. 单独登记全库预处理 EXP，审查 excluded reason 分布与类别不平衡。
2. 预处理验收后登记完整 Stage 1 训练 EXP；训练前不得宣称模型已具备药物设计性能。

### Facts（Stage 2 → Stage 3 多分支协作追加）

- 为 `ToolResult` 增加了向后兼容的候选准入字段：`candidate_accepted` 与 `rejection_code`。工具执行成功和候选通过硬门槛现在是两个独立事实；旧轨迹缺少新字段时默认按已接受读取。
- 第三阶段的 required 工具形成不可覆盖的硬门槛：RDKit 构造/结构检查与几何约束任一失败或拒绝时，该候选不能被 Planner 重新保留；后续高 tier 工具会记录为依赖跳过。
- 第二阶段仍保留软选择能力：可以统一保留全部合格方案、只保留其中一部分，或拒绝全部。第三阶段硬拒绝后，第二阶段只能在剩余合格候选中继续选择。
- Local Planner 的碎片连接位点现在优先使用 Stage 2 明确给出的合法 attachment atom；缺失时使用 RDKit 找到的首个 attachment atom；显式非法位点不再通过取模静默改写。
- 新增集成回归：Stage 2 同时提出 3 个候选，第三阶段按 required 工具拒绝 1 个，即使 Planner 尝试全部保留，最终也只有 2 个分支继续；另测了 3 个均合格时由 Planner 主动丢弃 1 个后只保留 2 个。
- 旧版无子状态的 `TERMINATED` 轨迹仍可反序列化，但不会获得 terminal eligibility，因而不能绕过第三阶段硬门槛进入最终结果。
- WSL conda `molego` 中执行 `python -m compileall -q molego tests scripts/main.py && pytest -q tests/`，真实结果为 **275 passed in 3.15s**；`python scripts/main.py design --help` 退出码为 0。
- 本次仅做代码与单元/集成测试，没有正式训练、推理或科学评估，未新建 EXP、未修改 registry、未 commit/push。

### Interpretation（Stage 2 → Stage 3 多分支协作）

- 当前已验证的是分支协议、硬门槛优先级、Planner 软选择和轨迹重放的工程语义，不代表 Stage 2 已训练，也不代表生成分子具有活性、亲和力或成药性。
- Diffusion refiner 尚无经验证 checkpoint，因此本次没有让其决定候选生死；当前硬拒绝仅由可确定复现的 RDKit/几何约束负责。

### Next Actions（Stage 2 → Stage 3）

1. 在真实 Stage 2 checkpoint 可用后，另行登记 EXP，验证多候选概率、分支多样性和拒绝率。
2. 为真实复合物定义并登记 Stage 3 几何阈值校准实验，避免把当前默认阈值解释为科学验收标准。

### Facts（EXP-007 TamGen 官方权重可行性）

- 官方来源为 Microsoft TamGen GitHub 与 Zenodo record 13751391；按 README 下载 `checkpoints.zip` 与 `gpt_model.zip`。MD5 分别为 `5815d681256eabaf62fb3df0ef3dfb0e` 和 `17e7182c88be61d671c6b88423534586`，均与 Zenodo 完全匹配。
- 三个 checkpoint 均通过 PyTorch 2.11 `weights_only=True` 与最小 allowlist 安全读取；未安装旧 fairseq，未替换 cu128 torch。
- 真实 target checkpoint 是 4 层、256 维 3D encoder 与 12 层、768 维 decoder；decoder 使用 pre-norm、GELU FFN 3072、12 heads，以及 256→768 cross-attention。
- `TamGenActionGenerator` 据真实键名改为 faithful native PyTorch decoder。两个 target checkpoint 均精确映射 240/240 decoder-layer tensors；占全部 source tensor keys 的 68.5714%，占 source tensor elements 的 92.7410%。
- 两个映射后模型都在 RTX 5080 完成 finite bounded forward：action logits `1x3x14`、fragment logits `1x3x200`、adapted memory `1x6x256`。
- 官方 target embedding 为 `962x768`，GPT embedding 为 `968x768` 且 `dict.txt` 有 964 行；MoLego vocabulary 为 `200x768`。官方 3D encoder 未加载到语义不同的 Stage-1 world model，MoLego action/fragment/geometry/selection heads 仍为未训练状态。
- 正式证据：`results/EXP-007/smoke_tamgen_weights.json` 与 `run_metadata.json`；全量回归为 `275 passed in 4.03s`。未 commit/push。

### Interpretation（EXP-007）

- 官方 TamGen decoder 作为 Stage-2 初始化骨干的**部分迁移在工程上可行**；这由 MD5、restricted safe load、240/240 精确映射和 finite forward 支持。
- **直接端到端兼容不可行**：词表与 token 语义不同，Stage-1 encoder 不同，MoLego 输出 heads 未训练。因此 EXP-007 不是 TamGen 科学复现，也不证明任何生成质量、活性或亲和力。

### Next Actions（EXP-007）

1. 单独登记 Stage-2 adapter/head training smoke，冻结已映射 decoder，训练 memory adapter 与 MoLego heads。
2. 由研究者确定 200-token fragment vocabulary 与 TamGen 字符词表之间是继续解耦、蒸馏，还是新增 tokenizer bridge。
3. 训练后再登记生成有效性、唯一性和口袋条件响应评估；不得用本次 finite forward 代替质量指标。

### Verification correction（Stage 2 → Stage 3）

- 在前述 275-test 快照后，本任务又增加了 malformed evaluator output 故障隔离回归；第三阶段工具返回错误测量类型时会被脱敏记录为 `TOOL_EXECUTION_FAILED`，不会使整个 Episode 崩溃。
- 当前针对 Stage 2→3 的编译与测试命令为 `python -m compileall -q molego tests scripts/main.py`，随后运行协议、动作执行、评估、Episode、Planner、设计流水线和配置共 7 个测试文件；真实结果为 **67 passed in 2.29s**。
- 当前共享工作区同时在修改 Stage 1。最后一次全量 `pytest -q tests/` 在收集阶段因新测试导入尚未实现的 `PocketBudgetBatchSampler` 而中断；这不是本任务文件的失败，因此不把当前工作区写成“全量通过”。

### Facts（Stage 4 结构合理化追加）

- 审计确认旧 `DiffusionGeometricRefiner` 是未训练的绝对坐标 MLP，未使用 pocket 坐标、逆扩散时序也不可信；本地诊断中它曾把一个已 MMFF 优化构象从约 `-49.87` 推高到约 `5.75e9 kcal/mol`，因此不再让它无条件处理 Stage2/3 终态。
- 新增 `molego/constructor/structure_refiner.py`：保持 canonical / atom-mapped graph、原子序数、键与 attachment atoms 不变；可选扩散只提议坐标，随后使用带重原子位置约束的 MMFF94s，缺参数时才回退 UFF。候选同时检查同一力场能量不升、收敛、重原子直接 RMSD、有限坐标与 pocket vdW 碰撞不恶化；失败时保留原输入而非输出坏构象。
- 构象应变被记录为“当前受约束构象能量减去有限 ETKDGv3+同力场参考集合最低能量”的估计值，不把参考集合当作全局最低能，也不单凭最低能替换 pocket-bound pose。默认参考数 50，与 PoseBusters 的有限参考集合思想一致。
- 新增 `molego/constructor/targetdiff_backend.py`：适配 DiffDynamic 的 `sample_diffusion_refinement`，复现 `basic` / `add_aromatic` 原子类别，强制 `pos_only=True`，并要求 checkpoint 文件 SHA-256 与预登记值匹配。适配器不调用 `torch.load`；模型必须由调用方从可信来源安全构建。
- `EpisodeRunner` 在 Stage3 分支决定完成后、最终 transcript 写入前执行终态处理；处理器不能改变分支身份、分子图或立体化学。`AutoregressiveDesignPipeline` 与 `scripts/main.py design` 已接入同一路径；PDB parser 额外产生 DiffDynamic 所需的 27 维蛋白原子特征，不改变世界模型原 6 维输入。
- EXP-011 因 smoke runner 错误过滤 termination observation 而得到 0 个终态，已标记 failed 并完整保留证据。新增回归测试后修正，在 EXP-012 重试：CCN、CCO、CCF 共 3/3 终态均被 Stage4 接受，3/3 MMFF94s status 0，3/3 同力场能量不升，3/3 图/立体化学保持且坐标有限；平均能量变化 `-1.3371645 kcal/mol`，最大重原子 RMSD `0.070755 Å`，TargetDiff 调用 0。
- WSL conda `molego` 中 `python -m compileall` 与 `python scripts/main.py design --help` 退出码均为 0；加入 smoke-runner 回归后的最终全量 `pytest -q tests/` 为 **323 passed in 4.27s**。任务未 commit/push，`data/raw` 未修改。

### Interpretation（Stage 4）

- EXP-012 只证明 Stage2/3 协议终态能够被确定性力场路径合理化、验收并写入可回放证据；合成 pocket 与简单小分子不能证明真实晶体位姿恢复、结合能改善或药物活性。
- “更真实”不能等同于真空全局最低能。结合构象可能带有由蛋白相互作用补偿的应变，因此 Stage4 使用位置约束、碰撞与位姿漂移联合验收，并把内能、应变参考和 pocket 几何分开报告。
- 当前 `molego` 环境缺少 `torch_scatter`，外部 DiffDynamic checkpoint 还包含不能直接用 `weights_only=True` 安全恢复的配置对象；因此没有把现有权重强行加载，也没有宣称 TargetDiff 路径已通过真实模型 smoke。

### Next Actions（Stage 4）

1. 在不覆盖当前 cu128 torch 的前提下，单独解决 DiffDynamic 依赖与 checkpoint 安全转换，并登记新的 TargetDiff `pos_only` EXP；保存 SHA-256、加载报告与轨迹。
2. 用经过整理的真实蛋白–配体复合物校准位置约束、RMSD、vdW ratio 与应变参考分布；与 GenBench3D/PoseBusters 类指标对照，避免用合成 smoke 阈值作论文结论。
3. 在真实 Stage2/3 checkpoint 可用后，评估 Stage4 的接受率、失败类型、几何有效率与 pose retention；亲和力或 docking 结果必须独立报告。

### Related Experiments（Stage 4）

- `EXP-011`（failed，runner 控制流错误，证据保留）
- `EXP-012`（completed，确定性 MMFF94s Stage4 bounded smoke）

### Facts（Stage 4 立体化学审查追加）

- 交付前五维代码审查发现：仅保持 atom-mapped SMILES 不足以证明输出三维构象仍符合指定立体化学。先加入镜像手性坐标测试并观察其错误通过，再使用 RDKit 从输出 3D 坐标重新分配 atom/bond stereo，与输入指定 CIP / 双键构型逐项比较；不一致时以 `stereochemistry_changed` 拒绝并保留输入。
- 为最终代码申请正式 smoke 时与并发 Architect 任务发生 EXP-013 编号竞争；检测到其已有 config snapshot 后 Stage4 在任何分子计算前停止，未覆盖/删除 `results/EXP-013`。Stage4 登记原子改为 EXP-014 并增加 reservation。
- EXP-014 completed：CCN/CCO/CCF 仍为 3/3 接受、3/3 MMFF94s 收敛、3/3 同力场能量不升；一个 `C[C@H](O)C(=O)O` 探针的 1 个指定 S stereocenter 在优化后保持，能量 `25.3951 -> 11.0826 kcal/mol`，TargetDiff 调用 0。

### Related Experiments（Stage 4 stereo）

- `EXP-014`（completed，最终代码 + 指定手性探针）

### Facts (Architect Stage 2 / EXP-013)

- Implemented `ArchitectPlanner` as a structured Stage-2 path initialized from the official TamGen 12-layer decoder. The official decoder is loaded through the PyTorch weights-only unpickler, mapped by exact key/shape, and kept frozen; Architect owns a separate versioned 100-token fragment vocabulary and learned Stage1 adapter/action heads.
- Protocol schema 1.1 records both parent and fragment shared edges for ring fusion while retaining schema 1.0 read compatibility. Attach, close-ring, atom replacement, shared-edge fusion, spiro, and terminate candidates are executed through RDKit before they can enter a branch.
- Added an Architect-specific dataset and trainer. Fixtures are replayed eagerly and marked `scientific_supervision=false`; the legacy atom-number pseudo labels are not reused as fragment labels. Normal training requires a trained Stage-1 checkpoint, with an explicit untrained override restricted to engineering smoke.
- Added architecture/transport configuration separation (`stage2_model=architect|legacy_ar`; `planner_backend=local_ar|openai_compatible`), CLI integration, branch-local structured history, delta checkpoints, vocabulary/backbone identity guards, and local JSON/JSONL traces. The deprecated mixed `tamgen_ar` setting is migrated with a warning.
- EXP-013 completed on RTX 5080 with real PDBbind pockets `2tpi` (410 atoms) and `4tln` (446 atoms). It loaded 240/240 official decoder tensors with 0 missing/shape mismatches, replayed all six operations, produced finite engineering loss 14.689364, sent gradients to 22 allowed parameter tensors and 0 backbone tensors, preserved the backbone SHA256 exactly, built 12/12 executable child branches, and strictly reloaded the 2.38 MB delta checkpoint. JSON and JSONL each contain 12 readable trace records.
- Final WSL regression after the post-smoke compatibility/security/deduplication audit: `python -m compileall -q molego tests scripts/main.py scripts/run_architect_stage2_smoke.py` exited 0 and `pytest -q tests` reported **327 passed in 4.82s**. No commit or push was performed; `data/raw` was not modified.

### Interpretation (Architect Stage 2)

- EXP-013 establishes engineering feasibility only: official TamGen decoder transfer, frozen-stage optimization boundaries, executable graph-action branching, and checkpoint/trace reproducibility work together. The 14.689 loss is from untrained heads and an explicitly untrained small Stage 1, so it is not a molecular-quality or convergence metric.
- Branch selection remains uncalibrated and current action fixtures are engineering labels rather than medicinal-chemistry trajectories. No activity, affinity, docking, synthesizability, novelty, or generalization conclusion is supported.

### Next Actions (Architect Stage 2)

1. Wait for a trained Stage-1 checkpoint, then register a separate Architect adapter/head training EXP using researcher-approved executable trajectory supervision and held-out splits.
2. Define and calibrate Stage-2C branch preference labels; report structural uniqueness and hard-gate rejection separately from model-prior scores.
3. Profile bounded RDKit candidate enumeration on larger molecules and add chemistry-aware pre-masks if enumeration latency becomes material.

### Related Experiments (Architect Stage 2)

- `EXP-007`: official TamGen artifact and 240/240 decoder mapping audit.
- `EXP-013`: completed Architect CUDA engineering smoke; no scientific-quality claim.

### Facts（Stage 4 旧入口门控追加）

- 交付审查确认旧 `InferencePipeline` 仍会无条件调用历史 `DiffusionGeometricRefiner`。新增默认关闭的 `refiner_checkpoint_validated` 门控：没有显式验证时不改坐标，并在 `MolecularState.generation_history` 写入 `checkpoint_not_validated`；旧类与显式兼容入口保留，没有静默删除。
- 共享工作区最终验证：WSL conda `molego` 中 `python -m compileall -q molego tests scripts/main.py scripts/run_stage4_smoke.py` 与 `python scripts/main.py design --help` 均退出码 0；全量 `pytest -q tests/` 为 **328 passed in 4.42s**。

## 2026-08-11

### Facts（Stage 1 Pocket2Mol-style 数据与训练准备）

- EXP-009 在完成 36 个 shard、4,608 个样本后因 WSL operation cancellation 中断；原有 shard 未删除。新增 resumable preprocessing 后，EXP-010 会逐 shard 反序列化验证、检查连续编号和重复 sample ID，再跳过已完成项并追加。
- EXP-010 completed：PDBbind 原始索引 19,037；按索引注释排除 covalent 或 incomplete ligand 的 1,148 个唯一条目后，loader 保留 17,889。最终 17,884 valid、5 个 RDKit SDF parse/sanitize 排除（`1lvk`、`2pll`、`3vjs`、`3vjt`、`4hrd`），共 140 shards、4,325,782,961 bytes。split 为 train 14,471、validation 1,852、test 1,561，按蛋白序列 hash 分组且集合无交叠。
- 处理后 pocket 保留“距 native ligand 任一重原子 10 Å 内的完整残基”，不再按配体中心裁固定盒，也不逐原子截断残基。口袋原子数 59–1,410（均值 551.04），残基数 7–178（均值 69.46），query 点 213–2,048（均值 1,548.70）。
- Stage 1 训练入口只读取版本化 manifest/schema；batch sampler 同时约束 padded atom/query 预算，并按 shard block 随机化以减少全局 shuffle 导致的重复大文件读取。配置声明的 `bf16-mixed` 现在真实映射到 BF16 autocast；BF16 不启用 FP16 GradScaler。Stage1 不再把未使用的 Stage2/3/评分模块提前搬到 GPU。
- EXP-015 在 RTX 5080、torch 2.11.0+cu128、完整 512 hidden × 8 layer InteractionWorldModel 上完成 5 warmup + 30 个真实训练 step、10 个验证 step及完整 train/validation 数据扫描。四 worker 主结果：5,639 train batches + 692 validation batches/epoch；train/validation compute-only 折算 407.07/18.99 s，data-only 扫描 187.66/108.23 s；中心估计 566.97 s/epoch、50 epoch 7.87 h，规划范围 7.16–11.03 h。峰值 CUDA allocated/reserved 为 3.69/9.28 GB。
- `num_workers=1` 对照中心估计 8.07 h，未优于四 worker，因此默认值保持 4。前两次不完整估算证据分别保留为 `stage1_timing_attempt1.json` / `attempt2.json`，最终主证据为 `results/EXP-015/stage1_timing.json`。
- WSL/NTFS 对 long-name path 存在间歇 negative-cache 现象；训练配置使用同一物理目录的稳定别名 `data/processed/PD9E98~1/`。`data/raw` 未编辑、删除或覆盖。
- 最终 `python -m compileall -q molego scripts tests` 退出码 0；全量 `pytest -q tests/` 为 **332 passed in 5.14s**。未执行 50 epoch 正式训练，未产生 Stage 1 checkpoint，未 commit/push。

### Interpretation（Stage 1）

- PDBbind 共晶配体提供“配体实际占据了哪里”与蛋白/配体几何关系。当前监督由 RDKit 化学特征和共晶几何生成，包括蛋白原子热点、相互作用类型、cavity occupancy、required ligand feature 与 anchor；因此启动 Stage 1 不要求先对所有复合物跑 Glide SP。Glide/docking 更适合作为后续 pose augmentation、decoy/negative mining 或独立评估，不能自动视为真值。
- 该模型学习的是 `protein pocket → ligand-compatible occupancy/interaction field` 的条件统计关系，不是结合自由能、活性或“药化学家为什么设计该配体”的因果解释。短测速中的 loss 来自随机初始化且仅更新几十步，不支持任何质量结论。
- 推理时仍由给定参考配体定义目标 pocket；参考配体不作为世界模型输入。无 current fragment 时，模型的 cavity anchor/required-feature 预测可供下游选择初始碎片位置；有 fragment 时，确定性 growth-side filter 只保留生长方向一侧的 query/residue，并用 widest-path/bottleneck 几何给出可通过半径。Stage 1 本身不生成最终分子，Stage 2/3 才消费这些约束进行规划与构象处理。
- 当前 interaction labels 是可审计的几何/规则弱监督，不能等同于量化能量分解；水桥、金属配位、质子化/互变异构体和晶体不确定性仍需后续专项校准。

### Next Actions（Stage 1）

1. 若接受 7.16–11.03 h 的计划窗口，先登记新的正式 EXP，再运行 50 epoch Stage 1；首个 epoch 后先核验 checkpoint、训练/验证 loss、GPU 内存和 wall time，再继续监测。
2. 正式训练完成后在 sequence-group test split 上评估 hotspot/occupancy/interaction calibration、空间命中率与口袋条件响应；不要只汇报训练 loss。
3. 将 Glide SP 保持为可选增强/外部对照；若引入，另登记数据版本、质子化/打分设置和失败率，避免把 docked pose 覆盖 native 共晶证据。

### Related Experiments（Stage 1）

- `EXP-008`：Pocket2Mol-style bounded real-data CUDA forward smoke。
- `EXP-009`：全库预处理中断，failed evidence 保留。
- `EXP-010`：从已验证 shard 恢复并完成全库预处理。
- `EXP-015`：真实 BF16 训练/验证 step 与数据流水线耗时估计；非正式训练、非科学质量结果。

### Decision（Agent 上下文与项目停止线）

- 研究者确认：`AGENTS.md` 只保留长期稳定的执行、证据、实验与安全规则；Dataset 状态、测试计数、当前 EXP 和里程碑等易变事实统一放入 `PROJECT.md`。
- `PROJECT.md` 的当前主线停止在正式 Stage 1 训练之前：EXP-010 作为全量数据准备证据，EXP-015 作为训练成本评估证据；二者均不等同于已启动或已完成 Stage 1 模型训练。
- 下一主线动作是研究者决定是否接受 EXP-015 的时间区间。作出明确决定前，不自动登记或启动正式 Stage 1 训练。

### Facts（2026-08-11 文档同步）

- 重写 `AGENTS.md`，移除会过期的 Dataset stub、固定测试数量和当前阶段描述，并保留 cu128、RDKit、分阶段冻结、EXP 落盘、raw/Completed 证据保护及真实验证规则。
- 重写 `PROJECT.md`，同步 EXP-010 的 17,884 valid / 5 excluded / 140 shards 与 EXP-015 的 7.87 h 中心估算、7.16–11.03 h 规划区间；Stage 2/4 明确标为工程支线，不改变主线未训练状态。
- 核对时 `results/EXP-010/preprocess_stage1.json`、`results/EXP-015/stage1_timing.json` 与 registry 均为 completed，且未发现正在运行的 preprocessing、timing 或正式训练进程。
- 文档校验检查 `AGENTS.md` 14 个、`PROJECT.md` 11 个相对链接，缺失为 0；两文件尾随空白为 0；关键数字与停止线检查通过。
- 本次只修改文档和追加研究日记；没有启动实验或训练，没有改动 registry、`data/raw` 或 Completed 结果，没有运行 pytest，也没有 commit/push。

### Facts（Glide XP / SEA 监督接线）

- 只读核查 `data/contact/HSD17B13_interaction_residue_atom_dataset_20260811.xlsx`：包含 10 个工作表；`Interaction_Events` 有 228,158 条事件，`Frame_Interaction_Counts` 有 351,036 条 frame-family 记录。工作簿说明 SEA 提供逐帧残基/原子相互作用，而 Glide XP CSV 是 pose 级评分项汇总，不天然给出残基级能量分解。
- 新增版本化 `glide-xp-v1` 数据契约、JSONL 到 Parquet 打包/校验 CLI、Stage 1 监督 overlay，以及 pose、原子、逐帧事件、显式零接触计数、机会位点和父子碎片动作的数据结构；未修改 `data/raw/**`。
- Stage 1 新增相互作用家族、SE(3) 等变方向、几何参数、局部 XP utility 及当前碎片 satisfaction/blocked 状态头；缺失标签按 mask 处理，不把未提供的配体角色特征伪装成监督。
- 推理协议升级为向后兼容的 1.2，Stage 1 可输出带类型、方向、几何、状态、可用半径与不确定性的 interaction opportunity；Stage 2 能保留目标 opportunity 和预期 typed state delta，但尚未训练完整父子碎片反事实模型。
- `design` 对 PDB/PDBQT 输入现在强制要求参考配体来定义口袋；参考配体只定义口袋，不被当作当前已占据碎片。`analyze-stage1` 可对当前碎片计算并报告增长侧机会、附近残基和路径瓶颈。
- 验证命令 `python -m compileall -q molego scripts tests`、Glide schema CLI、`scripts/main.py design --help` 与全量 `pytest -q tests` 均退出码 0；全量结果为 `352 passed in 4.48s`。
- 本次未登记 EXP、未导出真实 XP/SEA package、未运行 Glide/Desmond、未启动训练，也未 commit/push。

### Interpretation（Glide XP / SEA 监督边界）

- Glide `ScoreTerms` 应保留为 pose 级可加和评分项；只有来源明确的 atom-pair/residue-local attribution 才能作为局部 utility 标签，不能把总 GScore 复制到每个接触事件。
- SEA 的逐帧几何事件适合监督“何处、何种类型、何种构型会形成接触”以及接触频率；它们本身不是逐接触结合自由能。显式零接触帧用于区分“该帧检测过但未发生”和“数据缺失”。
- 当前最稳妥的数据策略不是先给全部 PDBbind 做 Glide SP，而是先用共晶 pose 做 XP score-in-place 加结构相互作用检测；XP redock 与轨迹监督分别保留独立 `pose_mode`，避免把采样偏差混入原生构象监督。
- EXP-010 的既有 shard 含配体坐标但不含配体角色特征，因此旧基线可训练口袋查询头，而 fragment-conditioned 状态损失会被正确屏蔽；该状态头需要 XP overlay 或新的配体角色 sidecar 才有真实监督。

### Next Actions（需研究者决策）

1. 先登记一个分层小样本 EXP，在匹配的 Schrödinger 环境中导出 native score-in-place、相互作用事件和显式零接触记录，验证映射覆盖率、失败率与局部 attribution 的真实可得性。
2. 试点通过后，再决定先训练 PDBbind 基线还是 XP/SEA 增强版；不建议在验证契约覆盖率前对全库运行昂贵 XP/轨迹流程。
3. 若要训练“加碎片后新建/保留/丢失哪些作用”，需后续建立真实父子 pose 对与 `fragment_actions` 监督；当前已完成协议和后端接线，但没有把预期效果冒充成已校准结果。

---

## 2026-08-15

### Today's Goal

在现有 MoLego 源码和同一个 `molego` conda 环境中实现首版
MoLego-AllAI：AI 单路负责提出与选择设计，MoLego 负责确定性重建、硬门槛、
固定姿态评分、药化报告与证据留存；不启动真实靶点或供应商 API 设计。

### Facts（实现）

- 开工前将包含研究者既有改动的完整工作树保存为 Git 基线
  `4a426547385337dd3b247da6543939a52b38dbee` 并推送到远端 `main`；未纳入
  未跟踪的 `data/contact/HSD17B13_interaction_residue_atom_dataset_20260811.xlsx`。
  后续功能开发位于 `feature/molego-allai`，尚未 commit/push。
- 在现有 `design` 入口增加 `--design-mode allai`，未建立独立项目或环境。
  协议升级到向后兼容的 1.3：响应有固定首尾码，proposal 恰好五个单步图动作，
  每个动作携带目标残基、目标坐标、方向和可选二面角；路径不安全 ID、未知残基、
  不完整字段和精确 reference 复制会被拒绝。
- 提示词输出完整 reference 结构、最多 15 个参考残基作用、独立 seed/current
  structure、文本碎片指导及口袋内完整残基的全部重原子坐标；发送给 AI 的空间数字
  统一保留两位小数。每轮一次 propose 和一次 decide，完成第四轮后可终止，最多
  八轮；五个候选全拒绝时可以保留当前分子继续。
- RDKit 动作执行器对带 1.3 placement hint 的路径保留父原子坐标，只放置和定向
  新原子；旧 learned planner 未带 hint 时保持既有构象行为。Stage 4 默认请求
  TargetDiff base-refine，但只有调用方注入带独立 SHA-256 验证的 backend 时才使用；
  否则记录 `backend_unavailable` 并回退受约束 MMFF94s/UFF。
- 新增 `PoseScoringBackend`：`vina_fixed` 只调用 `Vina.score()`，reference 与候选
  使用同一 receptor 和冻结 box；`glide_sp` 当前只返回
  `BACKEND_UNAVAILABLE`，不会静默回退。Meeko 负责配体 PDBQT，并提供裁剪蛋白
  receptor 准备接口；调用者也可提供同坐标框架 PDBQT。
- 候选报告包含 QED、官方 RDKit Contrib SA、同箱 fixed-pose Vina 与 reference
  delta、最多 10 个残基几何作用、力场能/有限参考应变、RDKit PAINS、Lipinski、
  Morgan radius-2/2048 Tanimoto 和 Lilly `iwdemerit` 组件原始证据。当前 conda 包
  不含完整多阶段 Lilly driver/query 资产，因此报告明确标记组件覆盖范围，不冒充
  完整 Lilly pipeline pass。
- transcript 保存 JSON/JSONL、每轮 prompt/response、候选 result/SDF/PDBQT/
  metrics、工具版本、耗时与 SHA-256；API key 只从环境变量读取且不写入请求日志。
- 最终 `python -m compileall -q molego scripts tests` 退出码 0；全量
  `pytest -q tests` 为 `388 passed in 5.84s`。此前一次全量回归出现 learned
  design Stage 4 兼容失败，原因是无 placement hint 的旧动作也保留了父坐标；修复
  为只对 AllAI placement contract 启用后，原测试和新增回归均通过。

### Facts（环境与 EXP）

- 依赖解析 dry-run 后，在原 `/opt/miniconda3/envs/molego` 中安装 Vina 1.2.7、
  Meeko 0.7.1、其运行时 Gemmi 0.7.5 与 conda-forge Lilly Medchem Rules 1.0.1；
  未创建新环境，torch 仍为 `2.11.0+cu128`、CUDA build `12.8`，RDKit 仍为
  `2026.03.4`。
- EXP-016 失败并保留：Meeko、Vina fixed `score()` 和 `iwdemerit` 单项均成功，
  但脚本误用 Python distribution metadata 查询 conda-only Lilly 包，导致聚合版本
  检查为 false。未覆盖其任何结果。
- 修正为读取 `conda-meta` 后，以新编号运行 EXP-017，退出码 0；
  `results/EXP-017/smoke_allai_toolchain.json` 的七项工程检查全部为 true，环境在
  smoke 前后不变。合成 fixture 的 Vina 值 `0.536` 仅证明固定姿态调用可执行，
  不是 docking accuracy、亲和力、活性或分子质量证据。

### Interpretation

- AllAI 首版已经覆盖“文本化口袋上下文 → 五个单步动作 → 确定性重建/硬拒绝 →
  固定姿态与药化证据 → AI 单路选择”的工程闭环，但没有验证任何真实 provider 的
  输出稳定性、真实口袋上的设计有效性或评分与实验亲和力的一致性。
- reference 的作用是定义几何与同箱比较基线，不是 seed。禁止精确复制与报告
  Tanimoto 可以降低直接复写风险，但不能证明 scaffold novelty、专利自由实施或
  选择性；这些仍需独立评价。
- Vina fixed score 避免把 redocking 采样差异混入逐轮比较，但它仍是经验评分函数。
  后续 Glide SP 接线、完整 Lilly pipeline、真实 TargetDiff checkpoint 和真实 AI
  provider 都应分别保留来源、版本和失败证据。

### Next Actions（需研究者决策）

1. 若要开始真实 AllAI 设计，先指定靶点、reference/seed 角色、目标文本、允许片段、
   receptor 准备策略和验收口径，再登记新的 EXP；不要复用 EXP-016/017。
2. 决定是否提供并验证真实 TargetDiff base checkpoint/model 与独立 SHA-256；在此
   之前保留当前明确的 RDKit fallback。
3. 若要求“完整 Lilly Rules pass”或 Glide SP 排名，分别配置官方多阶段 Lilly
   query 资产与授权的 Schrödinger backend，并用新 EXP 验证，不能把当前组件 smoke
   或 Vina 结果替代它们。

---

## 2026-08-21

### Today's Goal

补齐 MoLego-AllAI 从 AI 碎片动作到新分子构建之间的 Stage 3 协作：新结构必须先通过
现有确定性硬约束，才允许进入 Stage 4、PDBQT 准备和固定姿态评分。

### Facts

- 核对发现此前 AllAI 在 `MolecularActionExecutor` 完成 RDKit 构建后直接调用
  `Stage4StructureRefiner`。构建器本身会 sanitize 和检查图操作，Stage 4 也有自身几何
  门槛，但 AllAI 没有显式调用 learned design 已使用的 Stage 3
  `EvaluationScheduler` / `GeometryConstraintTool`，因此原描述只实现了一半。
- 先增加失败回归：一个键长为 5 Å 的已构建候选会触发 Stage 4，且 Stage 3 工具结果
  不包含具体违规。修复前两个测试均失败，分别表现为 Stage 4 禁止调用断言触发和
  `ToolResult.details` 为空。
- AllAI 现在在 build 成功后强制运行 required `RDKitStructureTool` 与
  `GeometryConstraintTool`。Stage 3 拒绝统一标记
  `STAGE3_HARD_CONSTRAINT_REJECTED`，并在候选报告中保留工具版本、测量、通过/总检查数
  与违规明细；拒绝候选不会调用 Stage 4、Meeko、Vina 或药化评价。Stage 3 通过证据
  会保留在后续所有候选报告中。
- CLI 使用现有 Hydra `constraint` 配置构建 `GeometryEnergyConstraintEngine`；未新建
  第二套阈值。实测读取的关键默认值为键长 0.8–2.0 Å、非键碰撞阈值 1.5 Å。
- 接入时发现协议用 `4` 表示芳香键，而旧价态检查将其当作四键累加，导致合理芳香环
  被误拒绝。新增失败回归后将芳香键价态贡献修正为 1.5；其他 Stage 3 门槛未改变。
- proposal 提示词新增 Stage 3 约束说明，明确 `target_xyz` 必须与 `parent_atom` 形成
  合理新键并避免分子内碰撞，同时继续保证输出契约是提示词最后一行。
- `python -m compileall -q molego scripts tests` 与 `python scripts/main.py design --help`
  均退出码 0；全量 `pytest -q tests` 为 `399 passed in 5.78s`。本次只运行普通测试和
  只读配置检查，没有正式推理、环境 smoke、训练或新 EXP。

### Interpretation

- 当前真实顺序是“AI 动作 → RDKit build/sanitize → Stage 3 required gate → Stage 4
  TargetDiff/RDKit 精修 → Meeko → fixed-pose Vina/药化报告”。Stage 4 不再承担本应由
  Stage 3 完成的第一道结构合理性筛选。
- Stage 3 仍是确定性工程门槛，不证明候选可合成、稳定结合或具有实验活性；固定姿态
  Vina 和药化指标的科学边界保持不变。

### Next Actions（需研究者决策）

1. 首个真实 AllAI 靶点 EXP 前，研究者仍需指定 receptor 准备、reference/seed、目标、
   允许碎片和验收口径。
2. 若未来希望 Stage 3 不只拒绝、还主动给 AI 提供可行键长/可用空间建议，应单独设计
   版本化 action-feasibility contract；本次没有把确定性门槛扩展成新的生成策略。

### Facts（MoLego provider 对话 smoke 接线）

- 研究者明确该第三方 API 只用于 MoLego 测试，不用于改变当前 Codex/Agent provider。
  API key 未写入仓库、命令、实验配置或日志；本次实现只从
  `MOLEGO_ALLAI_API_KEY` 进程环境读取。聊天中曾暴露的 key 应在测试后轮换。
- 现有 AllAI episode 仍由调用方在每次 prompt 中携带完整 branch-local history，保持
  单活动分支与 `store=false`；没有把首版运行时静默改成依赖供应商状态。
- 新增 opt-in Responses lineage 元数据、HTTP `previous_response_id` 能力、Responses
  WebSocket 多 lane transport 和合成 conformance runner。测试拓扑为 root 与
  independent 两个对话、root 同时分叉 A/B、A/B 各继续一轮；硬检查 root 继承、自己
  branch token 继承以及兄弟 token 不可见。
- provider smoke 固定请求 `gpt-5.6-luna`、`reasoning.effort=max`、strict JSON schema、
  `store=false` 和 `max_output_tokens=2048`；证据只保留 token/response ID 的 SHA-256、
  provider 回显模型与 effective effort、usage 和净化请求元数据，不保存原始 prompt、
  token、response ID 或 provider 错误消息。
- 新增离线回归先失败后修复；当前相关集合为 `19 passed in 0.57s`。在原
  `/opt/miniconda3/envs/molego` 中以 `pip --no-deps` 安装 `websockets 17.0.1`，未创建
  新环境，也未触发依赖解析替换 torch。
- 完成代码后全量 `pytest -q tests` 为 `407 passed in 5.66s`，`compileall`、provider
  runner `--help`、`git diff --check` 均退出码 0；仓库文本密钥模式扫描命中 0。
- EXP-018 已以 planned 登记且编号无冲突；由于本机 MoLego 进程和指定凭据文件均尚无
  可读取的 `MOLEGO_ALLAI_API_KEY`/`OPENAI_API_KEY` 字段，尚未创建 `results/EXP-018/`、
  尚未发出真实 provider 请求，也没有 HTTP/WebSocket 兼容性结论。

### Interpretation（Provider smoke 边界）

- provider conformance 与 AllAI 多分支产品语义是两层问题：前者验证 wire、状态继承与
  lane 隔离；后者仍需后续把分支生命周期、预算、Stage 3/4 结果和 transcript 恢复
  语义接入 episode，不能因 smoke 通过就声称多分支药物设计已完成。
- `reasoning.effort=max` 是研究者指定的测试设置，不自动证明更高设计质量；真实设计前
  仍需对质量、延迟、token 成本和结构化输出稳定性做目标相关评估。

### Next Actions（Provider smoke）

1. 研究者在本机安全设置凭据字段或进程环境后，运行已登记 EXP-018；无需也不应再次在
   对话中发送 key。
2. 若 EXP-018 任一握手、模型、reasoning、上下文或隔离检查失败，保留失败结果并申请
   新 EXP 重试，不覆盖本次 evidence。
3. 只有 provider conformance 通过且研究者决定启用多活动分支后，才另做 episode 层的
   分支预算、恢复和 Stage 3/4 端到端实现；EXP-018 不承担该科学/产品结论。

### Facts（EXP-018 Provider smoke 失败对账）

- `EXP-018` 于 2026-08-21 18:10 CST 在现有 `molego` 环境正式运行。凭据由仓库外
  auth JSON 注入，结果只记录 `credential_source=local_auth_json`，未保存凭据值或本地路径。
- 首个 HTTP Responses POST 返回 403，runner 真实退出码为 1；8 项确定性检查均未开始，
  WebSocket、父响应分叉和支路延续未执行。`results/EXP-018/` 已作为失败证据保留，未生成
  或对接任何分子。
- 失败前后环境一致：Python 3.12.13、torch 2.11.0+cu128、CUDA 12.8 可用、
  websockets 17.0.1。另行只读诊断显示同一凭据可读取模型目录且存在精确的
  `gpt-5.6-luna`；该事实只缩小了故障范围，不证明 Responses POST 或 WebSocket 兼容。

### Interpretation（EXP-018）

- 当前最小可验证假设是请求过滤层拒绝 Python 默认 User-Agent；transport 尚未显式设置
  User-Agent。必须先用离线回归固定 HTTP/WebSocket 请求头，再以新 EXP 重试，不能覆盖
  EXP-018 或把模型目录可读解释为完整 API 可用。

### Next Actions（EXP-018）

1. 为 HTTP 与 WebSocket transport 增加校验过的显式 User-Agent，并运行定向及全量回归。
2. 申请新 EXP 进行 provider conformance 重试；成功前不启动真实口袋生成。

### Facts（EXP-019 Provider smoke 重试失败）

- `EXP-019` 于 2026-08-21 18:24:41–18:24:49 CST 在同一 `molego` 环境运行。
  显式 `MoLego/0.1` User-Agent 后，HTTP Responses strict-schema 调用已完成；随后
  WebSocket 收包抛出 `ConnectionClosedError(code=1011)`，真实退出码为 1。
- 聚合的 8 项 conformance 检查只在全部七个 response 返回后计算，因此结果中的空
  `checks` 不能解释为 8 项具体检查均执行失败。WebSocket 分叉/延续尚未得到结果。
- 运行前后环境快照一致，凭据未写入证据；没有发送蛋白、配体或口袋，没有生成、重建、
  评分或对接分子。`results/EXP-019/` 保留为失败证据。

### Interpretation（EXP-019）

- HTTP 从 403 变为完成，支持“显式 User-Agent 修复了 HTTP 请求过滤兼容性”。
- 当前 Responses WebSocket 实现在 `response.create` 顶层加入了本地 `stream_id` 并允许
  多路同时 in-flight；官方 Responses WebSocket 说明使用与 HTTP 同形的请求 body 和
  `previous_response_id`，client-event schema 未列出该 `stream_id`。结合 1011 时点，
  非标准 wire multiplex 是当前最可信、但尚未被 provider 重试验证的根因假设。

### Next Actions（EXP-019）

1. 以离线回归固定标准 wire：不发送 `stream_id`，同一 socket 一次只允许一个 response；
   lane ID 仅在本地审计使用。
2. 在同一连接内顺序运行 root、independent、branch A/B 与各自 follow-up，仍用
   `previous_response_id` 验证真正的上下文分叉；另开 EXP 重试。

### Facts（EXP-020 标准顺序 lineage 重试失败）

- `EXP-020` 于 2026-08-21 18:33:08–18:33:16 CST 运行。请求已去除 wire
  `stream_id`，且单 socket 只允许一个 in-flight response；HTTP structured response
  完成后，首个 WebSocket response 收包仍抛出 `ConnectionClosedError(code=1011)`，
  runner 退出码 1。
- 环境前后快照一致，凭据未落盘；未发送蛋白、配体或口袋，未进行生成、重建或 docking。
- 只读检查本机 `D:\CodexCLI\codex.exe`（`codex-cli 0.145.0`）的实现字符串，发现
  Responses WebSocket 明确使用 `OpenAI-Beta` header，值为
  `responses_websockets=2026-02-06`。MoLego 当前握手只发送 Authorization 与 User-Agent。

### Interpretation（EXP-020）

- “非标准 wire `stream_id` 是 1011 的充分根因”已被本次结果否定；标准顺序 lineage
  仍应保留，因为它匹配 Responses client-event 契约并避免无法关联的并发 event。
- 缺失的版本化 beta 握手 header 是目前唯一从实际可工作的本机客户端识别出的具体差异；
  它仍需新 EXP 验证，不能在运行前宣称已解决 provider WebSocket。

### Next Actions（EXP-020）

1. 先用离线测试固定 `OpenAI-Beta: responses_websockets=2026-02-06`，并校验配置值不能
   包含控制字符或 header injection。
2. 另开 EXP 重试完整 1 HTTP + 6 WebSocket lineage conformance；成功前不运行真实口袋。

### Facts（AllAI Stage4-off 与批次运行时）

- 在 `feature/molego-allai` 上建立五个增量保存点：`3ed11d0` 为单路 AllAI 基线，
  `664895a` 为 DiffDynamic 安全选择器，`c00e206` 为 Stage 4 跳过与终态门槛，
  `07a1225` 为有界唯一批次，`b45c880` 为本地 auth JSON 安全注入。`data/contact/`
  始终未跟踪、未提交。多次推送均因本机到 `github.com:443` 连接重置失败，本地提交完整保留。
- 继续使用原 `/opt/miniconda3/envs/molego`；仅以 `pip --no-deps` 增加 `lmdb 2.3.0`，
  并同步 `environment.yml`、`requirements.txt` 与 `pyproject.toml`。没有创建新环境，
  没有替换 torch/CUDA/RDKit。
- DiffDynamic selector 用 `weights_only=True` 读取 split，只读 LMDB 键序列，不反序列化
  LMDB 值；`index.pkl` 使用禁止任何 global/class 的受限 unpickler；最终 PDB/SDF 必须位于
  raw root 内。映射 provenance 哈希 split/index/LMDB 键序列和选中文件，不扫描 4.06 GB
  LMDB 值区。真实 `E:\DiffDynamic\data` 尚未按 EXP 运行。
- AllAI 默认 `stage4_enabled=false`。Stage 3 的 RDKit/几何/能量检查与重建通过后，坐标直接
  进入 Meeko 和 fixed-pose Vina；报告明确记录 Stage 4 `SKIPPED`、
  `disabled_by_run_policy`、`called=false`。历史显式 Stage 4 分支保留并有回归测试。
- 中间候选只要结构、Meeko 和评分成功就可继续生长；最终接纳同时要求非空、非 reference
  精确复制、Vina 严格优于 reference、QED > 0.2、normalized SA > 0.2、PAINS=0、
  Lipinski violations < 1、Lilly 成功且 `iwdemerit <= 100`。每项保存
  `actual/operator/threshold/pass` 和稳定失败码。未达标终止会被覆盖为继续；第 8 轮仍
  未达标则 episode 失败，不能把半成品计入批次。
- 新批次层顺序运行独立单路 episode，将已接纳 canonical isomeric SMILES 注入下一次禁用表，
  同时由代码做批内精确去重。manifest 原子写入、输入/配置指纹不可变、episode 目录不可覆盖；
  默认上限 20 episodes、240 次含重试的 provider wire attempts 和 8 小时。seed 42/43
  进入提示词与 provenance，但不宣称第三方 provider 完全可复现。
- 相关测试按 TDD 先失败后修复；实现批次与 CLI 后全量回归为 `432 passed in 5.68s`。
  随后新增 auth runner 测试，最终全量回归为 `434 passed in 6.04s`；`compileall`、
  `design --help` 和 provider runner `--help` 同次命令均退出码 0。
- `%USERPROFILE%/.codex/auth.json` 的 `OPENAI_API_KEY` 只做非空布尔前置检查，结果为空。
  没有读取/回显值、没有从聊天复制凭据、没有创建 `results/EXP-018/`，也没有发送真实
  provider 请求。EXP-018 保持 Planned。

### Interpretation（当前证据边界）

- 代码已经覆盖“AI 选片段 → Stage 3 合理重建 → fixed-pose/药化反馈 → AI 继续或终止 →
  唯一分子批次恢复”的工程闭环，但尚未证明第三方模型能稳定给出可执行动作，也没有任何
  真实 `test[0]` 分子、亲和力、活性、选择性或可合成性结论。
- Stage 4 关闭把责任边界收敛到当前已测试的 Stage 3 重建；这避免未验证 TargetDiff/RDKit
  Stage 4 改写 AI 新增结构，但不等于 Stage 3 坐标具有实验准确性。fixed-pose Vina 的
  “优于 reference”只是同一冻结盒中的评分函数门槛。
- 批内唯一只排除 canonical isomeric SMILES 精确重复；它不证明 scaffold novelty、专利自由、
  化学空间多样性或跨批稳定性。两个 10 分子批次完成后仍需单独报告跨批重叠。

### Next Actions（已授权但被凭据前置阻塞）

1. 研究者只在本机 `%USERPROFILE%/.codex/auth.json` 中设置非空 `OPENAI_API_KEY`，不要把
   key 再发到聊天；旧聊天中暴露的 key 应在测试后轮换。
2. 运行 EXP-018 合成文本 HTTP/WebSocket conformance；任何失败保留证据并使用新 EXP 重试。
3. EXP-018 通过后，依次为 DiffDynamic `test[0]` 映射、第一个达标分子、seed 42 的 10 个
   唯一分子和 seed 43 的 10 个唯一分子登记独立 EXP；不得预占编号或覆盖失败结果。
