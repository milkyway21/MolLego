# MoLego-AllAI 设计规格

状态：实现规格（2026-08-21，补入显式 Stage 3 gate）

## 目标与非目标

MoLego-AllAI 是现有 `molego design` 的一条可选执行路径。AI 负责逐轮提出并选择分子编辑；MoLego 仍负责确定性的口袋裁剪、化学图执行、三维重建/精修、固定姿态评分、药化规则和证据留存。

首版不训练或调用 Stage 1/2/3 权重，不宣称 Vina 分数等于真实亲和力，不实现 Glide SP，不运行真实供应商 API 或真实靶点设计。TargetDiff 只在已有适配器通过验证时使用，否则显式回退到 RDKit 约束力场。

## 入口与输入

```text
python scripts/main.py --exp-id EXP-XXX design \
  --design-mode allai \
  --pocket-pdb pocket.pdb \
  --reference-ligand reference.sdf \
  --objective-mode reference_druglike \
  --episode-id allai-001 \
  --ai-model PROVIDER_MODEL
```

AllAI 不要求 checkpoint，但正式运行必须先登记 `EXP-XXX`。`--allai-mock` 只用于确定性工程测试，并会明确标记为非科学结果；真实供应商模式需要 `--ai-model`，API key 仅从 `--ai-api-key-env` 指向的环境变量读取。可选输入包括独立的 seed/initial molecule、匹配坐标系的 receptor PDBQT、自定义目标文本和可用碎片类型文本。reference 与 seed 是不同角色：reference 只提供姿态、基线和相互作用证据；seed 是当前分子。没有 seed 时，第一步必须放置一个片段。

供应商地址默认要求 HTTPS；本机 `localhost`/loopback 服务可用 HTTP。非本机明文 HTTP 必须显式传入 `--ai-allow-insecure-http`，因为 API key 和口袋上下文会发送到该地址。发送给 AI 的候选视图会移除本地文件路径、原始工具错误和文件指纹；这些细节仍只保留在本地 episode 证据中。

## 结构化上下文

- 使用现有 Pocket2Mol 语义：距参考配体 10 Å 内命中的完整残基。
- 提示词包含口袋内每个残基的质心，以及每个重原子的 atom name 与 xyz。
- 提示词坐标单位为 Å，固定保留两位小数；内部对象和产物保留完整精度。
- 参考相互作用最多 15 个残基；候选相互作用最多 10 个残基。
- “强作用”仅指按现有几何注释的确定性分数排序后的前三项，不是 Vina 残基能量分解。
- 参考 canonical isomeric SMILES 的精确复制被硬拒绝。Morgan radius=2、2048 bit Tanimoto 仅报告，不设自动阈值。

## AI 对话协议

协议版本为 `1.3`。每个响应是单一 JSON 对象，并同时满足首尾标记：

```json
{
  "decision_start": "MOLEGO_ALLAI_DECISION_BEGIN_V1",
  "...": "...",
  "decision_end": "MOLEGO_ALLAI_DECISION_END_V1"
}
```

每轮严格两次调用：

1. `PROPOSE`：恰好返回 5 个候选，每个候选只能描述一次图编辑（放置首片段、连接片段、闭环、换原子、共边融合或螺环连接）。编辑必须给出图索引、片段 SMILES、目标残基、目标 xyz、方向与可选二面角。
2. MoLego 对全部 5 个候选依次执行图构建、Stage 3 硬约束、Stage 4 精修和评分。
3. `DECIDE`：AI 选择继续/终止某一候选；若五个候选全部被硬拒绝，则保留当前分子继续，或在满足最少轮数后终止当前分子。

前 3 轮禁止终止；完成第 4 轮评估后 AI 可终止；第 8 轮仍未终止时系统自动以当前分子结束。首版只有一个活动分支，但 transcript 保存 branch id、parent branch id 和分支局部历史，为后续多分支保留边界。无 provider conversation id，OpenAI-compatible 请求固定 `store=false`。

每个提示词的最后部分必须是完整输出契约。一次响应格式错误时允许一次有界重试；仍失败则当前轮失败。

### Provider 对话能力 smoke

真实 AllAI episode 仍保持上述“调用方携带完整 branch-local history、单活动分支、无 provider conversation id”的确定性默认值。为了在扩展 episode 多分支之前独立验证供应商协议，源码另提供 `scripts/run_allai_provider_conversation_smoke.py`：它使用 1 次 HTTP Responses strict-schema 调用和同一 WebSocket 上的 6 次 `response.create`，验证两个独立 lane、同一父 `previous_response_id` 分叉为 A/B、两条支路各自继续一轮及兄弟支路隔离。

该 smoke 只发送确定性合成文本 token，不发送蛋白、配体、口袋坐标、AllAI 设计 prompt 或项目文件；`store=false`，原始 token、response ID、prompt 和 provider 错误消息均不落盘，只保存检查布尔值、SHA-256、provider 回显模型/有效 reasoning effort、token usage 与净化后的请求元数据。它是 provider wire conformance 证据，不会把首版 episode 自动改成多分支，也不是药物设计或科学质量验证。

## 构建、精修与硬门槛

父分子的已有原子坐标保持不变；只为新增原子生成并对齐坐标，不能重新嵌入整个父分子。执行顺序：RDKit 图编辑与 sanitize → 放置新增坐标 → **Stage 3 必选硬门槛** → 已验证 TargetDiff base-refine（可选）→ 受约束 MMFF94s/UFF → RDKit 拓扑、芳香性和立体化学复核。

Stage 3 与 learned design 路径复用同一个 `EvaluationScheduler`、`RDKitStructureTool` 和 `GeometryConstraintTool`，并从现有 Hydra `constraint` 配置读取阈值。它在 Stage 4 之前检查 RDKit 可解析性、价态、键长、非键空间碰撞、构象能和应变能；任何 required tool 失败或拒绝都会产生 `STAGE3_HARD_CONSTRAINT_REJECTED`，此候选不进入 TargetDiff/RDKit 精修、Meeko、Vina 或药化评价。Stage 3 通过/拒绝状态、工具版本、测量值、检查数和违规明细都进入候选报告并返回 AI。

下列情况硬拒绝候选：响应/动作协议无效、RDKit 解析或 sanitize 失败、拓扑/立体化学/几何硬门槛失败、精确复制 reference、固定姿态评分后端不可用或评分失败、候选越出冻结评分盒。TargetDiff 不可用或失败仅触发显式回退。

## 固定姿态评分

后端接口区分 `FIXED_SCORE` 与未来 `REDOCK`。AllAI 首版只允许 `FIXED_SCORE`：同一 receptor、同一冻结 box，对 reference 与候选调用 `Vina.score()`；禁止调用 `dock()` 或 `optimize()`。默认 box 取参考配体包围盒中心，每轴大小为 `max(20 Å, span + 12 Å)`，整轮冻结。

优先使用调用者提供且坐标框架匹配的 receptor PDBQT；否则使用 Meeko 从裁剪 PDB 自动准备。配体 PDBQT 也由 Meeko 生成，禁止沿用历史手写 PDBQT。

`glide_sp` 作为同一接口的占位后端。未配置时返回 `BACKEND_UNAVAILABLE`，不得静默改用 Vina。

## 候选报告

每个候选向 AI 返回完整重建结构和以下可审计字段：Stage 3 硬门槛结果及具体违规；QED；SA 1–10（越低越好）及 `(10-SA)/9` 归一化值；固定姿态 Vina 分数和相对 reference 的 delta；最多 10 个残基互作并标记几何前三；力场、构象能和有限参考应变；Lilly 官方 `iwdemerit` 组件的 demerit/reason 与覆盖范围标记；RDKit PAINS；Lipinski 四项及违反数。当前 conda 包不包含完整多阶段 Lilly 查询资产，因此不得把该组件结果表述为完整 Lilly pipeline pass。

PAINS、Lilly、Lipinski、QED、SA 和 Vina delta 均为报告项，不自动替 AI 选择，也不自动产生“亲和力更强”的科学结论。外部 Lilly 工具不可用时必须报告 unavailable/failed，不能用启发式结果冒充。

## 产物与隐私

episode 目录保存 JSON/JSONL transcript、每轮 prompt/response、候选 SDF/PDBQT/metrics、工具版本/耗时、输入和产物哈希。不得保存 API key。正式运行只写已登记 `results/EXP-XXX/`；单元测试使用临时目录。

## 验收

- 协议 1.0–1.2 可读，1.3 严格验证标记、恰好 5 个单步动作与放置信息。
- 提示词确定性输出全部口袋重原子、两位小数，且输出契约位于末尾。
- 既有坐标在编辑后保持，首片段/连接/融合/螺环均有测试。
- Stage 3 拒绝发生在 Stage 4、PDBQT 和评分之前；通过证据随所有后续候选结果保留。
- mock 后端证明 fixed-score 路径不调用 docking/optimization；Glide 不可用显式失败。
- mock AI 完成至少 4 轮、每轮恰好两次调用、单活动分支、最多 8 轮。
- 统一 `molego` 环境完成一次已登记的非科学 Vina/Meeko/Lilly 工具链 smoke。
