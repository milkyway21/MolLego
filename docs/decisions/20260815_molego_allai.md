# ADR：MoLego-AllAI 作为现有设计管线的受控分支

- 日期：2026-08-15
- 状态：Implemented（工程验证；无真实设计 EXP）

## 决策

在现有 `molego design`、设计协议、构建器、Stage 4 精修器与 affinity 包上增加 `allai` 模式，不建立独立工程或独立 conda 环境。首版使用单活动分支和两阶段 AI 对话，同时保留 branch-local history。

AI 碎片动作经 RDKit 构建后必须先通过现有 Stage 3 `EvaluationScheduler` 的 required `RDKitStructureTool` 与 `GeometryConstraintTool`，才允许进入 Stage 4。Stage 3 不能由 AI 关闭或覆盖，违规证据作为结构化候选报告返回。

固定姿态排名通过统一 `PoseScoringBackend` 完成：当前实现 `vina_fixed`，预留 `glide_sp`。未实现的后端必须显式返回 `BACKEND_UNAVAILABLE`。Vina 使用 Meeko PDBQT 与 `score()`，不重对接。

## 原因

这条路径能在训练模型尚未形成正式 checkpoint 时验证完整的科研决策闭环，同时复用 MoLego 已有的化学硬约束、证据协议与 TargetDiff/RDKit 精修边界。单步编辑让失败可定位，也避免 AI 直接返回无法审计的整分子跳跃。

## 后果

- 协议当前版本升级为 1.3，但继续读取 1.0–1.2。
- AI 只做候选设计和选择；确定性失败不能被 AI 覆盖。
- Stage 3 是 build 后、Stage 4 前的必选硬门槛；拒绝候选不会进入精修和评分。
- Vina 数值只能表述为同盒固定姿态 score，不作为实验亲和力结论。
- 真实目标运行仍需另行登记 EXP 并由研究者确认科学目标和验收阈值。
