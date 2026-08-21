# EXP-018 MoLego-AllAI Provider Conversation Smoke

## Objective

- 本次实验要回答的具体问题：指定第三方 Responses API 是否能被 MoLego 的现有 HTTP structured-output 路径调用，并能在一个 WebSocket 连接中维持两个独立对话、从同一父 response 分叉 A/B 两支、在每支继续一轮且不发生兄弟支路上下文泄漏。
- 与基线或前一次实验的关系：EXP-017 只验证本机 Vina/Meeko/Lilly 工具链；本实验是首个真实 provider 协议 smoke，不运行真实靶点、AllAI 分子设计、Stage 3、Stage 4 或 docking。
- 成功标准：1 次 HTTP Responses strict-schema 调用和 6 次 WebSocket Responses 调用全部完成；`http_responses_structured_output`、`websocket_independent_conversations`、`websocket_parent_context_inherited`、`websocket_parent_forked_twice`、`websocket_branch_followup_context`、`websocket_branch_isolation` 六项上下文检查以及 provider 回显模型匹配 `gpt-5.6-luna`、七次 effective reasoning effort 均为 `max` 两项检查全部为 true；请求/证据中不保存 API key、原始 response ID 或原始 provider 错误消息。
- 失败标准：认证、模型、HTTP Responses、WebSocket 握手、strict schema、`previous_response_id`、`stream_id` 分流或任一上下文/隔离检查失败；失败证据保留，重试必须使用新 EXP。

## Status

- Status: Planned
- Success flag: Pending

## Date

- Start: TBD
- End: TBD

## Code

- Repository: MolLego
- Branch: `feature/molego-allai`
- Commit: `b45c880` implementation baseline; actual launch HEAD is captured by `run_metadata.json`.
- Uncommitted changes at launch: Yes；AllAI 功能分支尚未提交，并包含本 provider smoke 实现。正式运行 metadata 将保存 dirty 状态与 tracked diff/status SHA-256；不覆盖用户的 `data/contact/` 未跟踪文件。

## Data

- Dataset: 无；仅使用确定性合成文本 token。
- Data version: `synthetic-provider-context-probe-v1`
- Data manifest: n/a
- Checksum: 运行时仅保存三个合成 token 的 SHA-256，不保存 token 原文。
- Access or privacy constraints: 不发送蛋白、配体、口袋坐标、真实设计提示词或项目文件；API key 只从 `MOLEGO_ALLAI_API_KEY` 进程环境读取，不写入仓库、命令、结果或日志。

## Environment

- Operating system: WSL2 Ubuntu（Windows 工作区 `/mnt/d/MolLego`）
- Python: 现有 `/opt/miniconda3/envs/molego` 的 Python 3.12
- CUDA / accelerator: 保持既有 torch cu128；本协议 smoke 不使用 GPU 计算
- Environment file: `environments/environment.yml`
- Hardware: 本机；WebSocket 客户端使用项目已有依赖声明 `websockets>=12,<18`

## Configuration

- Config: `configs/experiments/exp_018_allai_provider_conversation_smoke.yaml`
- Seed: 42
- Important overrides: `model=gpt-5.6-luna`、`reasoning.effort=max`、`wire_api=responses`、`store=false`、`max_output_tokens=2048`；禁用 Chat Completions fallback。

## Command

```bash
# 在现有 molego 环境中；凭据由父进程安全注入且不回显
python scripts/run_allai_provider_conversation_smoke.py \
  --exp-id EXP-018 \
  --auth-json /mnt/c/Users/Windows11/.codex/auth.json
```

## Outputs

- Output path: `results/EXP-018/`
- Log path: `results/EXP-018/logs/`
- Checkpoint path: n/a
- Figure / table path: n/a

## Main Results

| Metric | Value | Unit / definition | Notes |
|---|---:|---|---|
| Provider conformance checks | Pending | 8 deterministic booleans | 6 项上下文 + 模型 + reasoning，必须全部 true |
| Structured responses | Pending | 1 HTTP + 6 WebSocket | 仅合成文本 |
| Scientific result | false | fixed boundary | 不支持活性、亲和力或分子质量结论 |

## Exceptions

- 2026-08-21 preflight（未启动 EXP）：本机 auth JSON 存在，但 `OPENAI_API_KEY` 字段为空。runner 在创建 `results/EXP-018/` 前失败关闭；没有发送 provider 请求，也没有生成或覆盖实验结果。研究者应只在本机凭据文件中设置非空值，不要把密钥再次发送到聊天或命令行。

- 运行前本机进程尚未检测到 `MOLEGO_ALLAI_API_KEY`；只有凭据在 MoLego 进程边界可读后才启动正式 run。

## Conclusion

- 已观察到的事实：Pending。
- 本次实验是否回答了 Objective：Pending。
- 结论的证据边界：只回答该 provider 在本次时间点的 Responses HTTP/WebSocket 对话协议兼容性，不是可用性 SLA，也不验证真实 AllAI 药物设计质量。

## Next Action

- 下一次实验编号（如已分配）：未分配；若本次失败，重试必须申请新 EXP。
- 需要先解决的问题：将用户授权的 API key 安全暴露为 MoLego 运行进程的 `MOLEGO_ALLAI_API_KEY`，不得再次把 key 写入聊天、命令或仓库。

## Related Records

- Related experiment: `EXP-017`
- Related research diary: `RESEARCH_DIARY.md#2026-08-21`
- Related issue / task: MoLego-AllAI provider branching/context conformance
