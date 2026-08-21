# EXP-018 MoLego-AllAI Provider Conversation Smoke

## Objective

- 本次实验要回答的具体问题：指定第三方 Responses API 是否能被 MoLego 的现有 HTTP structured-output 路径调用，并能在一个 WebSocket 连接中维持两个独立对话、从同一父 response 分叉 A/B 两支、在每支继续一轮且不发生兄弟支路上下文泄漏。
- 与基线或前一次实验的关系：EXP-017 只验证本机 Vina/Meeko/Lilly 工具链；本实验是首个真实 provider 协议 smoke，不运行真实靶点、AllAI 分子设计、Stage 3、Stage 4 或 docking。
- 成功标准：1 次 HTTP Responses strict-schema 调用和 6 次 WebSocket Responses 调用全部完成；`http_responses_structured_output`、`websocket_independent_conversations`、`websocket_parent_context_inherited`、`websocket_parent_forked_twice`、`websocket_branch_followup_context`、`websocket_branch_isolation` 六项上下文检查以及 provider 回显模型匹配 `gpt-5.6-luna`、七次 effective reasoning effort 均为 `max` 两项检查全部为 true；请求/证据中不保存 API key、原始 response ID 或原始 provider 错误消息。
- 失败标准：认证、模型、HTTP Responses、WebSocket 握手、strict schema、`previous_response_id`、`stream_id` 分流或任一上下文/隔离检查失败；失败证据保留，重试必须使用新 EXP。

## Status

- Status: Failed
- Success flag: No

## Date

- Start: 2026-08-21 18:10:30 CST
- End: 2026-08-21 18:10:30 CST

## Code

- Repository: MolLego
- Branch: `feature/molego-allai`
- Commit: `211dd182f4c282556952d6acc3cd6da96dc42747`（以 `run_metadata.json` 为准）。
- Uncommitted changes at launch: Yes；`run_metadata.json` 保存了 status/tracked diff SHA-256。未跟踪的 `data/contact/` 未纳入实验或修改。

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
| Provider conformance checks | 0 / 8 completed | 8 deterministic booleans | 首个 HTTP POST 即失败，不能把未执行项记为 false/通过 |
| Structured responses | 0 / 7 completed | 1 HTTP + 6 WebSocket | HTTP 返回 403；WebSocket 未启动 |
| Scientific result | false | fixed boundary | 不支持活性、亲和力或分子质量结论 |

## Exceptions

- 2026-08-21 preflight（未启动 EXP）：当时本机 auth JSON 字段为空，因此 runner 在创建结果目录前失败关闭；这不是本次正式运行。
- 2026-08-21 18:10 CST 正式运行从仓库外 auth JSON 成功注入凭据，`credential_source=local_auth_json` 且 `credential_persisted_in_results=false`。首个 HTTP Responses POST 返回 403，runner 真实退出码为 1；WebSocket、上下文和分叉检查均未执行。
- 失败前后环境快照一致：Python 3.12.13、torch 2.11.0+cu128、CUDA 12.8 可用、websockets 17.0.1。未生成或对接分子。

## Conclusion

- 已观察到的事实：凭据已由 MoLego 进程读取，但该请求实现的首个 HTTP Responses POST 收到 403；所有上下文检查为空。
- 本次实验是否回答了 Objective：否；失败发生在进入对话协议检查之前。
- 结论的证据边界：只回答该 provider 在本次时间点的 Responses HTTP/WebSocket 对话协议兼容性，不是可用性 SLA，也不验证真实 AllAI 药物设计质量。

## Next Action

- 下一次实验编号（如已分配）：未分配；修复后按 registry 新建重试 EXP。
- 需要先解决的问题：补充并验证 provider 接受的安全 User-Agent 请求头；不覆盖 `results/EXP-018/`。

## Related Records

- Related experiment: `EXP-017`
- Related research diary: `RESEARCH_DIARY.md#2026-08-21`
- Related issue / task: MoLego-AllAI provider branching/context conformance
