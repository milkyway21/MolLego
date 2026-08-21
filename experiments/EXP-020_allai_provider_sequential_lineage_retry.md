# EXP-020 MoLego-AllAI Provider Sequential Lineage Retry

## Objective

- 验证采用标准 Responses WebSocket wire 后，指定 provider 能否完成 HTTP structured output，以及同一 socket 内顺序执行的独立对话、父 response A/B 分叉、两支各自延续和兄弟隔离。
- 相对 EXP-019 的唯一协议变化：不再在线上传输自定义 `stream_id`，一次只允许一个 response in-flight；lane 标签仅保留为本地 SHA-256 审计信息。
- 成功标准：1 HTTP + 6 WebSocket responses 完成，6 项上下文检查、模型匹配和 7 次 reasoning effort 匹配共 8 项全为 true；无原始 prompt/token/response ID/错误消息或凭据落盘。
- 失败标准：任一 wire、lineage、schema、模型、reasoning、上下文或隔离检查失败；失败证据保留。

## Status

- Status: Planned
- Success flag: Pending

## Date

- Start: TBD
- End: TBD

## Code

- Branch: `feature/molego-allai`
- Commit: `3c1e30c259d63997b1532ef34d658f4f4dbb6f6c`
- Launch HEAD/dirty state: 由 `run_metadata.json` 固化；用户的 `data/contact/` 不纳入实验。

## Data

- Dataset: 无；确定性合成文本 token。
- Data version: `synthetic-provider-context-probe-v3-sequential-lineage`
- Scientific data sent: false

## Environment

- Existing environment only: WSL2 `/opt/miniconda3/envs/molego`
- Environment file: `environments/environment.yml`
- 不新增环境、不升级依赖、不更换 torch/CUDA。

## Configuration

- Config: `configs/experiments/exp_020_allai_provider_conversation_smoke.yaml`
- Seed: 42
- Model: `gpt-5.6-luna`; reasoning effort: `max`; store: false
- WebSocket concurrency: 1；同一连接保留 root response 后依次验证 independent、A、B、A-followup、B-followup。

## Command

```bash
python scripts/run_allai_provider_conversation_smoke.py \
  --exp-id EXP-020 \
  --auth-json /mnt/c/Users/Windows11/.codex/auth.json
```

## Outputs

- Output path: `results/EXP-020/`
- Primary evidence: `smoke_allai_provider_conversation.json`

## Main Results

| Metric | Value | Definition |
|---|---:|---|
| Provider conformance checks | Pending | 8 deterministic booleans |
| Structured responses | Pending | 1 HTTP + 6 sequential WebSocket |
| Scientific result | false | 固定边界 |

## Exceptions

- Pending。

## Conclusion

- Pending；以结果 JSON 与真实退出码为准。

## Next Action

- 成功后另行登记真实 DiffDynamic `test[0]` 只读映射；失败则冻结证据并继续按具体错误调整。

## Related Records

- Related experiments: `EXP-018`, `EXP-019`
- Related diary: `RESEARCH_DIARY.md#2026-08-21`
