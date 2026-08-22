# EXP-020 MoLego-AllAI Provider Sequential Lineage Retry

## Objective

- 验证采用标准 Responses WebSocket wire 后，指定 provider 能否完成 HTTP structured output，以及同一 socket 内顺序执行的独立对话、父 response A/B 分叉、两支各自延续和兄弟隔离。
- 相对 EXP-019 的唯一协议变化：不再在线上传输自定义 `stream_id`，一次只允许一个 response in-flight；lane 标签仅保留为本地 SHA-256 审计信息。
- 成功标准：1 HTTP + 6 WebSocket responses 完成，6 项上下文检查、模型匹配和 7 次 reasoning effort 匹配共 8 项全为 true；无原始 prompt/token/response ID/错误消息或凭据落盘。
- 失败标准：任一 wire、lineage、schema、模型、reasoning、上下文或隔离检查失败；失败证据保留。

## Status

- Status: Failed
- Success flag: No

## Date

- Start: 2026-08-21 18:33:08 CST
- End: 2026-08-21 18:33:16 CST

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
| Provider conformance checks | 0 / 8 completed | 聚合检查未到计算阶段 |
| Structured responses | HTTP completed; first WebSocket failed | 收包时 1011 |
| Scientific result | false | 固定边界 |

## Exceptions

- 去除 wire `stream_id` 并限制为单 in-flight 后，HTTP structured response 完成，但首个 WebSocket response 收包仍抛出 `ConnectionClosedError(code=1011)`；真实退出码 1。
- 环境前后相同、凭据未持久化、未发送科学数据、未生成或对接分子。

## Conclusion

- 单独移除非标准 multiplex 字段不足以修复 1011；本 EXP 没有完成上下文/分叉 Objective。

## Next Action

- 保留 `results/EXP-020/`。本机 Codex 客户端显示 Responses WebSocket 需要版本化 beta 握手 header；增加该可审计 header 后另开 EXP。

## Related Records

- Related experiments: `EXP-018`, `EXP-019`
- Related diary: `RESEARCH_DIARY.md#2026-08-21`
