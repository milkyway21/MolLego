# EXP-019 MoLego-AllAI Provider Conversation Smoke Retry

## Objective

- 回答显式设置安全 User-Agent 后，指定第三方 Responses API 能否完成 1 次 HTTP strict-schema 调用，以及同一 WebSocket 中的独立对话、父响应 A/B 分叉、各支延续和兄弟隔离。
- 这是 EXP-018 首个 HTTP POST 403 后的修复重试；只发送合成文本标记，不运行口袋、分子生成、Stage 3/4 或 docking。
- 成功标准：6 项上下文检查、模型匹配和 7 次 reasoning effort 匹配共 8 项全为 true；1 HTTP + 6 WebSocket response 全部完成；结果不保存凭据、原始 prompt、原始 token、原始 response ID 或原始 provider 错误消息。
- 失败标准：任一认证、HTTP、WebSocket、schema、lineage、模型、reasoning 或隔离检查失败。失败结果保留，后续重试另开 EXP。

## Status

- Status: Failed
- Success flag: No

## Date

- Start: 2026-08-21 18:24:41 CST
- End: 2026-08-21 18:24:49 CST

## Code

- Repository: MolLego
- Branch: `feature/molego-allai`
- Implementation commits: `bb27180`（显式 User-Agent）与 `6c1dfc94afcdc169af26540d4c522e605ccd036a`（registered retry runner）。
- Uncommitted changes at launch: 由 `results/EXP-019/run_metadata.json` 记录；`data/contact/` 不属于实验且不得修改。

## Data

- Dataset: 无；仅确定性合成文本 token。
- Data version: `synthetic-provider-context-probe-v2-user-agent`
- Privacy: 凭据仅从仓库外 auth JSON 注入；不发送科学数据，不在结果中持久化凭据。

## Environment

- Existing environment only: WSL2 Ubuntu `/opt/miniconda3/envs/molego`
- Environment file: `environments/environment.yml`
- Torch/CUDA: 保持现有 cu128 组合，不安装或升级依赖。

## Configuration

- Config: `configs/experiments/exp_019_allai_provider_conversation_smoke.yaml`
- Seed: 42
- Important settings: `gpt-5.6-luna`、`reasoning.effort=max`、`store=false`、`user_agent=MoLego/0.1`、禁用 chat fallback。

## Command

```bash
python scripts/run_allai_provider_conversation_smoke.py \
  --exp-id EXP-019 \
  --auth-json /mnt/c/Users/Windows11/.codex/auth.json
```

## Outputs

- Output path: `results/EXP-019/`
- Primary evidence: `smoke_allai_provider_conversation.json`
- Environment/metadata: `environment_before.json`、`environment_after.json`、`run_metadata.json`

## Main Results

| Metric | Value | Definition |
|---|---:|---|
| Provider conformance checks | 0 / 8 completed | 聚合检查只在七次 response 全部返回后计算 |
| Structured responses | HTTP completed; WebSocket failed | HTTP 先完成，随后 WebSocket 收包时以 1011 关闭 |
| Scientific result | false | 固定边界；不支持分子/亲和力结论 |

## Exceptions

- 显式 User-Agent 使首个 HTTP Responses strict-schema 调用越过 EXP-018 的 403；随后 WebSocket 在收包阶段抛出 `ConnectionClosedError(code=1011)`，runner 真实退出码 1。
- 失败前后环境快照一致；凭据从本地 auth JSON 注入且未持久化。没有发送口袋/配体，没有生成或对接分子。

## Conclusion

- 本次没有回答完整 Objective。它证明 HTTP 请求兼容修复有效，但当前 WebSocket wire shape 未通过 provider。

## Next Action

- 保留 `results/EXP-019/`。按 Responses WebSocket client-event 契约去除非标准 wire `stream_id`，在同一连接内顺序验证独立对话与 lineage 分叉，然后另开 EXP 重试。

## Related Records

- Related experiment: `EXP-018`
- Related diary: `RESEARCH_DIARY.md#2026-08-21`
