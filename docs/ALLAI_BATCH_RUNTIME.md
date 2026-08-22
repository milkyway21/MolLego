# MoLego-AllAI Stage4-off 批次运行规范

状态：已实现工程规范，2026-08-21。

本文件是 [`ALLAI_DESIGN.md`](ALLAI_DESIGN.md) 的增量覆盖规范。旧文档中“TargetDiff/RDKit Stage 4 默认精修或回退”和“所有药化指标仅报告、不形成自动接纳门槛”的描述不再适用于当前 MoLego-AllAI 默认路径；learned design 与历史 Stage 4 源码不受影响。

## 1. 输入与角色

AllAI 正式运行继续使用原 `scripts/main.py design --design-mode allai` 入口和现有 `molego` 环境，不创建独立项目或环境。输入可二选一：

1. 显式 `--pocket-pdb` 与 `--reference-ligand`；
2. `--diffdynamic-data-root`、`--dataset-split` 与 split-local `--pocket-index`。

DiffDynamic 选择器使用 `torch.load(weights_only=True)` 读取 split，只读取 LMDB 键而不反序列化值，以禁止加载全局对象的受限 unpickler 读取 `index.pkl`，并阻止 PDB/SDF 路径逃出原始数据根。provenance 保存 split/index、全部 LMDB 键序列、最终 PDB/SDF 的 SHA-256；不扫描约 4 GB 的 LMDB 值区，因为当前映射不读取这些值。

reference 只定义口袋、参考相互作用、冻结 Vina box 与同箱评分基线，不作为当前分子。没有 `--seed-ligand` 时，初始分子为空，第一轮片段完全由 AI 提出；reference 的 canonical isomeric SMILES 精确复制仍被硬拒绝。

## 2. 单路 episode 与 Stage 3/4 边界

每轮一次 `PROPOSE` 和一次 `DECIDE`，AI 必须给出恰好五个单步动作。调用方在每次请求中携带完整 branch-local history；正常设计请求使用 Responses、`store=false`，不依赖 provider conversation ID。首版每个 episode 只有一个活动分支，HTTP/WebSocket 父子分叉能力由 EXP-018 的独立合成文本 conformance 测试验证，不自动改变药物设计运行时。

每个候选的实际顺序为：

```text
AI action
  -> RDKit graph build/sanitize and placement
  -> required Stage 3 RDKitStructureTool + GeometryConstraintTool
  -> Meeko ligand PDBQT
  -> fixed-pose Vina score (or explicit Glide SP interface)
  -> chemistry/interactions/terminal gate report
```

AllAI 默认 `stage4_enabled=false`。不构建、不调用 TargetDiff 或 RDKit Stage 4 refiner，候选报告固定记录：

```json
{
  "status": "SKIPPED",
  "reason": "disabled_by_run_policy",
  "called": false,
  "coordinate_source": "stage3"
}
```

Stage 3 负责价态、sanitize、键长、非键碰撞、几何/能量约束与可评分结构的合理性。Stage 3 拒绝后不运行 Meeko、Vina 或药化评价。历史 Stage 4 分支仍可由非默认配置显式启用并有独立回归测试，但不是本版设计链。

## 3. 中间结构与终态门槛

Stage 3、Meeko 和评分成功的候选可被 AI 选中继续生长，即使它暂时不满足最终药化门槛。这样首片段不会因为 QED、SA 或 Vina 尚不理想而被提前丢弃。

最终分子必须同时满足：

| 检查 | 运算符 | 阈值 |
|---|---:|---:|
| 非空分子 | atom count `>` | 0 |
| reference 精确复制 | `==` | false |
| candidate fixed-pose Vina | `<` | reference fixed-pose Vina |
| QED | `>` | 0.2 |
| normalized SA | `>` | 0.2 |
| RDKit PAINS alerts | `==` | 0 |
| Lipinski violations | `<` | 1 |
| Lilly status | `==` | `SUCCESS` |
| Lilly `iwdemerit` | `<=` | 100 |

每项保存 `actual`、`operator`、`threshold` 与 `pass`，失败保存稳定失败码。第 4 轮后 AI 若要求终止未达标结构，运行时把决定改为继续当前/选中结构；第 8 轮仍无达标结构时返回 `NO_TERMINAL_ELIGIBLE_CANDIDATE`，不得计入有效分子。

这些是本轮工程验收门槛，不证明实验活性、亲和力、选择性或可合成性；fixed-pose Vina 只是同箱排名证据。

## 4. 批次、唯一性和恢复

批次由相互独立的单路 episode 顺序组成。每次接纳后，把批内已接纳 canonical isomeric SMILES 作为下一 episode 的禁用表发送给 AI；最终仍由代码做精确去重。批内必须唯一，跨 batch 重叠只报告、不影响各批是否达到 10 个。

默认/验收预算：

- 目标数量：CLI 默认 1；稳定性批次为 10；
- 最多 20 episodes；
- 最多 240 次 provider wire attempts，包含 HTTP 重试与网络失败；
- 最多 8 小时活动运行时间；
- 稳定性批次 seed 分别为 42 与 43。seed 会进入提示词与 provenance；第三方 provider 是否据此完全可复现不作保证。

`batch_manifest.json` 采用临时文件 + 原子替换写入，保存配置与输入 provenance 指纹、episode 状态、provider 调用计数、失败码、接纳 SMILES 和产物 SHA-256。episode 目录不可覆盖；恢复时若配置、输入哈希或前缀改变则拒绝继续。最终接纳 SDF/PDBQT 从对应 episode 复制到 batch `accepted/`，源路径必须位于该 episode 内。

## 5. Provider 与凭据

目标 provider 配置为 Responses API、模型 `gpt-5.6-luna`、`reasoning.effort=max`，实际设计必须使用 `--no-chat-fallback`。API key 只从进程环境或 `--ai-auth-json` 指向的本地未跟踪 JSON 注入；密钥值不进入命令、仓库、request log、manifest 或 EXP 结果。EXP-018 runner 也支持 `--auth-json`，且在创建结果目录前验证字段非空。

真实 provider/数据/设计均属于正式 EXP。执行顺序为：

1. EXP-018 合成文本 HTTP/WebSocket conformance；
2. 新 EXP 验证 DiffDynamic 精确 `test[0]` 映射；
3. 新 EXP 生成并接纳第一个分子；
4. 两个新 EXP 分别收集 seed 42/43 的 10 个唯一分子并报告跨批重叠。

任一正式 EXP 失败都保留证据；修改方法或重试必须申请新 EXP，不能覆盖。

## 6. 示例

```bash
python scripts/main.py --exp-id EXP-XXX design \
  --design-mode allai \
  --diffdynamic-data-root /mnt/e/DiffDynamic/data \
  --dataset-split test \
  --pocket-index 0 \
  --episode-id test0-s42 \
  --target-count 10 \
  --batch-seed 42 \
  --max-episodes 20 \
  --max-provider-calls 240 \
  --max-wall-hours 8 \
  --disable-stage4 \
  --ai-base-url https://ai.fuck-clau.de \
  --ai-model gpt-5.6-luna \
  --ai-reasoning-effort max \
  --no-chat-fallback \
  --ai-auth-json /local/untracked/auth.json
```
