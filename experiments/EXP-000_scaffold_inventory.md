# EXP-000 Scaffold inventory (M0 baseline)

## Objective

- 本次实验要回答的具体问题：仓库是否具备人机共用目录、制度文件与可追溯实验房间的最小结构？
- 与基线或前一次实验的关系：仓库初始提交后的制度层基线；此前无正式 EXP
- 成功标准：`PROJECT.md` / `AGENTS.md` / `RESEARCH_DIARY.md` 存在；`experiments/` + `results/EXP-000/` 可互链；无伪造训练指标
- 失败标准：缺少制度文件或产物路径无法反查

## Status

- Status: Completed
- Success flag: Yes（仅表示 M0 结构盘点完成，**不**表示模型已训练或性能达标）

## Date

- Start: 2026-08-01
- End: 2026-08-01

## Code

- Repository: MolLego
- Branch: main
- Commit: `84e7277f8ef062d2a7e011feb7b456c30c88b800`（编排前基线；本 EXP 文档随编排变更一并引入）
- Uncommitted changes at launch: Yes（本 EXP 本身即为目录与制度文件编排）

## Data

- Dataset: n/a（未下载正式数据）
- Data version: n/a
- Data manifest: `data/README.md`
- Checksum: n/a
- Access or privacy constraints: n/a

## Environment

- Operating system: Windows（开发机；正式训练目标为 Linux）
- Python: 环境以本机为准（见 `requirements.txt`）
- CUDA / accelerator: 本 EXP 未使用
- Environment file: `requirements.txt` / `environments/README.md`
- Hardware: 本 EXP 为文档与目录操作，无 GPU 训练

## Configuration

- Config: n/a（无训练配置）
- Seed: 42（项目默认约定，本 EXP 未跑随机实验）
- Important overrides: none

## Command

```text
# 人工 / Agent 目录编排与文档撰写；无 train/infer 命令
# 盘点依据：仓库文件树 + git log -1
```

## Outputs

- Output path: `results/EXP-000/`
- Log path: `results/EXP-000/README.md`（说明文件）
- Checkpoint path: n/a
- Figure / table path: n/a

## Main Results

| Metric | Value | Unit / definition | Notes |
|---|---:|---|---|
| Structure documented | 1 | boolean-as-int | 见 `results/EXP-000/run_metadata.json` |
| Model metrics | n/a | — | **未训练；无 Validity/Docking 数值** |

## Exceptions

- `molego/data/` 与 `configs/data/default.yaml` 仍缺失（已知阻碍，记入 PROJECT）
- 根目录仍有历史文件 `fragmentation_test_results.json`（未迁入 EXP；非正式主结果）

## Conclusion

- 已观察到的事实：制度文件与实验目录骨架已建立；registry 含 EXP-000
- 本次实验是否回答了 Objective：是（结构层面）
- 结论的证据边界：不涉及任何分子生成或对接性能

## Next Action

- 下一次实验编号：`EXP-001`（计划：data 管线 / smoke）
- 需要先解决的问题：实现 `molego/data` 与数据配置

## Related Records

- Related experiment: none（首条）
- Related research diary: `RESEARCH_DIARY.md#2026-08-01`
- Related issue / task: M0 目录编排
