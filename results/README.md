# Results

单次正式运行的产物按实验编号落盘：

```text
results/EXP-XXX/
  metrics.json          # 正式指标（小文件，可进 Git）
  run_metadata.json     # 命令、commit、配置路径、环境摘要
  config.snapshot.yaml  # 可选：运行时配置快照
  logs/                 # 运行日志
  checkpoints/          # 权重（通常不进 Git）
  figures/              # 本次实验临时图
```

## 边界

- **属于某次实验的产物** → `results/EXP-XXX/`
- **跨实验比较表 / 正式论文图** → 需要时再建 `results/comparisons/`
- 禁止把偶然输出放在仓库根目录并当作最终证据
- 已 Completed 的 `EXP-XXX` 目录默认只新增说明，不覆盖原 metrics（除非人工授权）
