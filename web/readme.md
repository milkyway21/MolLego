# MoLego Web UI

科研风格蓝白色调的交互式 Web 控制面板。

## 功能

- **概览**：模型参数、训练数据、Checkpoints、任务状态一目了然
- **参数**：精确到每一层的模型参数统计（77.11M total）
- **架构**：三层模块化架构可视化
- **训练**：分阶段训练启动与监控
- **日志**：实时训练/推理日志（WebSocket）
- **配置**：模型、训练、数据、系统配置一览

## 参数统计

| 模块 | 参数量 | 占比 |
|------|--------|------|
| Stage 1 · Interaction World Model | 21.94M | 28.5% |
| Stage 2 · AR Molecular Planner | 44.14M | 57.2% |
| Stage 3 · Diffusion Refiner | 7.97M | 10.3% |
| 辅助模块 (Affinity + Scoring) | 3.06M | 4.0% |
| **总计** | **77.11M** | **100%** |

## 数据集

- PDBbind refined/core set: ~10,000 对
- CrossDocked: ~100,000 对
- 合计: ~110,000 分子对 (≈11万)
- pseudo trajectory 扩增后: ~550,000 条

## 启动

```bash
pip install -r requirements.txt
python server.py
# 浏览器访问 http://localhost:8080
```

## 环境

- Python 3.10+
- 推荐 Linux + 4×48GB NVIDIA RTX 5880 Ada
- Windows 可启动 Web UI（训练/推理功能需 Linux GPU）
