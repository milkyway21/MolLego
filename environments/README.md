# Environments

## Canonical runtime (this workstation)

| 项 | 值 |
|----|-----|
| OS | Windows 11 + WSL2 |
| Distro | `Ubuntu` |
| Distro disk | `D:\WSL\Ubuntu\`（ext4.vhdx，不在 C 盘 Store） |
| Project (shared) | Windows `D:\MolLego` ↔ WSL `/mnt/d/MolLego` |
| Conda env | `molego`（Python 3.12.13；Miniconda 前缀 `/opt/miniconda3`） |
| GPU | NVIDIA GeForce RTX 5080 16GB（sm_120） |
| PyTorch | **pip cu128**（已验收 `2.11.0+cu128`） |
| Smoke 证据 | `results/EXP-001/smoke_env.json`、`smoke_import.json` |

## Activate

```bash
wsl -d Ubuntu
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate molego
cd /mnt/d/MolLego
```

## Create / repair env

见同目录 [`environment.yml`](environment.yml)。RTX 5080 务必先装 **cu128** torch，再装其余依赖（勿覆盖为 CPU/旧 CUDA 构建）：

```bash
# 推荐：本机已下载 wheels（如 D:\WSL\wheels）复制到 /tmp 后安装
pip install /tmp/wheels/torch-*-cu128-*.whl
pip install /tmp/wheels/torchvision-*-cu128-*.whl /tmp/wheels/torchaudio-*-cu128-*.whl
# 或在线（WSL 内偶发 segfault / 极慢）：
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt   # 已装 cu128 时通常跳过重装 torch
pip install --no-deps -e .
```

## Dependency manifests

| 文件 | 用途 |
|------|------|
| [`../requirements.txt`](../requirements.txt) | pip 依赖主列表（勿覆盖已装的 cu128 torch） |
| [`../pyproject.toml`](../pyproject.toml) | 包元数据与可选依赖组 |
| `environment.yml` | conda 环境说明 |

## MoLego-AllAI tools

AllAI uses this same `molego` environment; do not create a second environment.
The declaration pins Vina 1.2.7, Meeko 0.7.1, Gemmi 0.7.5 (a required Meeko
runtime import), `websockets>=12,<18` for bounded Responses WebSocket provider
tests, and the conda-forge `lilly-medchem-rules` 1.0.1 binaries.
Lilly is not a Python/PyPI distribution, so it is intentionally declared only
in `environment.yml`.

Dry-run dependency resolution before updates and confirm that Python, RDKit and
`torch 2.11.0+cu128` are not replaced. The AllAI path uses Meeko-generated
PDBQT plus `Vina.score()` at frozen coordinates; it does not call docking or
optimization.

## Hardware notes

- 本机开发/smoke：单卡 RTX 5080，Hydra `gpus: 1`，batch 已下调
- 远期集群：4× RTX 5880 Ada + DDP（见历史设计文档）；勿与本机配置混淆
