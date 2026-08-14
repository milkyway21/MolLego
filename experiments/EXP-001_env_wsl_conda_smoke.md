# EXP-001 WSL conda + PyTorch cu128 smoke

## Objective

- 本次实验要回答的具体问题：本机 Windows + WSL2 `Ubuntu`（磁盘在 `D:\WSL\Ubuntu`）上，conda 环境 `molego` 能否安装并运行 PyTorch **cu128**，并在 RTX 5080（sm_120）上完成最小 CUDA tensor 冒烟？
- 与基线或前一次实验的关系：承接 `EXP-000` 制度层；本 EXP **不**做数据管线或训练，只验收运行环境
- 成功标准：`torch.cuda.is_available()==True`；设备名为 RTX 5080；`results/EXP-001/smoke_env.json` 中 `tensor_ok==true`
- 失败标准：CUDA 不可用、segfault、或无法写出可核验的 smoke 产物

## Status

- Status: Completed
- Success flag: Yes（环境 CUDA + `import molego`；**不**表示模型已训练或数据管线可用）

## Date

- Start: 2026-08-01
- End: 2026-08-01

## Code

- Repository: MolLego
- Branch: main
- Commit: `84e7277f8ef062d2a7e011feb7b456c30c88b800`（编排前基线；本 EXP 期间工作区有未提交变更）
- Uncommitted changes at launch: Yes（M0 路径/配置/制度文件与环境脚本）

## Data

- Dataset: n/a（未下载正式数据）
- Data version: n/a
- Data manifest: `data/README.md`
- Checksum: n/a
- Access or privacy constraints: n/a

## Environment

- Operating system: Windows 11 + WSL2 `Ubuntu` @ `D:\WSL\Ubuntu\`
- Python: 3.12.13（conda env `molego`；Miniconda `/opt/miniconda3`）
- CUDA / accelerator: PyTorch `2.11.0+cu128`；CUDA 12.8；NVIDIA GeForce RTX 5080；capability `[12, 0]`
- Environment file: `environments/environment.yml` / `environments/README.md`
- Hardware: 1× RTX 5080 16GB

## Configuration

- Config: n/a（无训练配置）
- Seed: 42（项目默认约定，本 EXP 未跑随机实验）
- Important overrides: 必须使用 cu128 wheels（勿用默认 cu124/cu121）

## Command

```text
# WSL Ubuntu, user molego
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate molego
# torch 自本地 wheels（/tmp/wheels 或 D:\WSL\wheels）安装 cu128
python -m pip install /tmp/wheels/torch-2.11.0+cu128-*.whl
python -m pip install /tmp/wheels/torchvision-*.whl /tmp/wheels/torchaudio-*.whl
# smoke → results/EXP-001/smoke_env.json
bash /tmp/run_smoke.sh
```

## Outputs

- Output path: `results/EXP-001/`
- Log path: `results/EXP-001/smoke_env.json`
- Checkpoint path: n/a
- Figure / table path: n/a

## Main Results

| Metric | Value | Unit / definition | Notes |
|---|---:|---|---|
| cuda_available | true | bool | 见 `smoke_env.json` |
| device_name | NVIDIA GeForce RTX 5080 | string | sm_120 |
| torch_version | 2.11.0+cu128 | string | |
| tensor_ok | true | bool | `torch.zeros(8, device="cuda")` |
| import_ok | true | bool | 见 `smoke_import.json` |
| Model metrics | n/a | — | **未训练；无 Validity/Docking 数值** |

## Exceptions

- 首次在线 `pip install` 自 pytorch.org 曾 segfault；改用 Windows 下载 wheel → 复制到 `/tmp` 后安装成功
- 大批量 `pip install -r` 曾高 CPU 卡住；杀进程后按包跳过已装项，补齐 `pytest` + `pip install --no-deps -e .` 后 `IMPORT_OK`
- 完整 `molego.data` Dataset 仍为 `NotImplementedError`（M1，非本 EXP 范围）

## Conclusion

- 已观察到的事实：WSL2 Ubuntu@D 盘 + conda `molego` + PyTorch cu128 可在 RTX 5080 上跑 CUDA tensor；`import molego` / rdkit 可用
- 本次实验是否回答了 Objective：是（环境层面）
- 结论的证据边界：不涉及任何分子生成、对接或训练 loss

## Next Action

- 下一次实验编号：`EXP-002`（计划：数据管线最小实现 + 真实数据 smoke）
- 需要先解决的问题：实现 `molego/data` Dataset 并下载/登记 raw 数据

## Related Records

- Related experiment: `EXP-000`
- Related research diary: `RESEARCH_DIARY.md`（2026-08-01 环境追加条）
- Related issue / task: WSL D 盘 + RTX 5080 环境验收
