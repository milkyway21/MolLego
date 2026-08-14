# Data

本目录按处理阶段存放数据。每类资产只保留一个主住址。

| 子目录 | 用途 | 读写 |
|--------|------|------|
| `raw/` | 原始证据（蛋白结构、官方下载包等） | **只进不改** |
| `interim/` | 清洗与转换产生的可重建中间文件 | 由脚本写入 |
| `processed/` | 可直接用于训练/推理的数据 | 由脚本写入 |
| `external/` | 外部数据库或合作方提供的数据 | 只读为主；保留来源说明 |

## 登记要求

新增数据集时，在本文件补充：

- 名称与版本
- 来源 URL / 许可
- 获取日期
- 校验值（如 SHA256）
- 对应实验编号（首次使用该数据的 `EXP-XXX`）

## 已登记数据集

| 名称 | 版本 | 来源 | 获取日期 | 校验值 | 首次使用 EXP | 备注 |
|------|------|------|----------|--------|-------------|------|
| PDBbind protein-ligand set | v2020R1 index; structures reprocessed with v2024 workflow | http://pdbbind.org.cn/ | 2026-08-10 | P-L archive SHA256 `715E50E697356105F6B6DFAFFC6EA4034EBADF574B3C06741757D78320D0016B`; index archive SHA256 `6B7A661354190A6F1458C479C2655AD64D0B791693CB5DF607ACEB8DBC52467B` | EXP-006 (first successful real-data smoke) | 19,037 protein-ligand complexes; registered-user package |
| TamGen official model artifacts | Zenodo record 13751391 | https://zenodo.org/records/13751391 | 2026-08-10 | `checkpoints.zip` MD5 `5815d681256eabaf62fb3df0ef3dfb0e`; `gpt_model.zip` MD5 `17e7182c88be61d671c6b88423534586` | EXP-007 | Public artifacts; extracted under `data/external/tamgen/official/`; engineering compatibility only |
| CrossDocked | v2020 | https://bits.csb.pitt.edu/files/crossdock2020/ | 未下载 | TBD | TBD | TBD |

## 当前状态

`molego/data/` 已实现 ligand-defined cavity Stage 1 Dataset、版本化预处理、Mock Dataset 与 collate。
PDBbind 已解压至只读 raw；EXP-010 已完成全库 Stage1 v3 预处理：17,884 valid、5 excluded、140 shards、4,325,782,961 bytes，split 为 train/validation/test = 14,471/1,852/1,561。EXP-015 已完成训练耗时测速，但尚未开始正式训练。

约定路径：

- PDBbind 原始数据 -> `data/raw/pdbbind/`
- Stage1 v3 processed -> `data/processed/PD9E98~1/`（WSL 稳定别名）
- CrossDocked -> `data/raw/crossdocked/`

实际 raw 层级为 `data/raw/pdbbind/P-L/P-L/<year>/<pdb_id>/`，索引为 `data/raw/pdbbind/index/index/INDEX_general_PL.2020R1.lst`。预处理器会自动识别该层级。

## Mock 数据

当无 PDBbind 数据时，可使用 `MockPDBbindDataset`（随机生成 pocket 数据）验证训练管线：

```python
from molego.data.pdbbind_dataset import MockPDBbindDataset
dataset = MockPDBbindDataset(num_samples=100, max_atoms=64, seed=42)
```
