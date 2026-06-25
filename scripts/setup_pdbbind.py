"""
PDBbind 数据下载与准备脚本。

PDBbind 数据需要从官网注册下载：http://pdbbind.org.cn/
下载后将压缩包放到 data/pdbbind/ 目录下，运行此脚本自动解压和准备。

用法：
  1. 访问 http://pdbbind.org.cn/ 注册账号
  2. 下载 "PDBbind v.2020 refined set" (~3GB) 或 "general set" (~30GB)
  3. 将下载的压缩包放到 E:\clawworkspace\molego\data\pdbbind\
  4. 运行: python scripts/setup_pdbbind.py
"""

import os
import sys
import zipfile
import tarfile
import gzip
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "pdbbind"
INDEX_DIR = DATA_DIR / "index"


def find_archive():
    """查找下载的压缩包。"""
    archives = []
    for ext in ("*.zip", "*.tar.gz", "*.tgz", "*.tar"):
        archives.extend(DATA_DIR.glob(ext))
    return archives


def extract_archive(archive_path: Path):
    """解压压缩包。"""
    print(f"Extracting: {archive_path.name}")
    suffix = archive_path.suffix.lower()

    if suffix == ".zip":
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(DATA_DIR)
    elif suffix in (".gz", ".tgz") or archive_path.name.endswith(".tar.gz"):
        with tarfile.open(archive_path, "r:gz") as tf:
            tf.extractall(DATA_DIR)
    elif suffix == ".tar":
        with tarfile.open(archive_path, "r") as tf:
            tf.extractall(DATA_DIR)
    else:
        print(f"  Unknown format: {suffix}")
        return False
    print("  Done.")
    return True


def find_index_file():
    """查找 index 文件。"""
    candidates = [
        "INDEX_general_PL_data.2020",
        "INDEX_general_PL.2020",
        "INDEX_refined_set.2020",
        "index/INDEX_general_PL_data.2020",
        "index/INDEX_general_PL.2020",
        "index/INDEX_refined_set.2020",
    ]
    for name in candidates:
        path = DATA_DIR / name
        if path.exists():
            return path

    # Search recursively
    for f in DATA_DIR.rglob("INDEX*"):
        if "2020" in f.name or "2019" in f.name:
            return f
    return None


def setup_index(index_path: Path):
    """将 index 文件放到正确位置。"""
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    target = INDEX_DIR / index_path.name
    if not target.exists():
        shutil.copy2(index_path, target)
        print(f"Copied index to: {target}")
    else:
        print(f"Index already exists: {target}")


def verify_structure():
    """验证数据结构。"""
    print("\nVerifying data structure...")

    # Check index
    index_file = None
    for name in [
        "INDEX_general_PL_data.2020",
        "INDEX_general_PL.2020",
        "INDEX_refined_set.2020",
    ]:
        p = INDEX_DIR / name
        if p.exists():
            index_file = p
            break

    if not index_file:
        print("  WARNING: No index file found in index/")
        print("  Expected: INDEX_general_PL_data.2020 or INDEX_refined_set.2020")
        return False

    # Count entries
    pdb_ids = set()
    with open(index_file, "r") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.strip().split()
            if len(parts) >= 5:
                pdb_ids.add(parts[0].lower())

    print(f"  Index: {index_file.name} ({len(pdb_ids)} entries)")

    # Check how many PDB dirs exist
    found = 0
    for pdb_id in list(pdb_ids)[:10]:
        pdb_dir = DATA_DIR / pdb_id
        if not pdb_dir.exists():
            # Try subdirectories
            for sub in ["v2020", "refined-set", "general-set"]:
                if (DATA_DIR / sub / pdb_id).exists():
                    found += 1
                    break
        else:
            found += 1

    sample_size = min(10, len(pdb_ids))
    print(f"  Sample check: {found}/{sample_size} directories found")

    if found == 0:
        print("  WARNING: No PDB directories found.")
        print("  Make sure the extracted directory structure is:")
        print("    data/pdbbind/<pdb_id>/*.pdb + *.sdf")
        return False

    print("  Structure OK!")
    return True


def main():
    print("=" * 50)
    print("PDBbind Data Setup")
    print("=" * 50)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: Find and extract archives
    archives = find_archive()
    if archives:
        for arch in archives:
            extract_archive(arch)
    else:
        print("No archives found in", DATA_DIR)
        print()
        print("Please download PDBbind data:")
        print("  1. Visit: http://pdbbind.org.cn/")
        print("  2. Register and download:")
        print("     - Refined set (~3GB, recommended for initial training)")
        print("     - Or general set (~30GB, full dataset)")
        print(f"  3. Place the archive in: {DATA_DIR}")
        print("  4. Run this script again")
        return

    # Step 2: Find and setup index
    index_path = find_index_file()
    if index_path:
        setup_index(index_path)
    else:
        print("WARNING: No index file found.")
        print("The index file should be named INDEX_general_PL_data.2020")

    # Step 3: Verify
    verify_structure()

    print("\nSetup complete!")
    print(f"Data directory: {DATA_DIR}")
    print("You can now run training:")
    print("  python scripts/main.py train --data-dir ./data/pdbbind --stage 1")


if __name__ == "__main__":
    main()
