"""
VinaDockEngine: VinaDock 最终评估引擎。
对接 AutoDock Vina 进行标准亲和力评估。
"""

from __future__ import annotations
from typing import Optional
import subprocess
import tempfile
import os
from pathlib import Path

from ..core.molecular_state import MolecularState


class VinaDockEngine:
    """
    VinaDock 评估引擎。
    对构建完成的结合态分子进行亲和力评估。
    作为各阶段训练效果的重要评估标准。
    """

    def __init__(
        self,
        vina_executable: str = "vina",
        exhaustiveness: int = 8,
        num_modes: int = 9,
        energy_range: float = 3.0,
    ):
        self.vina_executable = vina_executable
        self.exhaustiveness = exhaustiveness
        self.num_modes = num_modes
        self.energy_range = energy_range

    def dock(
        self,
        state: MolecularState,
        receptor_pdbqt: Optional[str] = None,
        center: tuple[float, float, float] = (0.0, 0.0, 0.0),
        size: tuple[float, float, float] = (20.0, 20.0, 20.0),
        output_dir: Optional[str] = None,
    ) -> dict:
        """
        执行 VinaDock 评估。

        Args:
            state: 分子状态（需要 SMILES 或 PDBQT）
            receptor_pdbqt: 受体 PDBQT 文件路径（可选）
            center: 对接盒子中心
            size: 对接盒子大小
            output_dir: 输出目录

        Returns:
            dict 包含 binding_affinity, pose 等信息。
        """
        if receptor_pdbqt is None:
            return {"success": False, "error": "No receptor provided", "binding_affinity": None}
        if output_dir is None:
            output_dir = tempfile.mkdtemp()

        # 生成配体 PDBQT（需要 RDKit）
        ligand_pdbqt = os.path.join(output_dir, "ligand.pdbqt")
        self._prepare_ligand(state, ligand_pdbqt)

        # 准备输出文件
        output_pdbqt = os.path.join(output_dir, "result.pdbqt")
        log_file = os.path.join(output_dir, "vina.log")

        # 构建 Vina 命令
        cmd = [
            self.vina_executable,
            "--receptor", receptor_pdbqt,
            "--ligand", ligand_pdbqt,
            "--out", output_pdbqt,
            "--log", log_file,
            "--center_x", str(center[0]),
            "--center_y", str(center[1]),
            "--center_z", str(center[2]),
            "--size_x", str(size[0]),
            "--size_y", str(size[1]),
            "--size_z", str(size[2]),
            "--exhaustiveness", str(self.exhaustiveness),
            "--num_modes", str(self.num_modes),
            "--energy_range", str(self.energy_range),
        ]

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=300,
            )

            if result.returncode != 0:
                return {
                    "success": False,
                    "error": result.stderr,
                    "binding_affinity": None,
                }

            # 解析结果
            affinity = self._parse_output(log_file)
            state.vinadock_score = affinity

            return {
                "success": True,
                "binding_affinity": affinity,
                "output_file": output_pdbqt,
                "log_file": log_file,
            }

        except subprocess.TimeoutExpired:
            return {"success": False, "error": "Timeout", "binding_affinity": None}
        except FileNotFoundError:
            return {
                "success": False,
                "error": f"Vina executable not found: {self.vina_executable}",
                "binding_affinity": None,
            }

    def batch_dock(
        self,
        states: list[MolecularState],
        receptor_pdbqt: Optional[str] = None,
        center: tuple[float, float, float] = (0.0, 0.0, 0.0),
        size: tuple[float, float, float] = (20.0, 20.0, 20.0),
    ) -> list[dict]:
        """批量对接评估。

        如果未提供 receptor_pdbqt，跳过对接并返回空结果。
        """
        if receptor_pdbqt is None:
            return [{"success": False, "error": "No receptor provided", "binding_affinity": None}
                    for _ in states]

        results = []
        for state in states:
            result = self.dock(state, receptor_pdbqt, center, size)
            results.append(result)
        return results

    def _prepare_ligand(self, state: MolecularState, output_path: str) -> None:
        """准备配体 PDBQT 文件。

        优先使用 state.to_rdkit_mol() 获取分子，
        然后通过 RDKit 生成 PDBQT 格式。
        """
        try:
            from rdkit import Chem
            from rdkit.Chem import AllChem

            # 尝试从 state 获取 RDKit mol
            mol = state.to_rdkit_mol(embed_conformer=True)

            if mol is None:
                # 从 fragment_smiles 拼接
                if state.fragment_smiles:
                    smiles = ".".join(state.fragment_smiles)
                elif state.fragment_sequence:
                    smiles = "".join(state.fragment_sequence)
                else:
                    smiles = "C"

                mol = Chem.MolFromSmiles(smiles)
                if mol is None:
                    mol = Chem.MolFromSmiles("C")
                mol = Chem.AddHs(mol)
                AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
                try:
                    AllChem.MMFFOptimizeMolecule(mol, maxIters=200)
                except Exception:
                    pass

            # 写入 PDBQT 格式
            pdbqt_content = self._mol_to_pdbqt(mol)
            with open(output_path, "w") as f:
                f.write(pdbqt_content)

        except ImportError:
            # 无 RDKit 时写入最小 PDBQT
            with open(output_path, "w") as f:
                f.write("REMARK  No RDKit available\nEND\n")

    def _mol_to_pdbqt(self, mol) -> str:
        """将 RDKit Mol 转换为 PDBQT 字符串。

        包含 ROOT/ENDROOT 和 BRANCH/ENDBRANCH 信息。
        """
        from rdkit import Chem
        from rdkit.Chem import AllChem

        if mol is None or mol.GetNumConformers() == 0:
            return "END\n"

        # 计算 Gasteiger 部分电荷（PDBQT 需要）
        try:
            AllChem.ComputeGasteigerCharges(mol)
        except Exception:
            pass

        conf = mol.GetConformer()

        # 原子类型映射 (atomic_num -> AutoDock type)
        ATYPE_MAP = {
            1: "HD", 6: "A", 7: "NA", 8: "OA", 9: "F",
            15: "P", 16: "SA", 17: "Cl", 35: "Br", 53: "I",
        }
        # 芳香碳
        AROMATIC_CARBON = "A"

        lines = []
        lines.append("REMARK  Name = MoLego_Ligand")
        lines.append(f"REMARK  {mol.GetNumAtoms()} atoms")
        lines.append("ROOT")

        # 写入原子
        for i, atom in enumerate(mol.GetAtoms()):
            pos = conf.GetAtomPosition(i)
            atomic_num = atom.GetAtomicNum()

            if atom.GetIsAromatic() and atomic_num == 6:
                atype = AROMATIC_CARBON
            else:
                atype = ATYPE_MAP.get(atomic_num, "C")

            # 电荷 (简化：使用 Gasteiger 部分电荷)
            charge = 0.0
            try:
                charge = float(atom.GetProp("_GasteigerCharge"))
            except Exception:
                pass

            symbol = atom.GetSymbol()
            lines.append(
                f"ATOM  {i+1:5d}  {symbol:<3s} LIG     1    "
                f"{pos.x:8.3f}{pos.y:8.3f}{pos.z:8.3f}"
                f"  1.00  0.00    {charge:6.3f} {atype:<2s}"
            )

        lines.append("ENDROOT")

        # 写入可旋转键 (BRANCH)
        rotatable_count = 0
        for bond in mol.GetBonds():
            if bond.GetBondTypeAsDouble() <= 1.5 and not bond.IsInRing():
                a1 = bond.GetBeginAtomIdx() + 1
                a2 = bond.GetEndAtomIdx() + 1
                lines.append(f"BRANCH{a1:4d}{a2:4d}")
                lines.append(f"ENDBRANCH{a1:4d}{a2:4d}")
                rotatable_count += 1

        lines.append(f"TORSDOF {rotatable_count}")
        return "\n".join(lines)

    def _parse_output(self, log_file: str) -> Optional[float]:
        """解析 Vina 输出日志，提取最佳亲和力分数。"""
        try:
            best_affinity = None
            with open(log_file, "r") as f:
                in_table = False
                for line in f:
                    line = line.strip()
                    # Vina 输出格式: mode |   affinity | dist from best mode
                    #                  | (kcal/mol) | rmsd l.b.| rmsd u.b.
                    if "-----+------------+----------+----------" in line:
                        in_table = True
                        continue
                    if in_table and line and line[0].isdigit():
                        parts = line.split()
                        if len(parts) >= 2:
                            try:
                                affinity = float(parts[1])
                                if best_affinity is None or affinity < best_affinity:
                                    best_affinity = affinity
                            except ValueError:
                                continue
                    if in_table and not line:
                        break

            return best_affinity
        except FileNotFoundError:
            return None
        except Exception:
            return None
