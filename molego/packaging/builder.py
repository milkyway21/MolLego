"""
PackageBuilder: MoLego 可执行程序封装器。
使用 PyInstaller 将 MoLego 封装为独立可执行文件。
"""

from __future__ import annotations
import subprocess
import sys
from pathlib import Path
from typing import Optional


class PackageBuilder:
    """MoLego 可执行程序封装器。"""

    def __init__(
        self,
        project_root: Optional[str] = None,
        output_dir: str = "./dist",
    ):
        if project_root is None:
            project_root = str(Path(__file__).parent.parent.parent)
        self.project_root = Path(project_root)
        self.output_dir = Path(output_dir)

    def build(
        self,
        entry_point: str = "scripts/main.py",
        name: str = "molego",
        one_file: bool = True,
        console: bool = True,
        extra_args: Optional[list[str]] = None,
    ) -> bool:
        """使用 PyInstaller 构建可执行文件。

        Args:
            entry_point: 入口脚本路径
            name: 可执行文件名
            one_file: 是否打包为单文件
            console: 是否保留控制台窗口
            extra_args: 额外 PyInstaller 参数

        Returns:
            是否构建成功
        """
        cmd = [sys.executable, "-m", "PyInstaller"]

        if one_file:
            cmd.append("--onefile")
        if not console:
            cmd.append("--noconsole")

        cmd.extend([
            "--name", name,
            "--distpath", str(self.output_dir),
            "--workpath", str(self.project_root / "build"),
            "--specpath", str(self.project_root),
        ])

        # 添加隐藏导入
        hidden_imports = [
            "rdkit", "torch", "torch_geometric", "hydra",
            "molego", "molego.core", "molego.world_model",
            "molego.planner", "molego.constructor",
            "molego.scoring", "molego.affinity",
            "molego.search", "molego.inference",
            "molego.training", "molego.data", "molego.utils",
        ]
        for mod in hidden_imports:
            cmd.extend(["--hidden-import", mod])

        # 添加数据文件
        configs_dir = self.project_root / "configs"
        if configs_dir.exists():
            cmd.extend([
                "--add-data",
                f"{configs_dir}{';' if sys.platform == 'win32' else ':'}configs",
            ])

        if extra_args:
            cmd.extend(extra_args)

        entry_path = self.project_root / entry_point
        cmd.append(str(entry_path))

        print(f"Building: {' '.join(cmd)}")

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=600,
            )
            if result.returncode == 0:
                print(f"Build successful: {self.output_dir / name}")
                return True
            else:
                print(f"Build failed:\n{result.stderr}")
                return False
        except FileNotFoundError:
            print("PyInstaller not found. Install with: pip install pyinstaller")
            return False
        except subprocess.TimeoutExpired:
            print("Build timed out (10 minutes)")
            return False

    def build_docker(
        self,
        dockerfile_path: Optional[str] = None,
        tag: str = "molego:latest",
    ) -> bool:
        """构建 Docker 镜像。

        Args:
            dockerfile_path: Dockerfile 路径
            tag: 镜像标签

        Returns:
            是否构建成功
        """
        if dockerfile_path is None:
            dockerfile_path = str(self.project_root / "Dockerfile")

        if not Path(dockerfile_path).exists():
            print(f"Dockerfile not found at {dockerfile_path}")
            return False

        cmd = ["docker", "build", "-t", tag, "-f", dockerfile_path, str(self.project_root)]

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
            if result.returncode == 0:
                print(f"Docker build successful: {tag}")
                return True
            else:
                print(f"Docker build failed:\n{result.stderr}")
                return False
        except FileNotFoundError:
            print("Docker not found.")
            return False
