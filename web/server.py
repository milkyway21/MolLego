"""
MoLego Web Server — 后端 API
支持 Linux 启动训练/推理，Windows 查看状态。
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

logger = logging.getLogger("molego.web")

# ────────────────────────────────────────────
# 路径配置
# ────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
WEB_DIR = Path(__file__).parent.resolve()
CHECKPOINT_DIR = PROJECT_ROOT / "results" / "local_dev" / "checkpoints"
LOG_DIR = PROJECT_ROOT / "results" / "local_dev" / "logs"
DATA_DIR = PROJECT_ROOT / "data"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

# Fragment images directory
FRAGMENT_IMG_DIR = WEB_DIR / "fragment_images"

# ────────────────────────────────────────────
# 应用状态
# ────────────────────────────────────────────

class TaskStatus(str, Enum):
    IDLE = "idle"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class TaskInfo:
    task_id: str = ""
    task_type: str = ""  # "train" / "infer"
    status: TaskStatus = TaskStatus.IDLE
    pid: Optional[int] = None
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    config: dict = field(default_factory=dict)
    log_lines: list[str] = field(default_factory=list)
    error: Optional[str] = None


# 全局状态
tasks: dict[str, TaskInfo] = {}
ws_clients: list[WebSocket] = []
current_process: Optional[subprocess.Popen] = None


# ────────────────────────────────────────────
# FastAPI 应用
# ────────────────────────────────────────────

app = FastAPI(title="MoLego Web UI", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 挂载静态文件
static_dir = WEB_DIR / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# Serve fragment images
if FRAGMENT_IMG_DIR.exists():
    app.mount("/fragment_images", StaticFiles(directory=str(FRAGMENT_IMG_DIR)), name="fragment_images")


# ────────────────────────────────────────────
# API 模型
# ────────────────────────────────────────────

class TrainRequest(BaseModel):
    device: str = "cuda"
    checkpoint_dir: str = "./checkpoints"
    stage: int = 0  # 0=all, 1/2/3=specific
    epochs: Optional[int] = None
    lr: Optional[float] = None
    batch_size: Optional[int] = None


class InferRequest(BaseModel):
    device: str = "cuda"
    checkpoint: Optional[str] = None
    num_molecules: int = 10
    temperature: float = 1.0
    protein_pdb: Optional[str] = None
    ligand_sdf: Optional[str] = None


# ────────────────────────────────────────────
# 工具函数
# ────────────────────────────────────────────

def is_linux() -> bool:
    return sys.platform.startswith("linux")


def get_gpu_info() -> dict:
    """获取 GPU 信息。"""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free,temperature.gpu,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            gpus = []
            for line in result.stdout.strip().split("\n"):
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 6:
                    gpus.append({
                        "name": parts[0],
                        "memory_total_mb": int(parts[1]),
                        "memory_used_mb": int(parts[2]),
                        "memory_free_mb": int(parts[3]),
                        "temperature_c": int(parts[4]),
                        "utilization_pct": int(parts[5]),
                    })
            return {"available": True, "gpus": gpus, "count": len(gpus)}
    except Exception:
        pass
    return {"available": False, "gpus": [], "count": 0}


def get_project_stats() -> dict:
    """获取项目统计信息。"""
    stats = {
        "checkpoints": [],
        "data_dirs": {},
        "log_files": [],
    }

    # Checkpoints
    if CHECKPOINT_DIR.exists():
        for f in sorted(CHECKPOINT_DIR.glob("*.pt")):
            stats["checkpoints"].append({
                "name": f.name,
                "size_mb": round(f.stat().st_size / 1024 / 1024, 2),
                "modified": datetime.fromtimestamp(f.stat().st_mtime).isoformat(),
            })

    # Data directories
    for subdir in ["pdbbind", "crossdocked"]:
        d = DATA_DIR / subdir
        if d.exists():
            files = list(d.rglob("*"))
            stats["data_dirs"][subdir] = {
                "exists": True,
                "file_count": len([f for f in files if f.is_file()]),
                "total_size_mb": round(sum(f.stat().st_size for f in files if f.is_file()) / 1024 / 1024, 2),
            }
        else:
            stats["data_dirs"][subdir] = {"exists": False}

    # Log files
    if LOG_DIR.exists():
        for f in sorted(LOG_DIR.glob("*.log")):
            stats["log_files"].append({
                "name": f.name,
                "size_kb": round(f.stat().st_size / 1024, 2),
            })

    return stats


def get_model_config() -> dict:
    """读取模型配置。"""
    import yaml
    config = {}
    for name in ["config", "model/default", "training/default", "data/default"]:
        path = PROJECT_ROOT / "configs" / f"{name}.yaml"
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
                config[name.split("/")[0] if "/" in name else name] = cfg
    return config


# ────────────────────────────────────────────
# 分子碎片 API（RDKit 2D 结构图）
# ────────────────────────────────────────────

FRAGMENT_CATEGORY_META: dict[str, dict[str, str]] = {
    "brics": {
        "title_zh": "BRICS 标准碎片",
        "blurb": "基于 BRICS 断键规则的芳香 / 饱和环与常见杂环积木。",
    },
    "hbd": {
        "title_zh": "氢键供体 (HBD)",
        "blurb": "羟基、胺基、酰胺 N-H、磺酰胺、胍等氢键供体片段。",
    },
    "hba": {
        "title_zh": "氢键受体 (HBA)",
        "blurb": "醚、羰基、砜、硝基等氢键受体与配位原子。",
    },
    "hydrophobic": {
        "title_zh": "疏水片段",
        "blurb": "烷基、氟代烷基、芳香疏水面等。",
    },
    "aromatic_ring": {
        "title_zh": "芳香环模块",
        "blurb": "多环芳烃与常见药物杂芳香骨架。",
    },
    "polar": {
        "title_zh": "极性基团",
        "blurb": "羧酸、酰胺、磺酰胺、脲、酯等极性官能团。",
    },
    "pharmacophore": {
        "title_zh": "药效团片段",
        "blurb": "常见药效元素组合与官能团模式。",
    },
    "monocyclic": {
        "title_zh": "单环骨架",
        "blurb": "哌啶、哌嗪、吗啉等单环饱和 / 杂环。",
    },
    "fused_ring": {
        "title_zh": "稠环骨架",
        "blurb": "吲哚、喹啉、萘等稠合环系。",
    },
    "spiro_bridged": {
        "title_zh": "螺环 / 桥环",
        "blurb": "螺环、降莰烷、桥头等三维约束骨架。",
    },
    "linker": {
        "title_zh": "连接子 (Linker)",
        "blurb": "乙二醇、酰胺桥、炔 / 三唑连接等 linker 单元。",
    },
    "action_mapped": {
        "title_zh": "化学操作映射碎片",
        "blurb": "与 Chemical Action（供体 / 受体 / 芳香化等）显式对应的片段。",
    },
}


def _smiles_to_svg(
    smiles: str,
    width: int = 240,
    height: int = 160,
    fragment_name: str = "",
) -> Optional[str]:
    """将 SMILES 渲染为 SVG 字符串（RDKit）。"""
    try:
        from rdkit import Chem
        from rdkit.Chem.Draw import rdMolDraw2D

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            logger.warning(
                "RDKit MolFromSmiles 失败（无法绘制）。fragment=%s smiles=%r",
                fragment_name or "?",
                smiles,
            )
            return None
        d2d = rdMolDraw2D.MolDraw2DSVG(width, height)
        opts = d2d.drawOptions()
        opts.clearBackground = True
        try:
            opts.setBackgroundColour((1.0, 1.0, 1.0, 1.0))
        except Exception:
            pass
        d2d.DrawMolecule(mol)
        d2d.FinishDrawing()
        return d2d.GetDrawingText()
    except Exception as e:
        logger.warning(
            "RDKit 绘制 SVG 异常。fragment=%s smiles=%r err=%s",
            fragment_name or "?",
            smiles,
            e,
        )
        return None


def _serialize_fragment_token(frag) -> dict:
    action = None
    if frag.chemical_action_type is not None:
        action = frag.chemical_action_type.value

    svg = _smiles_to_svg(frag.smiles, fragment_name=frag.name) if frag.smiles else None

    # Check if pre-rendered PNG exists
    img_url = None
    if frag.name and FRAGMENT_IMG_DIR.exists():
        img_path = FRAGMENT_IMG_DIR / f"{frag.name}.png"
        if img_path.exists():
            img_url = f"/fragment_images/{frag.name}.png"

    # pharmacophore 可能含 numpy / 非 JSON 类型，保守处理
    pharma = {}
    if frag.pharmacophore:
        for k, v in frag.pharmacophore.items():
            if isinstance(v, (bool, int, float, str)) or v is None:
                pharma[str(k)] = v
            else:
                pharma[str(k)] = str(v)

    return {
        "name": frag.name,
        "smiles": frag.smiles,
        "h_bond_type": frag.h_bond_type,
        "action": action,
        "interaction_matching_types": list(frag.interaction_matching_types or []),
        "pharmacophore": pharma,
        "svg": svg,
        "img_url": img_url,
    }


def build_fragments_payload() -> dict:
    """从 fragment_database 构建前端展示用 JSON。"""
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from molego.planner.fragment_database import (
        ALL_FRAGMENT_CATEGORIES,
        get_fragment_stats,
    )

    stats = get_fragment_stats()
    rdkit_ok = _smiles_to_svg("C") is not None

    categories_out: list[dict] = []
    # 固定顺序，便于阅读
    order = [
        "brics", "hbd", "hba", "hydrophobic", "aromatic_ring", "polar",
        "pharmacophore", "monocyclic", "fused_ring", "spiro_bridged",
        "linker", "action_mapped",
    ]
    for cid in order:
        if cid not in ALL_FRAGMENT_CATEGORIES:
            continue
        meta = FRAGMENT_CATEGORY_META.get(cid, {"title_zh": cid, "blurb": ""})
        frags = ALL_FRAGMENT_CATEGORIES[cid]
        categories_out.append({
            "id": cid,
            "title_zh": meta["title_zh"],
            "blurb": meta["blurb"],
            "count": len(frags),
            "fragments": [_serialize_fragment_token(f) for f in frags],
        })

    return {
        "stats": stats,
        "categories": categories_out,
        "rdkit_available": rdkit_ok,
    }


async def broadcast_ws(message: dict):
    """向所有 WebSocket 客户端广播消息。"""
    dead = []
    for client in ws_clients:
        try:
            await client.send_json(message)
        except Exception:
            dead.append(client)
    for d in dead:
        ws_clients.remove(d)


# ────────────────────────────────────────────
# API 路由
# ────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def root():
    """返回主页。"""
    html_path = WEB_DIR / "index.html"
    if html_path.exists():
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))
    return HTMLResponse(content="<h1>MoLego Web UI</h1><p>index.html not found</p>")


@app.get("/api/status")
async def get_status():
    """获取系统状态。"""
    return {
        "platform": sys.platform,
        "is_linux": is_linux(),
        "gpu": get_gpu_info(),
        "python_version": sys.version,
        "project_root": str(PROJECT_ROOT),
        "can_launch_tasks": is_linux(),
    }


@app.get("/api/project")
async def get_project():
    """获取项目信息。"""
    return get_project_stats()


@app.get("/api/config")
async def get_config():
    """获取配置信息。"""
    return get_model_config()


@app.get("/api/fragments")
def get_fragments():
    """
    返回全部碎片词汇（含 RDKit 生成的 2D 结构 SVG）。
    需已安装 molego 包及其依赖（含 torch、rdkit）。
    """
    try:
        return build_fragments_payload()
    except ImportError as e:
        raise HTTPException(
            status_code=503,
            detail=f"无法导入碎片数据库（请从项目根安装 molego：pip install -e .）：{e}",
        ) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/api/tasks")
async def list_tasks():
    """列出所有任务。"""
    return {
        task_id: {
            "task_id": t.task_id,
            "task_type": t.task_type,
            "status": t.status.value,
            "pid": t.pid,
            "start_time": t.start_time,
            "end_time": t.end_time,
            "error": t.error,
            "log_lines_count": len(t.log_lines),
        }
        for task_id, t in tasks.items()
    }


@app.get("/api/tasks/{task_id}")
async def get_task(task_id: str):
    """获取任务详情。"""
    if task_id not in tasks:
        raise HTTPException(status_code=404, detail="Task not found")
    t = tasks[task_id]
    return {
        "task_id": t.task_id,
        "task_type": t.task_type,
        "status": t.status.value,
        "pid": t.pid,
        "start_time": t.start_time,
        "end_time": t.end_time,
        "config": t.config,
        "log_lines": t.log_lines[-200:],  # 最近 200 行
        "error": t.error,
    }


@app.get("/api/tasks/{task_id}/logs")
async def get_task_logs(task_id: str, offset: int = 0):
    """获取任务日志。"""
    if task_id not in tasks:
        raise HTTPException(status_code=404, detail="Task not found")
    t = tasks[task_id]
    return {
        "task_id": task_id,
        "total_lines": len(t.log_lines),
        "lines": t.log_lines[offset:],
    }


@app.post("/api/train")
async def start_training(req: TrainRequest):
    """启动训练任务（仅 Linux）。"""
    if not is_linux():
        raise HTTPException(
            status_code=400,
            detail="Training can only be launched on Linux with GPU support. "
                   "Current platform: " + sys.platform
        )

    # 检查是否已有任务在运行
    for t in tasks.values():
        if t.status == TaskStatus.RUNNING:
            raise HTTPException(status_code=400, detail=f"Task {t.task_id} is still running")

    task_id = f"train_{int(time.time())}"
    task = TaskInfo(
        task_id=task_id,
        task_type="train",
        status=TaskStatus.RUNNING,
        start_time=datetime.now().isoformat(),
        config=req.dict(),
    )
    tasks[task_id] = task

    # 启动训练进程
    cmd = [
        sys.executable, "-m", "scripts.main", "train",
        "--device", req.device,
        "--checkpoint-dir", req.checkpoint_dir,
    ]

    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            cwd=str(PROJECT_ROOT),
            bufsize=1,
        )
        task.pid = process.pid

        # 异步读取输出
        async def read_output():
            global current_process
            current_process = process
            try:
                for line in iter(process.stdout.readline, ""):
                    line = line.rstrip()
                    task.log_lines.append(line)
                    await broadcast_ws({
                        "type": "log",
                        "task_id": task_id,
                        "line": line,
                    })
                process.wait()
                task.status = TaskStatus.COMPLETED if process.returncode == 0 else TaskStatus.FAILED
                if process.returncode != 0:
                    task.error = f"Process exited with code {process.returncode}"
            except Exception as e:
                task.status = TaskStatus.FAILED
                task.error = str(e)
            finally:
                task.end_time = datetime.now().isoformat()
                current_process = None
                await broadcast_ws({"type": "task_update", "task_id": task_id, "status": task.status.value})

        asyncio.create_task(read_output())

    except Exception as e:
        task.status = TaskStatus.FAILED
        task.error = str(e)
        task.end_time = datetime.now().isoformat()

    return {"task_id": task_id, "status": task.status.value}


@app.post("/api/infer")
async def start_inference(req: InferRequest):
    """启动推理任务（仅 Linux）。"""
    if not is_linux():
        raise HTTPException(
            status_code=400,
            detail="Inference can only be launched on Linux with GPU support."
        )

    for t in tasks.values():
        if t.status == TaskStatus.RUNNING:
            raise HTTPException(status_code=400, detail=f"Task {t.task_id} is still running")

    task_id = f"infer_{int(time.time())}"
    task = TaskInfo(
        task_id=task_id,
        task_type="infer",
        status=TaskStatus.RUNNING,
        start_time=datetime.now().isoformat(),
        config=req.dict(),
    )
    tasks[task_id] = task

    cmd = [
        sys.executable, "-m", "scripts.main", "infer",
        "--device", req.device,
    ]
    if req.checkpoint:
        cmd.extend(["--checkpoint", req.checkpoint])

    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            cwd=str(PROJECT_ROOT),
            bufsize=1,
        )
        task.pid = process.pid

        async def read_output():
            global current_process
            current_process = process
            try:
                for line in iter(process.stdout.readline, ""):
                    line = line.rstrip()
                    task.log_lines.append(line)
                    await broadcast_ws({
                        "type": "log",
                        "task_id": task_id,
                        "line": line,
                    })
                process.wait()
                task.status = TaskStatus.COMPLETED if process.returncode == 0 else TaskStatus.FAILED
                if process.returncode != 0:
                    task.error = f"Process exited with code {process.returncode}"
            except Exception as e:
                task.status = TaskStatus.FAILED
                task.error = str(e)
            finally:
                task.end_time = datetime.now().isoformat()
                current_process = None
                await broadcast_ws({"type": "task_update", "task_id": task_id, "status": task.status.value})

        asyncio.create_task(read_output())

    except Exception as e:
        task.status = TaskStatus.FAILED
        task.error = str(e)
        task.end_time = datetime.now().isoformat()

    return {"task_id": task_id, "status": task.status.value}


@app.post("/api/tasks/{task_id}/stop")
async def stop_task(task_id: str):
    """停止运行中的任务。"""
    if task_id not in tasks:
        raise HTTPException(status_code=404, detail="Task not found")
    task = tasks[task_id]
    if task.status != TaskStatus.RUNNING:
        raise HTTPException(status_code=400, detail="Task is not running")
    if task.pid:
        try:
            if current_process is not None and current_process.pid == task.pid:
                current_process.terminate()
            else:
                import signal
                if sys.platform == "win32":
                    os.kill(task.pid, signal.SIGTERM)
                else:
                    os.kill(task.pid, signal.SIGTERM)
            task.status = TaskStatus.FAILED
            task.error = "Stopped by user"
            task.end_time = datetime.now().isoformat()
        except ProcessLookupError:
            task.status = TaskStatus.FAILED
            task.error = "Process already terminated"
    return {"task_id": task_id, "status": task.status.value}


@app.get("/api/architecture")
async def get_architecture():
    """获取模型架构信息。"""
    return {
        "layers": [
            {
                "name": "Interaction World Model (Stage 1 · 21.94M)",
                "modules": [
                    {"name": "SE(3) Pocket Encoder", "params": "20.47M · 8-layer SE(3)-Transformer H=512", "status": "implemented"},
                    {"name": "Interaction Field Analyzer", "params": "0.46M · intensity/type/hbond/priority heads", "status": "implemented"},
                    {"name": "Multi-Hotspot Engine", "params": "1.01M · scorer + fragment matcher", "status": "implemented"},
                ],
            },
            {
                "name": "Molecular Planner (Stage 2 · 44.52M)",
                "modules": [
                    {"name": "Transformer Decoder", "params": "25.60M · 6-layer H=512 SwiGLU FFN=1408", "status": "implemented"},
                    {"name": "Chemical Action Predictor", "params": "16.96M · 4-layer Transformer", "status": "implemented"},
                    {"name": "Fragment Selector", "params": "0.74M · MLP vocab=200", "status": "implemented"},
                    {"name": "Geometry Predictor", "params": "0.51M · coord/torsion/energy heads", "status": "implemented"},
                    {"name": "Attachment + Score Predictors", "params": "0.33M", "status": "implemented"},
                ],
            },
            {
                "name": "Geometric Constructor (Stage 3 · 7.97M)",
                "modules": [
                    {"name": "Diffusion Geometric Refiner", "params": "7.97M · 6-layer DenoiseBlock H=256", "status": "implemented"},
                    {"name": "Geometry Constraint Engine", "params": "N/A · rule-based", "status": "implemented"},
                    {"name": "Molecular Validator", "params": "N/A · rule-based", "status": "implemented"},
                ],
            },
            {
                "name": "Affinity & Scoring (3.06M)",
                "modules": [
                    {"name": "Surrogate Predictor (EquiBind)", "params": "2.40M · GNN H=256 4-layer", "status": "implemented"},
                    {"name": "Scoring System", "params": "0.66M · interaction scorer", "status": "implemented"},
                    {"name": "VinaDock Engine", "params": "N/A · external tool", "status": "implemented"},
                ],
            },
        ],
        "training_stages": [
            {"stage": 1, "name": "Interaction Foundation Model", "epochs": 50, "lr": 1e-4},
            {"stage": 2, "name": "AR Molecular Planner", "epochs": 30, "lr": 5e-5},
            {"stage": 3, "name": "Diffusion Refiner", "epochs": 20, "lr": 1e-5},
            {"stage": 4, "name": "Joint Finetune", "epochs": 5, "lr": 1e-6},
        ],
    }


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket 端点 — 实时日志推送。"""
    await websocket.accept()
    ws_clients.append(websocket)
    try:
        while True:
            # 保持连接，接收客户端消息（如 ping）
            data = await websocket.receive_text()
            if data == "ping":
                await websocket.send_json({"type": "pong"})
    except WebSocketDisconnect:
        if websocket in ws_clients:
            ws_clients.remove(websocket)


# ────────────────────────────────────────────
# 启动入口
# ────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(description="MoLego Web Server")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind")
    parser.add_argument("--port", type=int, default=8080, help="Port to bind")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    args = parser.parse_args()

    import uvicorn
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
