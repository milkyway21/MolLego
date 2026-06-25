#!/bin/bash
# MoLego Web Server 启动脚本 (Linux)
# 用法: bash start_web.sh [--port 8080] [--host 0.0.0.0]

set -e
cd "$(dirname "$0")/.."

PORT=${1:-8080}
HOST=${2:-0.0.0.0}

echo "============================================"
echo "  MoLego Web Server"
echo "  Interaction-driven Geometric Molecular"
echo "  World Model"
echo "============================================"
echo ""
echo "  Host: $HOST"
echo "  Port: $PORT"
echo "  URL:  http://localhost:$PORT"
echo ""

# 检查依赖
if ! python -c "import fastapi" 2>/dev/null; then
    echo "Installing web dependencies..."
    pip install -r web/requirements.txt -q
fi

# 启动
python -m web.server --host "$HOST" --port "$PORT"
