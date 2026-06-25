@echo off
REM MoLego Web Server 启动脚本 (Windows — 仅查看模式)
REM 用法: start_web.bat [port]

cd /d "%~dp0\.."

set PORT=%1
if "%PORT%"=="" set PORT=8080

echo ============================================
echo   MoLego Web Server (Windows — 查看模式)
echo   Interaction-driven Geometric Molecular
echo   World Model
echo ============================================
echo.
echo   Port: %PORT%
echo   URL:  http://localhost:%PORT%
echo   注意: Windows 下无法启动训练/推理任务
echo         仅支持查看状态和配置
echo.

REM 检查依赖
python -c "import fastapi" 2>nul
if errorlevel 1 (
    echo Installing web dependencies...
    pip install -r web\requirements.txt -q
)

REM 启动
python -m web.server --host 127.0.0.1 --port %PORT%
