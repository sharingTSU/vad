@echo off
chcp 65001 >nul
echo ==========================================
echo Silero VAD + WeNet 语音识别服务启动脚本
echo ==========================================
echo.

set SCRIPT_DIR=%~dp0
set SERVER_DIR=%SCRIPT_DIR%server

cd /d "%SERVER_DIR%"

if not exist "venv" (
    echo 创建虚拟环境...
    python -m venv venv
)

echo 激活虚拟环境...
call venv\Scripts\activate.bat

echo 安装依赖...
pip install -r requirements.txt

echo.
echo 配置选项：
echo 1. 使用默认配置启动 (localhost:8000, CPU, firered模型)
echo 2. 使用GPU启动
echo 3. 自定义端口启动
echo 4. 查看帮助
echo.

set /p choice="请选择配置选项 [1-4]: "

if "%choice%"=="1" (
    echo 使用默认配置启动...
    python app.py
) else if "%choice%"=="2" (
    echo 使用GPU启动...
    python app.py --device cuda
) else if "%choice%"=="3" (
    set /p port="请输入端口号: "
    set /p model="请输入模型名称 (默认 firered): "
    if "%model%"=="" set model=firered
    echo 在端口 %port% 上使用模型 %model% 启动...
    python app.py --port %port% --model %model%
) else if "%choice%"=="4" (
    python app.py --help
) else (
    echo 无效选项，使用默认配置启动...
    python app.py
)

pause
