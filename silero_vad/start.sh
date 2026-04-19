#!/bin/bash

echo "=========================================="
echo "Silero VAD + WeNet 语音识别服务启动脚本"
echo "=========================================="
echo ""

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVER_DIR="${SCRIPT_DIR}/server"

echo "检查并安装系统依赖..."
sudo apt-get update
sudo apt-get install -y python3 python3-pip python3-venv git sox libsox-dev build-essential

cd "${SERVER_DIR}"

if [ ! -d "venv" ]; then
    echo "创建虚拟环境..."
    python3 -m venv venv
fi

echo "激活虚拟环境..."
source venv/bin/activate

echo "升级pip..."
pip install --upgrade pip

echo "安装依赖..."
pip install -r requirements.txt

echo ""
echo "配置选项："
echo "1. 使用默认配置启动 (localhost:8000, CPU, firered模型)"
echo "2. 使用GPU启动"
echo "3. 自定义端口启动"
echo "4. 查看帮助"
echo ""

read -p "请选择配置选项 [1-4]: " choice

case $choice in
    1)
        echo "使用默认配置启动..."
        python app.py
        ;;
    2)
        echo "使用GPU启动..."
        python app.py --device cuda
        ;;
    3)
        read -p "请输入端口号: " port
        read -p "请输入模型名称 (默认 firered): " model
        model=${model:-firered}
        echo "在端口 ${port} 上使用模型 ${model} 启动..."
        python app.py --port ${port} --model ${model}
        ;;
    4)
        python app.py --help
        ;;
    *)
        echo "无效选项，使用默认配置启动..."
        python app.py
        ;;
esac
