#!/bin/bash
set -euo pipefail

# ============================================================
#  AutoDL 一键启动脚本
#  用法: bash start.sh
# ============================================================

PROJECT_DIR="/root/autodl-tmp/nlp-grant-ai"
OLLAMA_BIN="/root/autodl-tmp/ollama/bin/ollama"
VENV_DIR="$PROJECT_DIR/.venv"

# ── Ollama 配置 ──
export OLLAMA_HOST="http://127.0.0.1:11434"
export OLLAMA_MODELS="/root/autodl-tmp/ollama_models"
MODEL_NAME="qwen3:30b"

# ── FastAPI 配置 ──
export HOST="0.0.0.0"
export PORT="6006"
export FEATURE_MODEL="$MODEL_NAME"

# ── 1. 启动 Ollama ──
echo ">>> Starting Ollama server..."
nohup "$OLLAMA_BIN" serve > /tmp/ollama.log 2>&1 &
OLLAMA_PID=$!
echo "    Ollama PID: $OLLAMA_PID"

# 等待 Ollama 就绪
echo ">>> Waiting for Ollama to be ready..."
for i in $(seq 1 30); do
    if curl -sf http://127.0.0.1:11434/ > /dev/null 2>&1; then
        echo "    Ollama is ready."
        break
    fi
    if [ "$i" -eq 30 ]; then
        echo "    ERROR: Ollama failed to start within 30s. Check /tmp/ollama.log"
        exit 1
    fi
    sleep 1
done

# ─��� 2. 检查模型是否存在，不存在则拉取 ──
if ! "$OLLAMA_BIN" list | grep -q "$MODEL_NAME"; then
    echo ">>> Model $MODEL_NAME not found, pulling..."
    "$OLLAMA_BIN" pull "$MODEL_NAME"
else
    echo ">>> Model $MODEL_NAME already available."
fi

# ── 3. 虚拟环境 ──
cd "$PROJECT_DIR"
if [ ! -d "$VENV_DIR" ]; then
    echo ">>> Creating virtual environment..."
    python -m venv "$VENV_DIR"
fi
echo ">>> Activating virtual environment..."
source "$VENV_DIR/bin/activate"

# ── 4. 安装依赖 ──
if [ ! -f "$VENV_DIR/.deps_installed" ]; then
    echo ">>> Installing dependencies..."
    pip install -r requirements.txt
    python -m spacy download en_core_web_sm
    touch "$VENV_DIR/.deps_installed"
else
    echo ">>> Dependencies already installed."
fi

# ── 5. 启动 FastAPI 服务 ──
echo ">>> Starting FastAPI server on port $PORT..."
echo "    Access via SSH tunnel: ssh -CNg -L 6006:127.0.0.1:6006 root@<your-ip> -p <ssh-port>"
echo "    Then open: http://127.0.0.1:6006"
python -m demo.server
