#!/bin/bash
#SBATCH --job-name=nlp-grant-api
#SBATCH --output=logs/server-%j.out
#SBATCH --error=logs/server-%j.err
#SBATCH --time=05:00:00
#SBATCH --partition=a30
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G

set -euo pipefail

mkdir -p logs

# === 1. 路径设置 ===
export PROJECT_ROOT="/vol/gpudata/lz925-lz925-llm_project"
export OLLAMA_ROOT="$PROJECT_ROOT/ollama"
export OLLAMA_MODELS="$OLLAMA_ROOT/models"
export OLLAMA_HOST=127.0.0.1:11434

# 指定模型
export FEATURE_MODEL="qwen2.5:14b"

cd "$PROJECT_ROOT"

echo "=== Job Info ==="
echo "Host: $(hostname)"
echo "Date: $(date)"
nvidia-smi || true

# === 2. 激活虚拟环境 (venv) ===
if [[ -f "$PROJECT_ROOT/venv/bin/activate" ]]; then
    source "$PROJECT_ROOT/venv/bin/activate"
    echo "Activated virtual environment: $PROJECT_ROOT/venv"
else
    echo "Error: Virtual environment not found!"
    exit 1
fi

# === 3. 查找并启动 Ollama ===
if [[ -f "$OLLAMA_ROOT/bin/ollama" ]]; then
    OLLAMA_BIN="$OLLAMA_ROOT/bin/ollama"
elif [[ -f "$OLLAMA_ROOT/ollama" ]]; then
    OLLAMA_BIN="$OLLAMA_ROOT/ollama"
else
    echo "CRITICAL ERROR: Could not find 'ollama' executable in $OLLAMA_ROOT"
    exit 1
fi

chmod +x "$OLLAMA_BIN"
pkill -u $(whoami) -f "ollama serve" || true

echo "Starting Ollama server..."
nohup "$OLLAMA_BIN" serve > "$OLLAMA_ROOT/ollama_server.log" 2>&1 &
SERVER_PID=$!

echo "Waiting for Ollama to initialize..."
READY=0
for ((i=1; i<=60; i++)); do
    if curl -s http://127.0.0.1:11434/api/tags >/dev/null; then
        echo "Ollama is ready!"
        READY=1
        break
    fi
    sleep 2
done

if [[ $READY -eq 0 ]]; then
    echo "Error: Ollama failed to start within 120 seconds."
    cat "$OLLAMA_ROOT/ollama_server.log" || true
    kill $SERVER_PID || true
    exit 1
fi

echo "Checking for model: $FEATURE_MODEL"
if "$OLLAMA_BIN" list | grep -q "$FEATURE_MODEL"; then
    echo "Model '$FEATURE_MODEL' found."
else
    echo "CRITICAL ERROR: Model '$FEATURE_MODEL' not found!"
    "$OLLAMA_BIN" list || true
    kill $SERVER_PID || true
    exit 1
fi

# === 4. 启动 Web 服务 ===
export HOST=0.0.0.0
export PORT=8000
export FEATURE_OUTPUT_DIR="$PROJECT_ROOT/data/samples/features_out"
export FEATURE_CACHE_DIR="$PROJECT_ROOT/data/samples/.llm_cache"

cleanup() {
    echo "Stopping Ollama server (PID $SERVER_PID)..."
    kill $SERVER_PID || true
}
trap cleanup EXIT

python -m demo.server
