#!/bin/bash
#SBATCH --job-name=nlp-grant-api
#SBATCH --output=logs/server-%j.out
#SBATCH --error=logs/server-%j.err
#SBATCH --time=01:00:00
#SBATCH --partition=a30
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

set -euo pipefail

# 1) 项目路径
PROJECT_ROOT="/vol/gpudata/lz925-lz925-llm_project/nlp-grant-ai"
VENV_PATH="/vol/gpudata/lz925-lz925-llm_project/venv"

OLLAMA_ROOT="/vol/gpudata/lz925-lz925-llm_project/ollama"

cd "$PROJECT_ROOT"
mkdir -p logs

# 2) 环境
source "$VENV_PATH/bin/activate"
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"

# 3) 服务参数
export HOST=0.0.0.0
export PORT=8000
export FEATURE_MODEL="${FEATURE_MODEL:-qwen2.5:14b}"
export FEATURE_OUTPUT_DIR="$PROJECT_ROOT/data/samples/features_out"
export FEATURE_CACHE_DIR="$PROJECT_ROOT/data/samples/.llm_cache"
export OLLAMA_HOST=127.0.0.1:11434
export OLLAMA_MODELS="$OLLAMA_ROOT/models"

# 4) 启动 ollama（如果没启动）
if ! curl -s "http://127.0.0.1:11434/api/tags" >/dev/null 2>&1; then
  if [[ -x "$OLLAMA_ROOT/bin/ollama" ]]; then
    OLLAMA_BIN="$OLLAMA_ROOT/bin/ollama"
  elif [[ -x "$OLLAMA_ROOT/ollama" ]]; then
    OLLAMA_BIN="$OLLAMA_ROOT/ollama"
  else
    echo "ERROR: ollama binary not found in $OLLAMA_ROOT"
    exit 1
  fi

  nohup "$OLLAMA_BIN" serve > "$PROJECT_ROOT/logs/ollama-${SLURM_JOB_ID}.log" 2>&1 &
  OLLAMA_PID=$!
  trap '[[ -n "${OLLAMA_PID:-}" ]] && kill ${OLLAMA_PID} || true' EXIT

  for i in {1..60}; do
    curl -s "http://127.0.0.1:11434/api/tags" >/dev/null 2>&1 && break
    sleep 2
  done
fi

# 5) 启动后端
python3 -m demo.server

