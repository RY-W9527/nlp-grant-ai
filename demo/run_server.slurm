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
PROJECT_ROOT="/vol/gpudata/lz925-nlp/nlp-grant-ai"
VENV_PATH="/vol/gpudata/lz925-nlp/nlp-grant-ai/.venv"

OLLAMA_ROOT="${OLLAMA_ROOT:-/vol/gpudata/lz925-nlp/ollama}"

cd "$PROJECT_ROOT"
mkdir -p logs

# 2) 环境
source "$VENV_PATH/bin/activate"
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"

# 3) 服务参数
export HOST=0.0.0.0
export PORT=8000
export FEATURE_MODEL="${FEATURE_MODEL:-qwen3:30b}"
export AUTO_PULL_MODEL="${AUTO_PULL_MODEL:-0}"
export FEATURE_OUTPUT_DIR="$PROJECT_ROOT/data/samples/features_out"
export FEATURE_CACHE_DIR="$PROJECT_ROOT/data/samples/.llm_cache"
export OLLAMA_HOST=127.0.0.1:11434
# Keep caller-provided model store (e.g. /homes/lz925/scratch/ollama-models) if present.
export OLLAMA_MODELS="${OLLAMA_MODELS:-$OLLAMA_ROOT/models}"

# 3.1) 定位 ollama 可执行文件（无论是否已在运行都需要）
if [[ -x "$OLLAMA_ROOT/bin/ollama" ]]; then
  OLLAMA_BIN="$OLLAMA_ROOT/bin/ollama"
elif [[ -x "$OLLAMA_ROOT/ollama" ]]; then
  OLLAMA_BIN="$OLLAMA_ROOT/ollama"
else
  echo "ERROR: ollama binary not found in $OLLAMA_ROOT"
  exit 1
fi

# 4) 启动 ollama（如果没启动）
if ! curl -s "http://127.0.0.1:11434/api/tags" >/dev/null 2>&1; then
  nohup "$OLLAMA_BIN" serve > "$PROJECT_ROOT/logs/ollama-${SLURM_JOB_ID}.log" 2>&1 &
  OLLAMA_PID=$!
  trap '[[ -n "${OLLAMA_PID:-}" ]] && kill ${OLLAMA_PID} || true' EXIT

  for i in {1..60}; do
    curl -s "http://127.0.0.1:11434/api/tags" >/dev/null 2>&1 && break
    sleep 2
  done
fi

# 4.1) 预检查本地模型，避免运行时才报 model not found
echo "Checking local Ollama models..."
MODEL_LIST="$("$OLLAMA_BIN" list 2>/dev/null || true)"
echo "$MODEL_LIST"

# 统计除表头外的模型行数
MODEL_COUNT="$(printf "%s\n" "$MODEL_LIST" | awk 'NR>1 && NF>0 {count++} END {print count+0}')"
if [[ "$MODEL_COUNT" -eq 0 ]]; then
  if [[ "$AUTO_PULL_MODEL" == "1" ]]; then
    echo "No local models found. Pulling '$FEATURE_MODEL'..."
    "$OLLAMA_BIN" pull "$FEATURE_MODEL"
  else
    echo "ERROR: No local models found in OLLAMA_MODELS=$OLLAMA_MODELS"
    echo "Set AUTO_PULL_MODEL=1 or run: $OLLAMA_BIN pull $FEATURE_MODEL"
    exit 1
  fi
fi

if ! "$OLLAMA_BIN" list | grep -q "$FEATURE_MODEL"; then
  if [[ "$AUTO_PULL_MODEL" == "1" ]]; then
    echo "Model '$FEATURE_MODEL' not found locally. Pulling..."
    "$OLLAMA_BIN" pull "$FEATURE_MODEL"
  else
    echo "ERROR: Requested model '$FEATURE_MODEL' not found locally."
    echo "Available models:"
    "$OLLAMA_BIN" list || true
    echo "Use an available model, e.g. export FEATURE_MODEL=<name> before sbatch."
    echo "Or set AUTO_PULL_MODEL=1 to auto pull."
    exit 1
  fi
fi

# 5) 启动后端
python3 -m demo.server
