#!/bin/bash
#SBATCH --job-name=synth_gen
#SBATCH --output=/vol/gpudata/yw8025-yw8025/log/synth_log_%j.txt
#SBATCH --error=/vol/gpudata/yw8025-yw8025/log/synth_err_%j.txt
#SBATCH --partition=a30
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=05:00:00

# === 0. Config (override via env: SYNTH_TARGET=1 sbatch ...) ===
SYNTH_TARGET="${SYNTH_TARGET:-30}"

# === 1. Path ===
REPO_ROOT="/vol/gpudata/yw8025-yw8025/nlp-grant-ai"
export OLLAMA_ROOT="/vol/gpudata/yw8025-yw8025/ollama"
export OLLAMA_MODELS="/vol/gpudata/yw8025-yw8025/ollama_models"
export OLLAMA_HOST=127.0.0.1:11434

TARGET_MODEL="qwen3:30b"

cd "$REPO_ROOT"

echo "=== Job Info ==="
echo "Host: $(hostname)"
echo "Date: $(date)"
nvidia-smi

# === 2. Activate venv ===
if [[ -f "$REPO_ROOT/venv/bin/activate" ]]; then
    source "$REPO_ROOT/venv/bin/activate"
    echo "Activated venv"
else
    echo "Error: venv not found"
    exit 1
fi

# === 3. Start Ollama ===
if [[ -f "$OLLAMA_ROOT/bin/ollama" ]]; then
    OLLAMA_BIN="$OLLAMA_ROOT/bin/ollama"
elif [[ -f "$OLLAMA_ROOT/ollama" ]]; then
    OLLAMA_BIN="$OLLAMA_ROOT/ollama"
else
    echo "Error: ollama not found"
    exit 1
fi

chmod +x "$OLLAMA_BIN"
pkill -u $(whoami) -f "ollama serve" || true

nohup "$OLLAMA_BIN" serve > "$OLLAMA_ROOT/ollama_server.log" 2>&1 &
SERVER_PID=$!

# === 4. Wait for Ollama ===
READY=0
for ((i=1; i<=60; i++)); do
    if curl -s http://127.0.0.1:11434/api/tags >/dev/null; then
        echo "Ollama ready"
        READY=1
        break
    fi
    sleep 2
done

if [[ $READY -eq 0 ]]; then
    echo "Error: Ollama failed to start"
    kill $SERVER_PID
    exit 1
fi

# === 5. Check/pull model ===
if "$OLLAMA_BIN" list | grep -q "$TARGET_MODEL"; then
    echo "Model $TARGET_MODEL found"
else
    echo "Model $TARGET_MODEL not found, pulling..."
    "$OLLAMA_BIN" pull "$TARGET_MODEL"
    if [[ $? -ne 0 ]]; then
        echo "Error: Failed to pull $TARGET_MODEL"
        kill $SERVER_PID
        exit 1
    fi
    echo "Model $TARGET_MODEL pulled successfully"
fi

# === 6. Run synthetic generation ===
echo "Generating synthetic data (target=$SYNTH_TARGET per class)..."

python cluster/generate_synthetic.py \
  --input "$REPO_ROOT/data/features_out" \
  --output "$REPO_ROOT/data/synthetic_out" \
  --target "$SYNTH_TARGET" \
  --model "$TARGET_MODEL" \
  --cache-dir "$REPO_ROOT/data/.synth_cache"

EXIT_CODE=$?

# === 7. Cleanup ===
kill $SERVER_PID

if [ $EXIT_CODE -eq 0 ]; then
    echo "Done"
else
    echo "Failed with exit code $EXIT_CODE"
fi

exit $EXIT_CODE
