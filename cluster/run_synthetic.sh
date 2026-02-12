#!/bin/bash
#SBATCH --job-name=synth_gen
#SBATCH --output=/vol/gpudata/tx422-xsx/log/synth_log_%j.txt
#SBATCH --error=/vol/gpudata/tx422-xsx/log/synth_err_%j.txt
#SBATCH --partition=a30
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=05:00:00

# === 0. Config (override via env: SYNTH_TARGET=1 sbatch ...) ===
SYNTH_TARGET="${SYNTH_TARGET:-30}"

# === 1. Path ===
export PROJECT_ROOT="/vol/gpudata/tx422-xsx"
export OLLAMA_ROOT="$PROJECT_ROOT/ollama"
export OLLAMA_MODELS="$PROJECT_ROOT/ollama_models"
export OLLAMA_HOST=127.0.0.1:11434

TARGET_MODEL="qwen2.5:14b"

cd $PROJECT_ROOT/nlp-grant-ai

echo "=== Job Info ==="
echo "Host: $(hostname)"
echo "Date: $(date)"
nvidia-smi

# === 2. Activate venv ===
if [[ -f "$PROJECT_ROOT/venv/bin/activate" ]]; then
    source "$PROJECT_ROOT/venv/bin/activate"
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

# === 5. Check model ===
if "$OLLAMA_BIN" list | grep -q "$TARGET_MODEL"; then
    echo "Model $TARGET_MODEL found"
else
    echo "Error: Model $TARGET_MODEL not found"
    "$OLLAMA_BIN" list
    kill $SERVER_PID
    exit 1
fi

# === 6. Run synthetic generation ===
echo "Generating synthetic data (target=$SYNTH_TARGET per class)..."

python cluster/generate_synthetic.py \
  --input "$PROJECT_ROOT/nlp-grant-ai/data/features_out/filtered_jsons" \
  --output "$PROJECT_ROOT/nlp-grant-ai/data/synthetic_out" \
  --target "$SYNTH_TARGET" \
  --model "$TARGET_MODEL" \
  --cache-dir "$PROJECT_ROOT/nlp-grant-ai/data/.synth_cache"

EXIT_CODE=$?

# === 7. Cleanup ===
kill $SERVER_PID

if [ $EXIT_CODE -eq 0 ]; then
    echo "Done"
else
    echo "Failed with exit code $EXIT_CODE"
fi

exit $EXIT_CODE
