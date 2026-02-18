#!/bin/bash
#SBATCH --job-name=qwen_14b_batch_feature_extraction
#SBATCH --output=/vol/gpudata/tx422-xsx/log/qwen_log_%A_%a.txt
#SBATCH --error=/vol/gpudata/tx422-xsx/log/qwen_err_%A_%a.txt
#SBATCH --array=0-5
#SBATCH --partition=a30
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=05:00:00

# === 1. 路径设置 ===
export PROJECT_ROOT="/vol/gpudata/tx422-xsx"
export OLLAMA_ROOT="$PROJECT_ROOT/ollama"
export OLLAMA_MODELS="$PROJECT_ROOT/ollama_models"
export OLLAMA_HOST=127.0.0.1:11434

# 指定刚刚下载的大模型
TARGET_MODEL="qwen3:30b"

cd $PROJECT_ROOT/nlp-grant-ai

echo "=== Job Info ==="
echo "Host: $(hostname)"
echo "Date: $(date)"
nvidia-smi

# === 2. 激活虚拟环境 (venv) ===
if [[ -f "$PROJECT_ROOT/venv/bin/activate" ]]; then
    source "$PROJECT_ROOT/venv/bin/activate"
    echo "✅ Activated virtual environment: $PROJECT_ROOT/venv"
else
    echo "❌ Error: Virtual environment not found!"
    echo "Please ensure you created 'venv' and installed pydantic on the login node."
    exit 1
fi

# === 3. 智能查找并启动 Ollama ===
# 优先查找 bin 目录 (因为你刚才是在 bin 下运行成功的)
if [[ -f "$OLLAMA_ROOT/bin/ollama" ]]; then
    OLLAMA_BIN="$OLLAMA_ROOT/bin/ollama"
elif [[ -f "$OLLAMA_ROOT/ollama" ]]; then
    OLLAMA_BIN="$OLLAMA_ROOT/ollama"
else
    echo "❌ CRITICAL ERROR: Could not find 'ollama' executable in $OLLAMA_ROOT"
    exit 1
fi

chmod +x "$OLLAMA_BIN"
# 防止之前有残留进程
pkill -u $(whoami) -f "ollama serve" || true

echo "Starting Ollama server..."
# 后台启动服务
nohup "$OLLAMA_BIN" serve > "$OLLAMA_ROOT/ollama_server.log" 2>&1 &
SERVER_PID=$!

# === 4. 等待服务就绪 ===
echo "Waiting for Ollama to initialize..."
READY=0
# 27B模型加载较慢，给予更长的等待时间
for ((i=1; i<=60; i++)); do
    if curl -s http://127.0.0.1:11434/api/tags >/dev/null; then
        echo "✅ Ollama is ready!"
        READY=1
        break
    fi
    sleep 2
done

if [[ $READY -eq 0 ]]; then
    echo "❌ Error: Ollama failed to start within 120 seconds."
    echo "--- Server Log ---"
    cat "$OLLAMA_ROOT/ollama_server.log"
    echo "------------------"
    kill $SERVER_PID
    exit 1
fi

# === 5. 验证模型是否存在 ===
echo "Checking for model: $TARGET_MODEL"
# 这里只检查，不下载 (因为计算节点没网)
if "$OLLAMA_BIN" list | grep -q "$TARGET_MODEL"; then
    echo "✅ Model '$TARGET_MODEL' found."
else
    echo "❌ CRITICAL ERROR: Model '$TARGET_MODEL' not found!"
    echo "It seems the download on the login node didn't finish or failed."
    echo "Current models:"
    "$OLLAMA_BIN" list
    kill $SERVER_PID
    exit 1
fi

# === 6. 过滤已完成 / 清理 ERROR 文件，构建临时输入目录 ===
BATCH_ID=$SLURM_ARRAY_TASK_ID
BATCH_INPUT="$PROJECT_ROOT/nlp-grant-ai/data/batch_data/batch_${BATCH_ID}"
FEATURES_OUT="$PROJECT_ROOT/nlp-grant-ai/data/features_out_new"
TMP_INPUT=$(mktemp -d)

echo "=== Filtering batch_${BATCH_ID} ==="
SKIP_COUNT=0
TODO_COUNT=0

for json_file in "$BATCH_INPUT"/*.json; do
    STEM=$(basename "$json_file" .json)   # e.g. IC00366_after

    if [[ -f "$FEATURES_OUT/${STEM}.features.json" ]]; then
        echo "  SKIP  : ${STEM} (features.json already exists)"
        ((SKIP_COUNT++))
    else
        if [[ -f "$FEATURES_OUT/${STEM}.ERROR.json" ]]; then
            echo "  RETRY : ${STEM} (removing ERROR file)"
            rm "$FEATURES_OUT/${STEM}.ERROR.json"
        fi
        ln -s "$json_file" "$TMP_INPUT/$(basename "$json_file")"
        ((TODO_COUNT++))
    fi
done

echo "Skip: $SKIP_COUNT, To process: $TODO_COUNT"

if [[ $TODO_COUNT -eq 0 ]]; then
    echo "✅ All files in batch_${BATCH_ID} already processed. Nothing to do."
    rm -rf "$TMP_INPUT"
    kill $SERVER_PID
    exit 0
fi

# === 7. 运行 Python 脚本 ===
echo "Running feature extraction with $TARGET_MODEL (batch_${BATCH_ID})..."

python -m feature_extractions.run_features \
  --input "$TMP_INPUT" \
  --output "$FEATURES_OUT" \
  --cache-dir "$PROJECT_ROOT/nlp-grant-ai/data/.llm_cache" \
  --model "$TARGET_MODEL"

EXIT_CODE=$?

# === 8. 清理工作 ===
rm -rf "$TMP_INPUT"
echo "Stopping Ollama server (PID $SERVER_PID)..."
kill $SERVER_PID

if [ $EXIT_CODE -eq 0 ]; then
    echo "🎉 Job Done Successfully"
else
    echo "💀 Job Failed with exit code $EXIT_CODE"
fi

exit $EXIT_CODE