#!/bin/bash
#SBATCH --job-name=ollama_features
#SBATCH --output=ollama_log_%j.txt
#SBATCH --error=ollama_err_%j.txt
#SBATCH --partition=a30
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00

# === 路径设置 ===
export PROJECT_ROOT=/vol/gpudata/lz925-lz925-llm_project
export OLLAMA_DIR=$PROJECT_ROOT/ollama

# === 激活环境 ===
source $PROJECT_ROOT/miniconda3/bin/activate
cd $PROJECT_ROOT

echo "Starting Ollama + feature extraction job..."
nvidia-smi

# === Ollama 安装与启动（无 sudo） ===
mkdir -p "$OLLAMA_DIR"
cd "$OLLAMA_DIR"

ARCH="amd64"
UNAME_M="$(uname -m)"
if [[ "$UNAME_M" == "aarch64" || "$UNAME_M" == "arm64" ]]; then
  ARCH="arm64"
fi

if [[ ! -f "ollama.tgz" ]]; then
  echo "Downloading Ollama..."
  if command -v curl >/dev/null 2>&1; then
    curl -L -o ollama.tgz "https://github.com/ollama/ollama/releases/latest/download/ollama-linux-${ARCH}.tgz"
  elif command -v wget >/dev/null 2>&1; then
    wget -O ollama.tgz "https://github.com/ollama/ollama/releases/latest/download/ollama-linux-${ARCH}.tgz"
  else
    echo "Error: curl or wget is required." >&2
    exit 1
  fi
fi

if [[ ! -x "./ollama" ]]; then
  echo "Extracting Ollama..."
  tar -xzf ollama.tgz
fi

if ! pgrep -f "${OLLAMA_DIR}/ollama serve" >/dev/null 2>&1; then
  echo "Starting Ollama server..."
  nohup "${OLLAMA_DIR}/ollama" serve > "${OLLAMA_DIR}/ollama.log" 2>&1 &
  sleep 2
fi

echo "Pulling model: llama3.2:3b"
"${OLLAMA_DIR}/ollama" pull "llama3.2:3b"

# === 运行你的命令 ===
cd $PROJECT_ROOT
python3 -m feature_extractions.run_features \
  --input data/samples/json_data/IC00458_after.json \
  --output data/samples/features_out \
  --cache-dir data/samples/.llm_cache \
  --model llama3.2:3b

echo "Job Done"
