#!/usr/bin/env bash
set -euo pipefail

# Config
MODEL="llama3.1"
ARCH="amd64"  # change to arm64 if needed
BASE_DIR="$HOME/ollama"

mkdir -p "$BASE_DIR"
cd "$BASE_DIR"

# Download Ollama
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

# Extract
if [[ ! -x "./ollama" ]]; then
  echo "Extracting..."
  tar -xzf ollama.tgz
fi

# Start server in background
if ! pgrep -f "${BASE_DIR}/ollama serve" >/dev/null 2>&1; then
  echo "Starting Ollama server..."
  nohup "${BASE_DIR}/ollama" serve > "$BASE_DIR/ollama.log" 2>&1 &
  sleep 2
fi

# Pull model
echo "Pulling model: ${MODEL}"
"${BASE_DIR}/ollama" pull "${MODEL}"

echo "Done. Server log: ${BASE_DIR}/ollama.log"
