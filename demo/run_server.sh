#!/bin/bash
set -euo pipefail

# Run from repo root:
#   bash demo/run_server.sh

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

# Optional: activate your env here
# source /path/to/venv/bin/activate

export HOST="${HOST:-0.0.0.0}"
export PORT="${PORT:-8000}"

python -m demo.server
