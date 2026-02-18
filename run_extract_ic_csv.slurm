#!/bin/bash
#SBATCH --job-name=extract_ic_csv
#SBATCH --output=logs/extract_ic_csv_%j.out
#SBATCH --error=logs/extract_ic_csv_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00

set -euo pipefail

# ===== User config =====
PROJECT_ROOT="/vol/gpudata/tx422-xsx/nlp-grant-ai"
INPUT_DIR="$PROJECT_ROOT/data/features_out/filtered_jsons"
OUTPUT_CSV="$PROJECT_ROOT/ic_features.csv"
PATTERN="IC*_after.features.json"

TARGET_EVIDENCE_PER_ITEM="2.0"
WEIGHT_COVERAGE="0.4"
WEIGHT_QUALITY="0.4"
WEIGHT_EVIDENCE="0.2"

# Optional env settings (uncomment one if needed)
# VENV_PATH="/vol/gpudata/tx422-xsx/venv"
# CONDA_SH="/path/to/miniconda3/etc/profile.d/conda.sh"
# CONDA_ENV="your_env_name"

cd "$PROJECT_ROOT"
mkdir -p logs

echo "=== Job Info ==="
echo "Host: $(hostname)"
echo "Date: $(date)"
echo "Workdir: $(pwd)"

# Activate virtual environment if configured
if [[ -n "${VENV_PATH:-}" && -f "$VENV_PATH/bin/activate" ]]; then
  source "$VENV_PATH/bin/activate"
  echo "Activated venv: $VENV_PATH"
elif [[ -n "${CONDA_SH:-}" && -n "${CONDA_ENV:-}" && -f "$CONDA_SH" ]]; then
  source "$CONDA_SH"
  conda activate "$CONDA_ENV"
  echo "Activated conda env: $CONDA_ENV"
else
  echo "No explicit venv/conda activated. Using system python."
fi

python --version

python extract_ic_features_to_csv.py \
  --input_dir "$INPUT_DIR" \
  --output_csv "$OUTPUT_CSV" \
  --pattern "$PATTERN" \
  --target-evidence-per-item "$TARGET_EVIDENCE_PER_ITEM" \
  --weight-coverage "$WEIGHT_COVERAGE" \
  --weight-quality "$WEIGHT_QUALITY" \
  --weight-evidence "$WEIGHT_EVIDENCE"

echo "Done. Output: $OUTPUT_CSV"
