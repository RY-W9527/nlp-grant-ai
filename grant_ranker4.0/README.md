# Grant Ranker (Local, Offline)

## Prereq
- Install Ollama and download a model:
  - ollama pull qwen3:8b

## Install deps
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run pipeline
python3 pipeline.py \
  --json inputs/IC00xxx_after.json \
  --call inputs/call.txt \
  --model deepseek-r1:8b \
  --seed 42

## Quit
deactivate

