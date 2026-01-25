# Grant Ranker (Local, Offline)

## Prereq
- Install Ollama and download a model:
  - ollama pull qwen3:8b

## Install deps
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

## Run
# (Optional) call text helps a lot: put call description into call.txt
python pipeline.py --pdf your_grant.pdf --call call.txt --model qwen3:8b --out result.json

## Output
- result.json: structured rubric scores + evidence + risks + killer questions + approval_probability
