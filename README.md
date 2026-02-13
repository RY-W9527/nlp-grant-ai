# NLP Grant Draft Comparison Pipeline

A team project repo to compare two versions of a grant application (e.g., first draft vs final draft).
Given two PDFs, we extract/clean text, segment into sections, align sections across drafts, compute embedding-based similarity/diffs, and (optionally) score quality with a rubric/LLM to quantify improvement.

---

## What we build (MVP)

Input: two PDFs (before.pdf, after.pdf)
Output: a structured report (JSON + optional markdown) including:
- extracted & cleaned text
- section segmentation
- section alignment (before <-> after)
- similarity metrics (e.g., cosine similarity)
- biggest changes (top-k sections/paragraphs)
- optional scoring (rule baseline / local LLM)

---

## Quickstart

1) Clone
```bash
git clone <REPO_URL>
cd <REPO_DIR>
```
2) Create a virtual environment (Python 3.10+)
```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
```
3) Install dependencies
If this repo uses requirements.txt:
```bash
pip install -r requirements.txt
```
If this repo uses pyproject.toml:
```bash
pip install -e .
```
4) Run tests
```bash
pytest -q
```
---
Create or upload files

Add files using the command line or push an existing Git repository with the following command:
```bash
cd existing_repo
git remote add origin https://gitlab.doc.ic.ac.uk/g25mai03/nlp-grant-ai.git
git branch -M master
git push -uf origin master
```
## Run the pipeline (planned interface)

We aim to support a single command like:

python -m src.pipeline.run_pipeline --before data/samples/before.pdf --after data/samples/after.pdf --out outputs/report.json

---

## Repository structure

src/
  pipeline/        # main pipeline entrypoint + orchestration
  pdf/             # pdf extraction + cleaning
  segment/         # section segmentation + alignment
  embed/           # embeddings + similarity metrics
  score/           # rubric/LLM scoring (optional)
  utils/           # shared helpers (io/logging)
tests/             # unit/smoke tests
configs/           # config files (yaml/json)
data/
  samples/         # small sample inputs only (no sensitive data)
outputs/           # generated outputs (ignored by git)
docs/              # notes, architecture, decisions

---

## Team workflow (IMPORTANT)

Branches:
- main: stable, deliverable branch (demo/milestone ready)
- dev: daily integration branch
- feat/<topic>: feature branches (from dev)
- fix/<topic>: bugfix branches (from dev)
- chore/<topic>: infra/refactor/config branches

Daily workflow (everyone follows this):

0) Always start from latest dev
```bash
git fetch origin
git checkout dev
git pull origin dev
```
1) Create your own branch from dev
```bash
git checkout -b feat/<topic>
```
2) Commit your changes\
```bash
git add .
git commit -m "feat: <what you did>"
```
3) Push your branch
```bash
git push -u origin feat/<topic>
```
4) Create a Merge Request (MR) on GitLab
- Source branch: feat/<topic>
- Target branch: dev
- Requirements:
  - CI pipeline must pass
  - at least 1 reviewer approval
  - resolve discussions before merge
- After merge:
  - delete source branch

Milestones / demos:
- When dev is stable, open an MR: dev -> main
- main should always be runnable and clean

---

## Labels & Issue management (recommended)

Use GitLab Issues for tasks and decisions. Suggested labels:
- Types: type::feature, type::bug, type::chore
- Modules: module::pdf, module::segment, module::embed, module::score, module::infra
- Priority: priority::P0, priority::P1, priority::P2

---

## Data policy

- Do not commit sensitive PDFs or large datasets.
- Only small, non-sensitive samples go into data/samples/.
- All generated outputs go into outputs/ (and should be gitignored).
- If you must track large binary files, use Git LFS.

---

## Notes / documentation

- docs/architecture.md: high-level design and diagrams
- docs/decisions.md: key decisions (interfaces, metrics, scoring rubric changes)
- Keep interface changes documented (inputs/outputs, report schema, CLI args)

---

## License
TBD (course project / internal use)


## Feature extraction
smaple run
```bash
feature_extractions

PYTHONPATH=. python3 -m feature_extractions.run_features \
  --input data/samples/json_data/IC00458_after.json \
  --output data/samples/features_out \
  --target-evidence-per-item 2 \
  --weight-coverage 0.5 \
  --weight-quality 0.4 \
  --weight-evidence 0.1

explainable_features

PYTHONPATH=. python3 -m feature_extractions.build_explainable_features \
  --features-dir data/samples/features_out \
  --glob IC00458_after.features.json \
  --labels data/grant_labels.json \
  --output-csv data/explainable_features.csv \
  --output-json data/explainable_features.json


# python3 feature_extractions/run_features.py --input ... --output ... --model llama3:8b
# python3 feature_extractions/run_features.py --input ... --output ...
# auto select largest local LLM, or the named one
```

# use run_job.sh to run the scoring
# use demo.run_server.sh to run the demo
