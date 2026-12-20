# resume-matcher-ai

Reproducible resume/job matching toolkit. CPU only, zero paid API keys.

## Setup (3 steps)

```bash
git clone <repo-url> && cd resume-matcher-ai
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Generate the dataset

```bash
PYTHONPATH=src python -m matcher.data_gen --out data/synthetic --seed 42
# Windows PowerShell: $env:PYTHONPATH="src"; python -m matcher.data_gen
```

Produces `candidates.jsonl` (300), `jobs.jsonl` (60), `applications.jsonl` (1,200)
spanning Jan-Jun 2026. Same seed => byte-identical files.

## Run tests

```bash
pytest
```

`tests/test_data_gen.py` proves two runs with `seed=42` are byte-identical, checks
counts, schema, referential integrity, timestamp range and the injected messiness.

## Layout

`src/matcher/data_gen.py` (Week 1), `taxonomy/` (Week 2), `ranking/` and `api/` (Week 3),
`safety/` (Week 4). Copy `.env.example` to `.env` for local config; never commit `.env`.
