
# Synthetic Pulmonologist Q&A — Full Stack

Generates **30 answers** for **20 distinct personas** (U.S. pulmonologists treating COPD), enforces **uniqueness**, and uses an **LLM-as-Judge** to validate faithfulness to persona traits.

## Highlights
- Extract/seed population **distributions** (state, gender, age band, urbanicity, setting, years in practice).
- **Persona sampler** with behavioral priors (guideline adherence, innovation openness, access constraints).
- Provider-agnostic **LLM routing** (OpenAI supported out of the box; stub fallback).
- **Prompt engine** conditions on persona traits for realistic variation.
- **Uniqueness**: within-person and cross-person (per-question) similarity checks.
- **Judge**: second pass LLM validates faithfulness; returns JSON verdicts.
- **FastAPI** routes:
  - `GET /health`
  - `POST /generate-personas`
  - `POST /validate-sample`
  - `POST /generate-transcripts`
  - `POST /judge-transcripts`
  - `POST /query` → one-shot: sample 20 personas, answer 30 questions, judge, return everything.

## Run (dev)
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn src.routes.app:app --reload --port 8000
```

## Env
- `OPENAI_API_KEY` (optional; else stub)
- `OPENAI_MODEL` (default: gpt-4o-mini)
