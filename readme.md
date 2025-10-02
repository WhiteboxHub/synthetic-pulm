# Synthetic Pulmonologist Q&A

Generate 20 statistically representative synthetic pulmonologist transcripts answering 30 questions.

## Features
- Stratified sampling from real-world-like distributions
- Persona → behavior mapping
- LLM-agnostic transcript generator (OpenAI/Bedrock/etc.)
- Statistical checks (Chi-square, KL divergence)
- FastAPI service + Docker

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Run API
uvicorn src.routes.app:app --reload --port 8000

# One-shot (personas + transcripts)
python -m src.routes.app --generate 20 --questions questions.json --out out
```

## Config & Secrets
- LLM provider env vars (optional):
  - `OPENAI_API_KEY` or `AWS_REGION`, `BEDROCK_*` depending on provider.

## Repo Layout
```
repo-root/
├─ src/
│  ├─ extract_distributions/
│  ├─ persona_generation/
│  ├─ routes/
│  └─ utils/{verification,eval,llm_route,prompt,tests}
├─ questions.json
├─ dockerfile
├─ requirements.txt
└─ readme.md
```

> Note: Directory names use underscores to be valid Python packages (hyphens are not importable).

## Docker
```bash
docker build -t synthetic-pulm:latest .
docker run -p 8000:8000 --env OPENAI_API_KEY=... synthetic-pulm:latest
```
