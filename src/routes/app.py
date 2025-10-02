from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from fastapi import FastAPI
from pydantic import BaseModel

from src.persona_generation.personas import sample_personas
from src.extract_distributions.distributions import load_population_distributions
from src.utils.verification.stat_tests import compare_marginals, scrub_pii
from src.utils.llm_route.provider import LLMProvider, TranscriptGenerator
from src.utils.prompt.templates import build_transcript_prompt

app = FastAPI(title="Synthetic Pulmonologist Q&A")

class GeneratePersonasRequest(BaseModel):
    n: int = 20

class PersonasResponse(BaseModel):
    personas: List[Dict[str, Any]]

class GenerateTranscriptsRequest(BaseModel):
    personas: List[Dict[str, Any]]
    questions: List[Dict[str, Any]]

class TranscriptsResponse(BaseModel):
    transcripts: List[Dict[str, Any]]

class ValidateSampleRequest(BaseModel):
    personas: List[Dict[str, Any]]

class ValidateSampleResponse(BaseModel):
    chi2: Dict[str, Any]
    kl_divergence: Dict[str, float]

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/generate-personas", response_model=PersonasResponse)
def generate_personas(req: GeneratePersonasRequest):
    dists = load_population_distributions()
    personas = sample_personas(req.n, dists)
    return {"personas": personas}

@app.post("/validate-sample", response_model=ValidateSampleResponse)
def validate_sample(req: ValidateSampleRequest):
    dists = load_population_distributions()
    chi2, kl = compare_marginals(req.personas, dists)
    return {"chi2": chi2, "kl_divergence": kl}

@app.post("/generate-transcripts", response_model=TranscriptsResponse)
def generate_transcripts(req: GenerateTranscriptsRequest):
    provider = LLMProvider.auto()
    generator = TranscriptGenerator(provider)
    transcripts = []
    for p in req.personas:
        qa = []
        for q in req.questions:
            prompt = build_transcript_prompt(p, q["text"])
            answer = generator.generate(prompt)
            qa.append({"q_id": q["id"], "question": q["text"], "answer": scrub_pii(answer)})
        transcripts.append({
            "persona_id": p["persona_id"],
            "meta": {"demographics": p["demographics"], "practice": p["practice"], "attitudes": p["attitudes"]},
            "answers": qa
        })
    return {"transcripts": transcripts}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate", type=int, default=20, help="Number of personas")
    parser.add_argument("--questions", type=str, default="questions.json")
    parser.add_argument("--out", type=str, default="out")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    dists = load_population_distributions()
    personas = sample_personas(args.generate, dists)

    with open(args.questions, "r", encoding="utf-8") as f:
        questions = json.load(f)

    chi2, kl = compare_marginals(personas, dists)

    provider = LLMProvider.auto()
    generator = TranscriptGenerator(provider)

    transcripts = []
    for p in personas:
        qa = []
        for q in questions:
            prompt = build_transcript_prompt(p, q["text"])
            ans = generator.generate(prompt)
            qa.append({"q_id": q["id"], "question": q["text"], "answer": scrub_pii(ans)})
        transcripts.append({"persona_id": p["persona_id"], "meta": p, "answers": qa})

    with open(out_dir / "personas.json", "w", encoding="utf-8") as f:
        json.dump(personas, f, indent=2)
    with open(out_dir / "transcripts.json", "w", encoding="utf-8") as f:
        json.dump(transcripts, f, indent=2)
    with open(out_dir / "validation.json", "w", encoding="utf-8") as f:
        json.dump({"chi2": chi2, "kl": kl}, f, indent=2)

    print("Generated personas, transcripts, and validation reports in", out_dir)
