
from __future__ import annotations
import json
from typing import Any, Dict, List
from fastapi import FastAPI
from pydantic import BaseModel

from src.persona_generation.personas import sample_personas
from src.extract_distributions.distributions import load_population_distributions
from src.utils.verification.stat_tests import compare_marginals
from src.utils.eval.report import evaluate_representativeness
from src.utils.llm_route.provider import LLMProvider, TranscriptGenerator
from src.utils.prompt.templates import build_transcript_prompt
from src.utils.verification.pii import scrub_text
from src.utils.llm_route.judge import Judge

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
    ks_test: Dict[str, Any] | None = None
    evaluation: Dict[str, Any] | None = None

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
    chi2, kl, ks = compare_marginals(req.personas, dists)
    evaluation = evaluate_representativeness(chi2, kl)
    return {"chi2": chi2, "kl_divergence": kl, "ks_test": ks, "evaluation": evaluation}

@app.post("/generate-transcripts", response_model=TranscriptsResponse)
def generate_transcripts(req: GenerateTranscriptsRequest):
    provider = LLMProvider.auto(); generator = TranscriptGenerator(provider)
    transcripts = []
    from difflib import SequenceMatcher
    # Track cross-person, per-question uniqueness
    cross_uniqueness: Dict[int, List[str]] = {}

    for p in req.personas:
        qa = []
        within_answers = []  # within persona
        for q in req.questions:
            qid = q["id"]
            prompt = build_transcript_prompt(p, q["text"])
            attempt = scrub_text(generator.generate(prompt))

            def similar(a: str, b: str) -> float:
                return SequenceMatcher(None, a, b).ratio()

            def is_unique(ans: str) -> bool:
                # within-person uniqueness
                if any(similar(ans, x) >= 0.8 for x in within_answers):
                    return False
                # cross-person uniqueness for this question
                prev = cross_uniqueness.get(qid, [])
                if any(similar(ans, x) >= 0.82 for x in prev):
                    return False
                return True

            tries = 0
            while not is_unique(attempt) and tries < 3:
                attempt = scrub_text(generator.generate(prompt))
                tries += 1

            within_answers.append(attempt)
            cross_uniqueness.setdefault(qid, []).append(attempt)

            qa.append({"q_id": qid, "question": q["text"], "answer": attempt})
        transcripts.append({"persona_id": p["persona_id"], "meta": p, "answers": qa})
    return {"transcripts": transcripts}

@app.post("/judge-transcripts")
def judge_transcripts(transcripts: List[Dict[str, Any]]):
    judge = Judge()
    judged = []
    for t in transcripts:
        judged_answers = []
        for ans in t["answers"]:
            judgement = judge.judge(t["meta"], ans["question"], ans["answer"])
            judged_answers.append({**ans, "judgement": judgement})
        judged.append({"persona_id": t["persona_id"], "judged_answers": judged_answers})
    return {"judged": judged}

@app.post("/query")
def query(questions: List[Dict[str, Any]]):
    # One-shot: sample 20 personas, generate answers (unique), judge, return all
    dists = load_population_distributions()
    
    personas = sample_personas(20, dists)

    # Generate transcripts
    gen_req = {"personas": personas, "questions": questions}
    print("Hello calling transcripts ")
    transcripts = generate_transcripts(GenerateTranscriptsRequest(**gen_req))["transcripts"]
    

    # Judge
    judged = judge_transcripts(transcripts)["judged"]
    return {"personas": personas, "transcripts": transcripts, "judged": judged}
