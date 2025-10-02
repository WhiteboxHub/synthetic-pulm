from __future__ import annotations
from typing import Dict

SYSTEM_PROMPT = (
    "You are a U.S. pulmonary specialist (MD) treating COPD. Respond as the specific doctor described. "
    "Give candid, realistic, text answers (4-8 sentences) without lists unless asked."
)

def persona_brief(persona: Dict) -> str:
    d = persona["demographics"]
    p = persona["practice"]
    a = persona["attitudes"]
    return (
        f"Gender: {d['gender']}; Age band: {d['age_band']}; State: {d['state']}; Urbanicity: {d['urbanicity']}. "
        f"Practice: {p['setting']}, {p['years_in_practice']} years in practice, board_certified={p['board_certified']}. "
        f"Attitudes — guideline_adherence={a['guideline_adherence']}, innovation_openness={a['innovation_openness']}, "
        f"access_constraint={a['access_constraint']}."
    )

def behavioral_nudge(persona: Dict) -> str:
    a = persona["attitudes"]
    nudge = []
    if a["guideline_adherence"] > 0.7:
        nudge.append("tends to align with guidelines")
    if a["innovation_openness"] > 0.7:
        nudge.append("open to newer mechanisms and earlier intensification")
    if a["access_constraint"] > 0.5:
        nudge.append("faces access and cost constraints; pragmatic on formulary limits")
    return ", ".join(nudge) or "balanced, guideline-informed"

def build_transcript_prompt(persona: Dict, question_text: str) -> str:
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"DOCTOR PROFILE: {persona_brief(persona)}\n"
        f"BEHAVIORAL TENDENCIES: {behavioral_nudge(persona)}\n\n"
        f"QUESTION: {question_text}\n"
        f"ANSWER:"
    )
