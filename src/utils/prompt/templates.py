
from __future__ import annotations
from typing import Dict

def build_transcript_prompt(persona: Dict, question_text: str) -> str:
    d = persona["demographics"]; p = persona["practice"]; a = persona["attitudes"]
    persona_voice = (
        f"You are a {d['gender']} pulmonologist, age {d['age_band']}, "
        f"working in {p['setting']} practice in {d['state']}, "
        f"with {p['years_in_practice']} years of experience. "
        f"Board certified: {p['board_certified']}. "
        f"You tend to {'strictly follow' if a['guideline_adherence'] > 0.7 else 'balance'} guidelines, "
        f"are {'open to innovation' if a['innovation_openness'] > 0.7 else 'conservative'}, "
        f"and face access constraints score of {a['access_constraint']}."
    )
    return (
        "You are a U.S. pulmonologist treating COPD.\n"
        f"PERSONA PROFILE: {persona_voice}\n"
        "Answer the following question as THIS doctor would. "
        "Write 3–6 sentences in natural language; no bullet lists unless asked.\n\n"
        f"QUESTION: {question_text}\n"
        "ANSWER:"
    )
