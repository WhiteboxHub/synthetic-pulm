JUDGE_SYSTEM_PROMPT = (
    "You are an expert pulmonologist and clinical reviewer. "
    "Judge if the doctor's answer to a COPD question is complete, medically sound, "
    "and faithful to their persona traits."
)

def build_judge_prompt(persona: dict, question: str, answer: str) -> str:
    return (
        f"{JUDGE_SYSTEM_PROMPT}\n\n"
        f"DOCTOR PROFILE: {persona['demographics']} {persona['practice']}\n"
        f"QUESTION: {question}\n"
        f"ANSWER GIVEN: {answer}\n\n"
        "Return JSON with keys: {\"valid\": true|false, \"rationale\": \"...\"}."
    )