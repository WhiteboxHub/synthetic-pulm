
import json
from src.utils.llm_route.provider import LLMProvider
from src.utils.prompt.judge_templates import build_judge_prompt

class Judge:
    def __init__(self):
        self.provider = LLMProvider.auto()

    def judge(self, persona: dict, question: str, answer: str) -> dict:
        prompt = build_judge_prompt(persona, question, answer)
        raw = self.provider.complete(prompt)
        try:
            return json.loads(raw)
        except Exception:
            return {"valid": False, "rationale": f"Parse error or invalid JSON: {raw[:200]}"}
