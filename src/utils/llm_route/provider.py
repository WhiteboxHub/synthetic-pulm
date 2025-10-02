from __future__ import annotations
from typing import Protocol

class Provider(Protocol):
    def complete(self, prompt: str) -> str: ...

class StubProvider:
    def complete(self, prompt: str) -> str:
        lines = prompt.splitlines()
        profile = next((l for l in lines if l.startswith("DOCTOR PROFILE:")), "")
        tendencies = next((l for l in lines if l.startswith("BEHAVIORAL TENDENCIES:")), "")
        qline = next((l for l in lines if l.startswith("QUESTION:")), "")
        q = qline.replace("QUESTION:", "").strip()
        return (
            f"From my perspective, {q} requires tailoring to patient risk and access. "
            f"Given my background ({profile[15:]}), I usually start with evidence-based options and step thoughtfully. "
            f"{tendencies.replace('BEHAVIORAL TENDENCIES:', 'In practice I')} when appropriate. "
            f"I weigh exacerbation history, eosinophils, technique, and payer rules, then revisit within 4–8 weeks to adjust."
        )

class LLMProvider:
    @staticmethod
    def auto() -> Provider:
        return StubProvider()

class TranscriptGenerator:
    def __init__(self, provider: Provider):
        self.provider = provider

    def generate(self, prompt: str) -> str:
        return self.provider.complete(prompt)
