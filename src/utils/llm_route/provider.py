from __future__ import annotations
import os
from openai import OpenAI  


class Provider:
    def complete(self, prompt: str) -> str: ...

class StubProvider:
    def complete(self, prompt: str) -> str:
        return f"[STUB RESPONSE] {prompt[:160]}..."

class OpenAIProvider:
    def __init__(self):
        self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        self.model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

    def complete(self, prompt: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.9,
            max_tokens=320
        )
        return resp.choices[0].message.content.strip()

class LLMProvider:
    @staticmethod
    def auto():
        if os.environ.get("OPENAI_API_KEY"):
            try:
                return OpenAIProvider()
            except Exception as e:
                print("Falling back to stub provider:", e)
                return StubProvider()
        return StubProvider()

class TranscriptGenerator:
    def __init__(self, provider: Provider):
        self.provider = provider

    def generate(self, prompt: str) -> str:
        return self.provider.complete(prompt)