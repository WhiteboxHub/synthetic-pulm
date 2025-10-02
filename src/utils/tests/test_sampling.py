from __future__ import annotations
from src.persona_generation.personas import sample_personas
from src.extract_distributions.distributions import load_population_distributions

def test_sample_personas_len():
    d = load_population_distributions()
    ps = sample_personas(20, d)
    assert len(ps) == 20
    ids = set(p["persona_id"] for p in ps)
    assert len(ids) == 20
