from __future__ import annotations
from src.persona_generation.personas import sample_personas
from src.extract_distributions.distributions import load_population_distributions
from src.utils.verification.stat_tests import compare_marginals

def test_compare_marginals_runs():
    d = load_population_distributions()
    ps = sample_personas(20, d)
    chi2, kl = compare_marginals(ps, d)
    assert isinstance(chi2, dict)
    assert isinstance(kl, dict)
    assert len(chi2) > 0
    assert len(kl) > 0
