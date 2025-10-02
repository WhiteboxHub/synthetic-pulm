
from src.persona_generation.personas import sample_personas
from src.extract_distributions.distributions import load_population_distributions
from src.utils.verification.stat_tests import compare_marginals

def test_compare_marginals_runs():
    d = load_population_distributions()
    ps = sample_personas(20, d)
    chi2, kl, ks = compare_marginals(ps, d)
    assert isinstance(chi2, dict) and isinstance(kl, dict)
    assert len(chi2) > 0 and len(kl) > 0
