from __future__ import annotations
from typing import Dict, Any, List, Tuple
from collections import Counter
import numpy as np
from scipy.stats import chisquare

from src.utils.common import flatten_persona, ATTRS_TO_CHECK

def _empirical_marginals(personas: List[Dict[str, Any]], attr: str) -> Dict[str, float]:
    values = [flatten_persona(p)[attr] for p in personas]
    c = Counter(values)
    n = len(values)
    return {k: v / n for k, v in c.items()}

def _align_vectors(pop: Dict[str, float], emp: Dict[str, float]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    keys = sorted(set(pop.keys()) | set(emp.keys()))
    pop_v = np.array([pop.get(k, 0.0) for k in keys])
    emp_v = np.array([emp.get(k, 0.0) for k in keys])
    eps = 1e-9
    pop_v = pop_v + eps
    emp_v = emp_v + eps
    pop_v = pop_v / pop_v.sum()
    emp_v = emp_v / emp_v.sum()
    return pop_v, emp_v, keys

def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.sum(p * np.log(p / q)))

def compare_marginals(personas: List[Dict[str, Any]], population: Dict[str, Dict[str, float]]):
    chi2_results: Dict[str, Any] = {}
    kl_results: Dict[str, float] = {}

    for attr in ATTRS_TO_CHECK:
        dist_key = attr if attr != "practice_setting" else "practice_setting"
        if dist_key not in population:
            continue
        emp = _empirical_marginals(personas, attr)
        pop = population[dist_key]
        pop_v, emp_v, keys = _align_vectors(pop, emp)

        n = len(personas)
        observed = emp_v * n
        expected = pop_v * n
        chi2_stat, p_val = chisquare(observed, f_exp=expected)
        chi2_results[attr] = {"chi2": float(chi2_stat), "p_value": float(p_val), "keys": keys}
        kl_results[attr] = kl_divergence(pop_v, emp_v)

    return chi2_results, kl_results

# Simple PII scrub (names, NPIs, phone-like). Extend as needed.
import re
PII_PATTERNS = [
    re.compile(r"\bNPI\s*[:#]?\s*\d{10}\b", re.I),
    re.compile(r"\b\d{3}[-\s]?\d{2}[-\s]?\d{4}\b"),  # SSN-like
    re.compile(r"\b\(?(\d{3})\)?[-\s]?(\d{3})[-\s]?(\d{4})\b"),  # phone
    re.compile(r"\bDr\.?\s+[A-Z][a-z]+\s+[A-Z][a-z]+\b")  # simple name
]

def scrub_pii(text: str) -> str:
    redacted = text
    for pat in PII_PATTERNS:
        redacted = pat.sub("[REDACTED]", redacted)
    return redacted
