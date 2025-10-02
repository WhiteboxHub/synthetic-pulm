
from __future__ import annotations
from typing import Dict, Any, List, Tuple
from collections import Counter
import numpy as np
from scipy.stats import chisquare, ks_2samp
from src.utils.common import flatten_persona, ATTRS_TO_CHECK

def _empirical_marginals(personas: List[Dict[str, Any]], attr: str) -> Dict[str, float]:
    values = [flatten_persona(p)[attr] for p in personas]
    c = Counter(values); n = len(values)
    return {k: v / n for k, v in c.items()}

def _align(pop: Dict[str, float], emp: Dict[str, float]):
    keys = sorted(set(pop.keys()) | set(emp.keys()))
    pop_v = np.array([pop.get(k, 0.0) for k in keys], dtype=float)
    emp_v = np.array([emp.get(k, 0.0) for k in keys], dtype=float)
    eps = 1e-9; pop_v=(pop_v+eps)/ (pop_v+eps).sum(); emp_v=(emp_v+eps)/ (emp_v+eps).sum()
    return pop_v, emp_v, keys

def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.sum(p * np.log(p / q)))

def compare_marginals(personas: List[Dict[str, Any]], population: Dict[str, Dict[str, float]]):
    chi2_results: Dict[str, Any] = {}; kl_results: Dict[str, float] = {}; ks_results: Dict[str, Any] = {}
    for attr in ATTRS_TO_CHECK:
        if attr not in population and attr != "practice_setting":
            continue
        emp = _empirical_marginals(personas, attr)
        pop = population["practice_setting" if attr == "practice_setting" else attr]
        pop_v, emp_v, keys = _align(pop, emp)
        n = len(personas)
        observed = emp_v * n; expected = pop_v * n
        chi2_stat, p_val = chisquare(observed, f_exp=expected)
        chi2_results[attr] = {"chi2": float(chi2_stat), "p_value": float(p_val), "keys": keys}
        kl_results[attr] = kl_divergence(pop_v, emp_v)
        if attr == "years_in_practice":
            bucket_mid = {"0-5": 2.5, "6-10": 8, "11-20": 15.5, "21-30": 25.5, "31+": 35}
            emp_samples = []
            for p in personas:
                yb = flatten_persona(p)["years_in_practice"]
                emp_samples.append(bucket_mid.get(yb, 0))
            pop_samples = []
            for k, w in zip(keys, pop_v):
                pop_samples.extend([bucket_mid.get(k, 0)] * max(1, int(round(w * n))))
            if len(emp_samples) > 1 and len(pop_samples) > 1:
                ks_stat, ks_p = ks_2samp(emp_samples, pop_samples)
                ks_results[attr] = {"ks_stat": float(ks_stat), "p_value": float(ks_p)}
    return chi2_results, kl_results, ks_results
