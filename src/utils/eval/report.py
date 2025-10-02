
from __future__ import annotations
from typing import Dict, Any
PASS_THRESHOLDS = {"kl": 0.25, "p_value_min": 0.05}
def evaluate_representativeness(chi2: Dict[str, Any], kl: Dict[str, float]) -> Dict[str, Any]:
    results = {}; fails = []
    for attr, stats in chi2.items():
        p = stats["p_value"]; k = kl.get(attr, 0.0)
        ok = (p > PASS_THRESHOLDS["p_value_min"]) and (k <= PASS_THRESHOLDS["kl"])
        results[attr] = {"p_value": p, "kl": k, "pass": ok}
        if not ok: fails.append(attr)
    return {"overall_pass": len(fails)==0, "by_attr": results, "failures": fails}
