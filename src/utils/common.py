
from __future__ import annotations
from typing import Dict, Any

ATTRS_TO_CHECK = ["gender", "age_band", "urbanicity", "practice_setting", "state", "years_in_practice", "board_certified"]

def flatten_persona(p: Dict[str, Any]) -> Dict[str, Any]:
    d = {}
    d.update(p.get("demographics", {}))
    ps = p.get("practice", {})
    d["practice_setting"] = ps.get("setting")
    d["years_in_practice"] = _bucket_years(ps.get("years_in_practice", 0))
    d["board_certified"] = "true" if ps.get("board_certified") else "false"
    return d

def _bucket_years(y: int) -> str:
    if y <= 5: return "0-5"
    if y <= 10: return "6-10"
    if y <= 20: return "11-20"
    if y <= 30: return "21-30"
    return "31+"
