from __future__ import annotations
import httpx
from typing import Dict, Any, Optional

NPPES_ENDPOINT = "https://npiregistry.cms.hhs.gov/api/"

class NPPESClient:
    """Minimal NPPES Registry client. Used to refresh counts/distributions.
    For demo, we DO NOT ship live refresh by default.
    """
    def __init__(self, base_url: str = NPPES_ENDPOINT, timeout: int = 30):
        self.base_url = base_url.rstrip('/') + '/'
        self.client = httpx.Client(timeout=timeout)

    def search_providers(self, taxonomy: str = "207RP1001X", state: Optional[str] = None, limit: int = 200) -> Dict[str, Any]:
        """Search by taxonomy (default: Pulmonary Disease). Optionally filter by state.
        API returns up to 200 results per page; paging is left as future work.
        """
        params = {
            "version": "2.1",
            "taxonomy": taxonomy,
            "limit": limit,
        }
        if state:
            params["state"] = state
        resp = self.client.get(self.base_url, params=params)
        resp.raise_for_status()
        return resp.json()
