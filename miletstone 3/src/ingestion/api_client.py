from __future__ import annotations

import os
import time
from typing import Any, Dict, Optional

import requests
from dotenv import load_dotenv

from src.utils.logger import get_logger

load_dotenv()

logger = get_logger(__name__)


class PandaScoreAPIClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = "https://api.pandascore.co",
        timeout: int = 30,
        sleep_seconds: float = 1.0,
    ) -> None:
        self.api_key = api_key or os.getenv("PANDASCORE_API_KEY")
        if not self.api_key:
            raise ValueError("PANDASCORE_API_KEY not found in environment.")

        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.sleep_seconds = sleep_seconds
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {self.api_key}",
                "Accept": "application/json",
            }
        )

    def get(self, endpoint: str, params: Optional[Dict[str, Any]] = None) -> Any:
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        logger.info("GET %s | params=%s", url, params)

        response = self.session.get(url, params=params, timeout=self.timeout)

        if response.status_code == 401:
            raise PermissionError("Unauthorized. Check PandaScore API key.")
        if response.status_code == 403:
            raise PermissionError("Forbidden. Endpoint may not be available on this plan.")
        if response.status_code >= 400:
            raise RuntimeError(f"Request failed: {response.status_code} | {response.text}")

        time.sleep(self.sleep_seconds)
        return response.json()