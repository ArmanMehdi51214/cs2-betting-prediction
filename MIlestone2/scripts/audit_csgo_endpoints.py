from __future__ import annotations

import json
from pathlib import Path

from src.ingestion.api_client import PandaScoreAPIClient


ENDPOINTS = [
    ("/csgo/matches", {"page": 1, "per_page": 2}),
    ("/csgo/teams", {"page": 1, "per_page": 2}),
    ("/csgo/players", {"page": 1, "per_page": 2}),
    ("/csgo/tournaments", {"page": 1, "per_page": 2}),
    ("/csgo/leagues", {"page": 1, "per_page": 2}),
    ("/csgo/series", {"page": 1, "per_page": 2}),
    ("/csgo/games", {"page": 1, "per_page": 2}),
    ("/csgo/maps", {"page": 1, "per_page": 2}),
    ("/csgo/stats", {"page": 1, "per_page": 2}),
]

SAMPLES_DIR = Path("data/raw/pandascore/samples")
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)


def save_sample(name: str, data) -> None:
    out_path = SAMPLES_DIR / f"{name}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def main() -> None:
    client = PandaScoreAPIClient()

    for endpoint, params in ENDPOINTS:
        name = endpoint.strip("/").replace("/", "_")
        print(f"\nTesting {endpoint}")

        try:
            data = client.get(endpoint, params=params)

            if isinstance(data, list):
                print(f"  status: OK")
                print(f"  records: {len(data)}")
                if data:
                    print(f"  sample keys: {list(data[0].keys())}")
                    save_sample(name, data[:2])
                else:
                    print("  empty list returned")
                    save_sample(name, data)
            else:
                print("  status: OK (non-list response)")
                print(f"  type: {type(data)}")
                save_sample(name, data)

        except Exception as e:
            print(f"  status: FAILED")
            print(f"  error: {e}")


if __name__ == "__main__":
    main()