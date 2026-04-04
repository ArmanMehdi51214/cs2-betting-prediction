from __future__ import annotations

import json
from pathlib import Path

from src.ingestion.api_client import PandaScoreAPIClient


OUTPUT_DIR = Path("data/raw/pandascore/matches")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def fetch_matches(max_pages: int = 50, per_page: int = 50):
    client = PandaScoreAPIClient()

    all_matches = []

    for page in range(1, max_pages + 1):
        print(f"Fetching page {page}")

        data = client.get(
            "/csgo/matches",
            params={
                "page": page,
                "per_page": per_page,
                "filter[status]": "finished",
            },
        )

        if not data:
            print("No more data.")
            break

        all_matches.extend(data)

    return all_matches


def save_data(data):
    path = OUTPUT_DIR / "matches.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(data)} matches to {path}")


def main():
    data = fetch_matches(max_pages=100)
    save_data(data)


if __name__ == "__main__":
    main()