from __future__ import annotations

import json
from pathlib import Path

from src.ingestion.api_client import PandaScoreAPIClient


OUTPUT_DIR = Path("data/raw/pandascore/matches")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def fetch_matches(max_pages: int = 300, per_page: int = 50):
    client = PandaScoreAPIClient()
    all_matches = []
    seen_ids = set()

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

        new_count = 0
        for match in data:
            match_id = match.get("id")
            if match_id is not None and match_id not in seen_ids:
                seen_ids.add(match_id)
                all_matches.append(match)
                new_count += 1

        print(f"Added {new_count} new matches | Total: {len(all_matches)}")

        if new_count == 0:
            print("No new unique matches on this page. Stopping.")
            break

    return all_matches


def save_data(data):
    path = OUTPUT_DIR / "matches.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(data)} matches to {path}")


def main():
    data = fetch_matches(max_pages=300, per_page=50)
    save_data(data)


if __name__ == "__main__":
    main()