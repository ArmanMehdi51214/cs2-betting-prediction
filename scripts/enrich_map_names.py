from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from src.ingestion.api_client import PandaScoreAPIClient


INPUT_PATH = Path("data/processed/map_features_dataset.parquet")
OUTPUT_PATH = Path("data/processed/map_features_dataset_enriched.parquet")
CACHE_PATH = Path("data/interim/game_map_cache.json")

MAX_GAMES_TO_ENRICH = 8000
SLEEP_SECONDS = 0.1


def load_cache() -> dict:
    if CACHE_PATH.exists():
        with open(CACHE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_cache(cache: dict) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2)


def fetch_map_name(client: PandaScoreAPIClient, game_id: int) -> str | None:
    try:
        data = client.get(f"/csgo/games/{game_id}")
        map_info = data.get("map")

        if isinstance(map_info, dict):
            name = map_info.get("name")
            return str(name).strip().lower() if name else None

        return None

    except Exception as e:
        print(f"Error for game {game_id}: {e}")
        return None


def main() -> None:
    df = pd.read_parquet(INPUT_PATH)

    client = PandaScoreAPIClient()
    cache = load_cache()

    unique_game_ids = list(df["game_id"].dropna().unique())
    selected_game_ids = unique_game_ids[:MAX_GAMES_TO_ENRICH]

    print(f"Total unique games in dataset: {len(unique_game_ids)}")
    print(f"Enriching max games for M3 veto v1: {len(selected_game_ids)}")
    print(f"Already cached: {len(cache)}")

    for i, game_id in enumerate(selected_game_ids, start=1):
        key = str(int(game_id))

        if key in cache:
            continue

        map_name = fetch_map_name(client, int(game_id))
        cache[key] = map_name

        if i % 50 == 0:
            print(f"Processed {i}/{len(selected_game_ids)} | cache size={len(cache)}")
            save_cache(cache)

        time.sleep(SLEEP_SECONDS)

    save_cache(cache)

    df["map_name"] = df["game_id"].astype(str).map(cache)

    # Keep only enriched rows for veto module
    enriched_df = df[df["map_name"].notna()].copy()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    enriched_df.to_parquet(OUTPUT_PATH, index=False)

    print(f"\nSaved enriched dataset → {OUTPUT_PATH}")
    print(f"Rows with map_name: {len(enriched_df)}")
    print("\nMap distribution:")
    print(enriched_df["map_name"].value_counts(dropna=False).head(20))


if __name__ == "__main__":
    main()