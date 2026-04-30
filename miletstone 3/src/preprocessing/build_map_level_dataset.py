from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


RAW_MATCHES_PATH = Path("data/raw/pandascore/matches/matches.json")
MATCH_FEATURES_PATH = Path("data/processed/features_dataset.parquet")
OUTPUT_PATH = Path("data/processed/map_features_dataset.parquet")


def load_raw_matches(path: Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_team_ids(match: dict[str, Any]) -> tuple[int | None, int | None]:
    opponents = match.get("opponents", [])
    if len(opponents) != 2:
        return None, None

    t1 = opponents[0].get("opponent", {}).get("id")
    t2 = opponents[1].get("opponent", {}).get("id")
    return t1, t2


def extract_map_name(game: dict[str, Any]) -> str | None:
    map_data = game.get("map")

    if isinstance(map_data, dict):
        map_name = map_data.get("name")
    elif isinstance(map_data, str):
        map_name = map_data
    else:
        map_name = None

    if map_name is None:
        return None

    return str(map_name).strip().lower()


def build_map_rows(
    raw_matches: list[dict[str, Any]],
    match_features_df: pd.DataFrame,
) -> pd.DataFrame:
    feature_map = match_features_df.set_index("match_id").to_dict(orient="index")

    rows = []

    for match in raw_matches:
        match_id = match.get("id")
        if match_id not in feature_map:
            continue

        if match.get("status") != "finished":
            continue

        team1_id, team2_id = extract_team_ids(match)
        if team1_id is None or team2_id is None:
            continue

        games = match.get("games", [])
        if not games:
            continue

        match_feature_row = feature_map[match_id]

        for game in games:
            game_id = game.get("id")
            winner = game.get("winner") or {}
            winner_id = winner.get("id")
            game_status = game.get("status")
            game_finished = game.get("finished")
            position = game.get("position")
            game_begin_at = game.get("begin_at")
            game_end_at = game.get("end_at")
            map_name = extract_map_name(game)

            if game_status != "finished":
                continue
            if not game_finished:
                continue
            if winner_id not in {team1_id, team2_id}:
                continue
            if position is None:
                continue

            map_team1_win = 1 if winner_id == team1_id else 0

            row = {
                "match_id": match_id,
                "game_id": game_id,
                "map_name": map_name,
                "map_position": position,
                "game_begin_at": game_begin_at,
                "game_end_at": game_end_at,
                "map_winner_id": winner_id,
                "map_team1_win": map_team1_win,
                "is_map1": 1 if position == 1 else 0,
                "is_map2": 1 if position == 2 else 0,
                "is_map3": 1 if position == 3 else 0,
                "is_map4": 1 if position == 4 else 0,
                "is_map5": 1 if position == 5 else 0,
            }

            row.update(match_feature_row)
            rows.append(row)

    df = pd.DataFrame(rows)

    if not df.empty:
        df["game_begin_at"] = pd.to_datetime(df["game_begin_at"], errors="coerce", utc=True)
        df["game_end_at"] = pd.to_datetime(df["game_end_at"], errors="coerce", utc=True)

        df = df.drop_duplicates(subset=["game_id"])
        df = df.sort_values(["game_begin_at", "game_id"]).reset_index(drop=True)

    return df


def main() -> None:
    raw_matches = load_raw_matches(RAW_MATCHES_PATH)
    match_features_df = pd.read_parquet(MATCH_FEATURES_PATH)

    map_df = build_map_rows(raw_matches, match_features_df)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    map_df.to_parquet(OUTPUT_PATH, index=False)

    print(f"Saved map-level dataset to {OUTPUT_PATH}")
    print(f"Rows: {len(map_df)}")
    print(f"Columns: {len(map_df.columns)}")

    if not map_df.empty:
        print("\nSample:")
        sample_cols = [
            "match_id",
            "game_id",
            "map_name",
            "map_position",
            "team1_name",
            "team2_name",
            "map_team1_win",
            "game_begin_at",
        ]
        existing_cols = [c for c in sample_cols if c in map_df.columns]
        print(map_df[existing_cols].head())

        print("\nMap name coverage:")
        print(map_df["map_name"].value_counts(dropna=False).head(15))


if __name__ == "__main__":
    main()