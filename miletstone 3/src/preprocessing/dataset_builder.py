from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


RAW_PATH = Path("data/raw/pandascore/matches/matches.json")
OUTPUT_PATH = Path("data/interim/match_level_dataset.parquet")


def load_matches(path: Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_opponents(match: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    opponents = match.get("opponents", [])
    if len(opponents) != 2:
        return None, None

    team1 = opponents[0].get("opponent")
    team2 = opponents[1].get("opponent")
    return team1, team2


def extract_scores(match: dict[str, Any], team1_id: int, team2_id: int) -> tuple[int | None, int | None]:
    results = match.get("results", [])
    score_map = {item.get("team_id"): item.get("score") for item in results}
    return score_map.get(team1_id), score_map.get(team2_id)


def build_match_row(match: dict[str, Any]) -> dict[str, Any] | None:
    if match.get("status") != "finished":
        return None

    team1, team2 = extract_opponents(match)
    if not team1 or not team2:
        return None

    team1_id = team1.get("id")
    team2_id = team2.get("id")
    winner_id = match.get("winner_id")

    if team1_id is None or team2_id is None or winner_id is None:
        return None

    team1_score, team2_score = extract_scores(match, team1_id, team2_id)
    if team1_score is None or team2_score is None:
        return None

    if winner_id not in {team1_id, team2_id}:
        return None

    team1_win = 1 if winner_id == team1_id else 0

    row = {
        "match_id": match.get("id"),
        "match_name": match.get("name"),
        "slug": match.get("slug"),
        "status": match.get("status"),
        "begin_at": match.get("begin_at"),
        "scheduled_at": match.get("scheduled_at"),
        "end_at": match.get("end_at"),
        "match_type": match.get("match_type"),
        "number_of_games": match.get("number_of_games"),
        "rescheduled": match.get("rescheduled"),
        "forfeit": match.get("forfeit"),
        "draw": match.get("draw"),
        "team1_id": team1_id,
        "team1_name": team1.get("name"),
        "team1_acronym": team1.get("acronym"),
        "team1_location": team1.get("location"),
        "team2_id": team2_id,
        "team2_name": team2.get("name"),
        "team2_acronym": team2.get("acronym"),
        "team2_location": team2.get("location"),
        "team1_score": team1_score,
        "team2_score": team2_score,
        "winner_id": winner_id,
        "team1_win": team1_win,
        "league_id": match.get("league_id"),
        "league_name": (match.get("league") or {}).get("name"),
        "serie_id": match.get("serie_id"),
        "serie_name": (match.get("serie") or {}).get("full_name"),
        "tournament_id": match.get("tournament_id"),
        "tournament_name": (match.get("tournament") or {}).get("name"),
        "tournament_tier": (match.get("tournament") or {}).get("tier"),
        "tournament_region": (match.get("tournament") or {}).get("region"),
        "tournament_type": (match.get("tournament") or {}).get("type"),
    }
    return row


def build_dataset(matches: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    seen_match_ids = set()

    for match in matches:
        match_id = match.get("id")
        if match_id in seen_match_ids:
            continue

        row = build_match_row(match)
        if row is not None:
            rows.append(row)
            seen_match_ids.add(match_id)

    df = pd.DataFrame(rows)

    if not df.empty:
        df["begin_at"] = pd.to_datetime(df["begin_at"], errors="coerce", utc=True)
        df["scheduled_at"] = pd.to_datetime(df["scheduled_at"], errors="coerce", utc=True)
        df["end_at"] = pd.to_datetime(df["end_at"], errors="coerce", utc=True)

        df = df.drop_duplicates(subset=["match_id"])
        df = df.sort_values(["begin_at", "match_id"]).reset_index(drop=True)

    return df


def main() -> None:
    matches = load_matches(RAW_PATH)
    df = build_dataset(matches)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUTPUT_PATH, index=False)

    print(f"Saved dataset with {len(df)} rows to {OUTPUT_PATH}")
    print("\nColumns:")
    print(df.columns.tolist())
    print("\nSample:")
    print(df.head(3))


if __name__ == "__main__":
    main()