from __future__ import annotations

from pathlib import Path

import pandas as pd


INPUT_PATH = Path("data/processed/map_features_dataset_enriched.parquet")
OUTPUT_PATH = Path("data/processed/team_map_stats.parquet")


def build_team_map_stats(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    # Team1 perspective
    team1_df = df[
        [
            "team1_id",
            "team1_name",
            "map_name",
            "map_team1_win",
        ]
    ].copy()
    team1_df.columns = ["team_id", "team_name", "map_name", "team_win"]

    # Team2 perspective
    team2_df = df[
        [
            "team2_id",
            "team2_name",
            "map_name",
            "map_team1_win",
        ]
    ].copy()
    team2_df.columns = ["team_id", "team_name", "map_name", "team1_win"]
    team2_df["team_win"] = 1 - team2_df["team1_win"]
    team2_df = team2_df[["team_id", "team_name", "map_name", "team_win"]]

    long_df = pd.concat([team1_df, team2_df], ignore_index=True)
    long_df["map_name"] = long_df["map_name"].str.lower().str.strip()

    total_team_maps = (
        long_df.groupby("team_id")
        .size()
        .rename("total_maps_played")
        .reset_index()
    )

    stats = (
        long_df.groupby(["team_id", "team_name", "map_name"])
        .agg(
            map_play_count=("team_win", "count"),
            map_win_count=("team_win", "sum"),
        )
        .reset_index()
    )

    stats = stats.merge(total_team_maps, on="team_id", how="left")
    stats["map_winrate"] = stats["map_win_count"] / stats["map_play_count"]
    stats["map_play_rate"] = stats["map_play_count"] / stats["total_maps_played"]

    stats = stats.sort_values(
        ["team_name", "map_play_count"],
        ascending=[True, False],
    ).reset_index(drop=True)

    return stats


def main() -> None:
    df = pd.read_parquet(INPUT_PATH)

    df = df.dropna(subset=["map_name", "team1_id", "team2_id", "map_team1_win"])
    df["map_name"] = df["map_name"].str.lower().str.strip()

    stats = build_team_map_stats(df)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    stats.to_parquet(OUTPUT_PATH, index=False)

    print(f"Saved team map stats to {OUTPUT_PATH}")
    print(f"Rows: {len(stats)}")

    print("\nSample:")
    print(stats.head(20).to_string(index=False))

    print("\nTop teams by map data coverage:")
    print(
        stats.groupby("team_name")["map_play_count"]
        .sum()
        .sort_values(ascending=False)
        .head(20)
        .to_string()
    )


if __name__ == "__main__":
    main()