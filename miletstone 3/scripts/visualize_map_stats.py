from __future__ import annotations

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

MAP_DATA_PATH = Path("data/processed/map_features_dataset_enriched.parquet")
TEAM_STATS_PATH = Path("data/processed/team_map_stats.parquet")
OUTPUT_DIR = Path("reports/map_veto_insights")


def save_global_map_popularity(map_df: pd.DataFrame) -> None:
    counts = map_df["map_name"].value_counts().sort_values(ascending=True)

    plt.figure(figsize=(8, 5))
    counts.plot(kind="barh")
    plt.title("Global Map Popularity")
    plt.xlabel("Maps Played")
    plt.ylabel("Map")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "global_map_popularity.png", dpi=150)
    plt.close()


def save_team_map_profile(team_stats: pd.DataFrame, team_name: str) -> None:
    team_df = team_stats[
        team_stats["team_name"].str.lower() == team_name.lower()
    ].copy()

    if team_df.empty:
        print(f"No map stats found for {team_name}")
        return

    team_df = team_df.sort_values("map_play_count", ascending=True)

    plt.figure(figsize=(8, 5))
    plt.barh(team_df["map_name"], team_df["map_play_count"])
    plt.title(f"{team_name} - Map Play Count")
    plt.xlabel("Maps Played")
    plt.ylabel("Map")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"{team_name.replace(' ', '_')}_map_play_count.png", dpi=150)
    plt.close()

    team_df = team_df.sort_values("map_winrate", ascending=True)

    plt.figure(figsize=(8, 5))
    plt.barh(team_df["map_name"], team_df["map_winrate"])
    plt.title(f"{team_name} - Map Winrate")
    plt.xlabel("Winrate")
    plt.ylabel("Map")
    plt.xlim(0, 1)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"{team_name.replace(' ', '_')}_map_winrate.png", dpi=150)
    plt.close()


def save_matchup_comparison(team_stats: pd.DataFrame, team1: str, team2: str) -> None:
    t1 = team_stats[team_stats["team_name"].str.lower() == team1.lower()].copy()
    t2 = team_stats[team_stats["team_name"].str.lower() == team2.lower()].copy()

    if t1.empty or t2.empty:
        print("Missing team stats for matchup comparison")
        return

    merged = t1[["map_name", "map_winrate"]].merge(
        t2[["map_name", "map_winrate"]],
        on="map_name",
        how="outer",
        suffixes=(f"_{team1}", f"_{team2}"),
    ).fillna(0)

    merged = merged.sort_values("map_name")

    plt.figure(figsize=(9, 5))
    x = range(len(merged))
    width = 0.35

    plt.bar(
        [i - width / 2 for i in x],
        merged[f"map_winrate_{team1}"],
        width=width,
        label=team1,
    )
    plt.bar(
        [i + width / 2 for i in x],
        merged[f"map_winrate_{team2}"],
        width=width,
        label=team2,
    )

    plt.xticks(list(x), merged["map_name"], rotation=45)
    plt.ylim(0, 1)
    plt.title(f"Map Winrate Comparison: {team1} vs {team2}")
    plt.ylabel("Winrate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / f"{team1.replace(' ', '_')}_vs_{team2.replace(' ', '_')}_map_comparison.png",
        dpi=150,
    )
    plt.close()


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    map_df = pd.read_parquet(MAP_DATA_PATH)
    team_stats = pd.read_parquet(TEAM_STATS_PATH)

    save_global_map_popularity(map_df)

    # Example teams with good coverage
    teams = ["Sashi Esport", "Nexus"]
    for team in teams:
        save_team_map_profile(team_stats, team)

    save_matchup_comparison(team_stats, "Sashi Esport", "Nexus")

    print(f"Saved figures to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()