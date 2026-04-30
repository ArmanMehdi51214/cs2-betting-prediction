from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pandas as pd


MAP_STATS_PATH = Path("data/processed/team_map_stats.parquet")


class VetoEngine:
    def __init__(self) -> None:
        self.map_stats = pd.read_parquet(MAP_STATS_PATH)
    def _get_team_maps(self, team_name: str) -> pd.DataFrame:
        return self.map_stats[
            self.map_stats["team_name"].str.lower() == team_name.lower()
        ].copy()
    def _get_best_maps(self, df: pd.DataFrame, n: int = 3) -> List[str]:
        return (
            df.sort_values(
                ["map_winrate", "map_play_rate"],
                ascending=False,
            )["map_name"]
            .head(n)
            .tolist()
        )

    def _get_worst_maps(self, df: pd.DataFrame, n: int = 2) -> List[str]:
        return (
            df.sort_values(
                ["map_winrate", "map_play_rate"],
                ascending=True,
            )["map_name"]
            .head(n)
            .tolist()
        )

    def _get_common_maps(self, df1: pd.DataFrame, df2: pd.DataFrame) -> List[str]:
        maps1 = set(df1["map_name"])
        maps2 = set(df2["map_name"])
        return list(maps1 & maps2)

    def predict(self, team1: str, team2: str) -> Dict:
        df1 = self._get_team_maps(team1)
        df2 = self._get_team_maps(team2)

        if df1.empty or df2.empty:
            return {
                "likely_maps": [],
                "error": "Insufficient map data for one or both teams",
            }

        team1_best = self._get_best_maps(df1)
        team2_best = self._get_best_maps(df2)

        team1_worst = self._get_worst_maps(df1)
        team2_worst = self._get_worst_maps(df2)

        common_maps = self._get_common_maps(df1, df2)

        # Score maps based on both teams
        scored_maps = []

        for m in common_maps:
            t1_row = df1[df1["map_name"] == m]
            t2_row = df2[df2["map_name"] == m]

            if t1_row.empty or t2_row.empty:
                continue

            t1_score = (
                t1_row["map_winrate"].values[0]
                * t1_row["map_play_rate"].values[0]
            )
            t2_score = (
                t2_row["map_winrate"].values[0]
                * t2_row["map_play_rate"].values[0]
            )

            total_score = t1_score + t2_score
            scored_maps.append((m, total_score))

        scored_maps.sort(key=lambda x: x[1], reverse=True)

        likely_maps = [m for m, _ in scored_maps[:3]]

        return {
            "likely_maps": likely_maps,
            "team1_best_maps": team1_best,
            "team2_best_maps": team2_best,
            "team1_weak_maps": team1_worst,
            "team2_weak_maps": team2_worst,
        }