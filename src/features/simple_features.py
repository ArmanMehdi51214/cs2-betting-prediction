from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import pandas as pd


INPUT_PATH = "data/interim/match_level_dataset.parquet"
OUTPUT_PATH = "data/processed/features_dataset.parquet"


def rolling_wr(history: list[int], n: int) -> float:
    if not history:
        return 0.5
    vals = history[-n:]
    return sum(vals) / len(vals)


def safe_tier_value(tier: object) -> int:
    tier_map = {"s": 5, "a": 4, "b": 3, "c": 2, "d": 1}
    if pd.isna(tier):
        return 0
    return tier_map.get(str(tier).lower(), 0)


def safe_days_since(last_seen: pd.Timestamp | None, current: pd.Timestamp) -> float:
    if last_seen is None or pd.isna(current):
        return 30.0
    return max((current - last_seen).total_seconds() / 86400.0, 0.0)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.sort_values("begin_at").reset_index(drop=True)

    team_stats: dict[int, dict] = {}
    h2h_stats: dict[tuple[int, int], dict] = defaultdict(lambda: {"a_wins": 0, "matches": 0})
    rows = []

    for _, row in df.iterrows():
        t1 = row["team1_id"]
        t2 = row["team2_id"]
        t1_win = row["team1_win"]
        current_time = row["begin_at"]

        # Initialize teams
        for t in [t1, t2]:
            if t not in team_stats:
                team_stats[t] = {
                    "wins": 0,
                    "matches": 0,
                    "history": [],
                    "elo": 1500.0,
                    "last_seen": None,
                }

        t1_stats = team_stats[t1]
        t2_stats = team_stats[t2]

        # === Pre-match features ===

        # Winrate
        t1_wr = t1_stats["wins"] / t1_stats["matches"] if t1_stats["matches"] > 0 else 0.5
        t2_wr = t2_stats["wins"] / t2_stats["matches"] if t2_stats["matches"] > 0 else 0.5

        # Rolling
        t1_recent_5 = rolling_wr(t1_stats["history"], 5)
        t2_recent_5 = rolling_wr(t2_stats["history"], 5)

        t1_recent_10 = rolling_wr(t1_stats["history"], 10)
        t2_recent_10 = rolling_wr(t2_stats["history"], 10)

        t1_recent_20 = rolling_wr(t1_stats["history"], 20)
        t2_recent_20 = rolling_wr(t2_stats["history"], 20)

        # Elo
        t1_elo = t1_stats["elo"]
        t2_elo = t2_stats["elo"]
        elo_diff = t1_elo - t2_elo

        # H2H
        h2h_key = (t1, t2)
        h2h = h2h_stats[h2h_key]
        h2h_t1_wr = h2h["a_wins"] / h2h["matches"] if h2h["matches"] > 0 else 0.5
        h2h_matches = h2h["matches"]

        # Experience
        t1_matches = t1_stats["matches"]
        t2_matches = t2_stats["matches"]

        # Rest
        t1_days_since = safe_days_since(t1_stats["last_seen"], current_time)
        t2_days_since = safe_days_since(t2_stats["last_seen"], current_time)

        # Context
        tier_num = safe_tier_value(row.get("tournament_tier"))
        bo = row.get("number_of_games")
        bo = int(bo) if pd.notna(bo) else 1

        # === Correct Score Target (NEW) ===
        team1_score = row.get("team1_score")
        team2_score = row.get("team2_score")

        correct_score_label = None
        if pd.notna(team1_score) and pd.notna(team2_score):
            score_pair = f"{int(team1_score)}-{int(team2_score)}"
            if score_pair in {"2-0", "2-1", "1-2", "0-2"}:
                correct_score_label = score_pair

        # === Build row ===
        new_row = row.to_dict()
        new_row.update(
            {
                # existing features
                "team1_winrate": t1_wr,
                "team2_winrate": t2_wr,
                "winrate_diff": t1_wr - t2_wr,

                "team1_recent_winrate_5": t1_recent_5,
                "team2_recent_winrate_5": t2_recent_5,
                "recent_winrate_diff_5": t1_recent_5 - t2_recent_5,

                "team1_recent_winrate_10": t1_recent_10,
                "team2_recent_winrate_10": t2_recent_10,
                "recent_winrate_diff_10": t1_recent_10 - t2_recent_10,

                "team1_recent_winrate_20": t1_recent_20,
                "team2_recent_winrate_20": t2_recent_20,
                "recent_winrate_diff_20": t1_recent_20 - t2_recent_20,

                "team1_matches_played": t1_matches,
                "team2_matches_played": t2_matches,
                "matches_played_diff": t1_matches - t2_matches,

                "team1_elo": t1_elo,
                "team2_elo": t2_elo,
                "elo_diff": elo_diff,

                "h2h_team1_winrate": h2h_t1_wr,
                "h2h_matches_played": h2h_matches,

                "team1_days_since_last_match": t1_days_since,
                "team2_days_since_last_match": t2_days_since,
                "days_since_diff": t1_days_since - t2_days_since,

                "tournament_tier_num": tier_num,
                "is_bo1": 1 if bo == 1 else 0,
                "is_bo3": 1 if bo == 3 else 0,
                "is_bo5": 1 if bo == 5 else 0,

                # NEW TARGET
                "correct_score_label": correct_score_label,
            }
        )

        rows.append(new_row)

        # === Update stats AFTER match ===
        t1_stats["matches"] += 1
        t2_stats["matches"] += 1

        expected_t1 = 1 / (1 + 10 ** ((t2_elo - t1_elo) / 400))
        k = 20

        if t1_win == 1:
            actual_t1 = 1
            t1_stats["wins"] += 1
            t1_stats["history"].append(1)
            t2_stats["history"].append(0)
            h2h_stats[(t1, t2)]["a_wins"] += 1
        else:
            actual_t1 = 0
            t1_stats["history"].append(0)
            t2_stats["history"].append(1)
            t2_stats["wins"] += 1
            h2h_stats[(t2, t1)]["a_wins"] += 1

        h2h_stats[(t1, t2)]["matches"] += 1
        h2h_stats[(t2, t1)]["matches"] += 1

        t1_stats["elo"] = t1_elo + k * (actual_t1 - expected_t1)
        t2_stats["elo"] = t2_elo + k * ((1 - actual_t1) - (1 - expected_t1))

        t1_stats["last_seen"] = current_time
        t2_stats["last_seen"] = current_time

    return pd.DataFrame(rows)


def main() -> None:
    df = pd.read_parquet(INPUT_PATH)
    features_df = build_features(df)

    Path("data/processed").mkdir(parents=True, exist_ok=True)
    features_df.to_parquet(OUTPUT_PATH, index=False)

    print(f"Saved features dataset: {OUTPUT_PATH}")
    print("\nSample:")
    print(features_df.head())


if __name__ == "__main__":
    main()