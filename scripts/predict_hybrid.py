from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd


MATCH_MODEL_PATH = Path("models/match_winner_xgb.joblib")
SCORE_MODEL_PATH = Path("models/correct_score_xgb.joblib")
MAP_MODEL_PATH = Path("models/map_winner_xgb.joblib")

MATCH_FEATURES_PATH = Path("data/processed/features_dataset.parquet")
MAP_FEATURES_PATH = Path("data/processed/map_features_dataset.parquet")


def get_latest_match_row(df: pd.DataFrame, team1: str, team2: str) -> pd.DataFrame:
    candidates = df[
        (df["team1_name"].str.lower() == team1.lower())
        & (df["team2_name"].str.lower() == team2.lower())
    ].copy()

    if candidates.empty:
        candidates = df[
            (df["team1_name"].str.lower() == team2.lower())
            & (df["team2_name"].str.lower() == team1.lower())
        ].copy()

    if candidates.empty:
        raise ValueError("No historical match feature row found for this matchup.")

    return candidates.sort_values("begin_at").iloc[-1:].copy()


def get_latest_map_row(df: pd.DataFrame, team1: str, team2: str) -> pd.DataFrame:
    candidates = df[
        (df["team1_name"].str.lower() == team1.lower())
        & (df["team2_name"].str.lower() == team2.lower())
    ].copy()

    if candidates.empty:
        candidates = df[
            (df["team1_name"].str.lower() == team2.lower())
            & (df["team2_name"].str.lower() == team1.lower())
        ].copy()

    if candidates.empty:
        raise ValueError("No historical map feature row found for this matchup.")

    return candidates.sort_values("game_begin_at").iloc[-1:].copy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--team1", required=True)
    parser.add_argument("--team2", required=True)
    args = parser.parse_args()

    # Load artifacts
    match_artifact = joblib.load(MATCH_MODEL_PATH)
    score_artifact = joblib.load(SCORE_MODEL_PATH)
    map_artifact = joblib.load(MAP_MODEL_PATH)

    match_model = match_artifact["model"]
    score_model = score_artifact["model"]
    map_model = map_artifact["model"]

    match_features = match_artifact["features"]
    score_features = score_artifact["features"]
    map_features = map_artifact["features"]

    inv_label_map = score_artifact["inv_label_map"]

    # Load datasets
    match_df = pd.read_parquet(MATCH_FEATURES_PATH)
    map_df = pd.read_parquet(MAP_FEATURES_PATH)

    # Get latest rows
    match_row = get_latest_match_row(match_df, args.team1, args.team2)
    map_row = get_latest_map_row(map_df, args.team1, args.team2)

    team1_name = match_row.iloc[0]["team1_name"]
    team2_name = match_row.iloc[0]["team2_name"]

    # === Match winner ===
    X_match = match_row[match_features]
    match_probs = match_model.predict_proba(X_match)[0]
    p_team2_match = float(match_probs[0])
    p_team1_match = float(match_probs[1])

    # === Correct score ===
    X_score = match_row[score_features]
    score_probs = score_model.predict_proba(X_score)[0]

    score_prob_dict = {
        inv_label_map[i]: float(score_probs[i]) for i in range(len(score_probs))
    }

    # === Map winner ===
    X_map = map_row[map_features].copy()

    # build map1, map2, map3 views
    map_prob_dict = {}
    for pos in [1, 2, 3]:
        Xp = X_map.copy()
        Xp["map_position"] = pos
        Xp["is_map1"] = 1 if pos == 1 else 0
        Xp["is_map2"] = 1 if pos == 2 else 0
        Xp["is_map3"] = 1 if pos == 3 else 0
        Xp["is_map4"] = 0
        Xp["is_map5"] = 0

        probs = map_model.predict_proba(Xp)[0]
        map_prob_dict[f"map{pos}"] = {
            team1_name: float(probs[1]),
            team2_name: float(probs[0]),
        }

    # === Derived outputs from correct score ===

    # Totals
    over_2_5 = score_prob_dict.get("2-1", 0.0) + score_prob_dict.get("1-2", 0.0)
    under_2_5 = score_prob_dict.get("2-0", 0.0) + score_prob_dict.get("0-2", 0.0)

    # Match handicap-ish outputs
    team1_minus_1_5 = score_prob_dict.get("2-0", 0.0)
    team2_plus_1_5 = score_prob_dict.get("0-2", 0.0) + score_prob_dict.get("1-2", 0.0) + score_prob_dict.get("2-1", 0.0)

    team2_minus_1_5 = score_prob_dict.get("0-2", 0.0)
    team1_plus_1_5 = score_prob_dict.get("2-0", 0.0) + score_prob_dict.get("2-1", 0.0) + score_prob_dict.get("1-2", 0.0)

    # === Output ===
    print("\n" + "=" * 70)
    print("HYBRID BETTING PREDICTION OUTPUT")
    print("=" * 70)

    print("\n[1] MATCH WINNER")
    match_summary = pd.DataFrame(
        {
            "Team": [team1_name, team2_name],
            "Win Probability": [p_team1_match, p_team2_match],
        }
    )
    print(match_summary.round(4).to_string(index=False))

    print("\n[2] CORRECT SCORE")
    score_summary = pd.DataFrame(
        {
            "Scoreline": list(score_prob_dict.keys()),
            "Probability": list(score_prob_dict.values()),
        }
    ).sort_values("Probability", ascending=False)
    print(score_summary.round(4).to_string(index=False))

    print("\n[3] MAP WINNER PROBABILITIES")
    for map_name, probs in map_prob_dict.items():
        print(f"\n{map_name.upper()}:")
        map_df_out = pd.DataFrame(
            {"Team": list(probs.keys()), "Win Probability": list(probs.values())}
        )
        print(map_df_out.round(4).to_string(index=False))

    print("\n[4] TOTALS (Maps)")
    totals_df = pd.DataFrame(
        {
            "Market": ["Over 2.5 Maps", "Under 2.5 Maps"],
            "Probability": [over_2_5, under_2_5],
        }
    )
    print(totals_df.round(4).to_string(index=False))

    print("\n[5] MATCH HANDICAP (Derived)")
    handicap_df = pd.DataFrame(
        {
            "Market": [
                f"{team1_name} -1.5",
                f"{team1_name} +1.5",
                f"{team2_name} -1.5",
                f"{team2_name} +1.5",
            ],
            "Probability": [
                team1_minus_1_5,
                team1_plus_1_5,
                team2_minus_1_5,
                team2_plus_1_5,
            ],
        }
    )
    print(handicap_df.round(4).to_string(index=False))

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()