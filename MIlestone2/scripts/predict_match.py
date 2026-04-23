from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd


MODEL_PATH = Path("models/match_winner_xgb.joblib")
DATA_PATH = Path("data/processed/features_dataset.parquet")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--team1", required=True)
    parser.add_argument("--team2", required=True)
    args = parser.parse_args()

    artifact = joblib.load(MODEL_PATH)
    model = artifact["model"]
    features = artifact["features"]

    df = pd.read_parquet(DATA_PATH).copy()

    candidates = df[
        (df["team1_name"].str.lower() == args.team1.lower())
        & (df["team2_name"].str.lower() == args.team2.lower())
    ].copy()

    if candidates.empty:
        candidates = df[
            (df["team1_name"].str.lower() == args.team2.lower())
            & (df["team2_name"].str.lower() == args.team1.lower())
        ].copy()

    if candidates.empty:
        print("❌ No historical data found for this matchup.")
        return

    row = candidates.sort_values("begin_at").iloc[-1:].copy()
    X = row[features]

    probs = model.predict_proba(X)[0]
    prob_team1 = float(probs[1])
    prob_team2 = float(probs[0])

    team1 = row.iloc[0]["team1_name"]
    team2 = row.iloc[0]["team2_name"]
    winner = team1 if prob_team1 >= 0.5 else team2

    # ===== CLEAN OUTPUT =====
    print("\n" + "=" * 50)
    print("📊 MATCH PREDICTION")
    print("=" * 50)

    summary_df = pd.DataFrame({
        "Team": [team1, team2],
        "Win Probability": [prob_team1, prob_team2],
    })

    print(summary_df.to_string(index=False))

    print("\n🏆 Predicted Winner:", winner)
    print("=" * 50)

    # ===== FEATURE SNAPSHOT =====
    print("\n🔍 Feature Snapshot (Model Input):")

    feature_df = row[features].T.reset_index()
    feature_df.columns = ["Feature", "Value"]

    print(feature_df.to_string(index=False))


if __name__ == "__main__":
    main()