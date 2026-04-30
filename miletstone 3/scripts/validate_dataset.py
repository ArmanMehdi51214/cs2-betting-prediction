from __future__ import annotations

import pandas as pd


INPUT_PATH = "data/interim/match_level_dataset.parquet"


def main() -> None:
    df = pd.read_parquet(INPUT_PATH)

    print("==== DATASET VALIDATION REPORT ====")
    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")
    print(f"Unique match_id: {df['match_id'].nunique()}")
    print(f"Duplicate match_id rows: {df.duplicated(subset=['match_id']).sum()}")

    print("\n---- Missing Values ----")
    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    print(missing if not missing.empty else "No missing values")

    print("\n---- Target Distribution ----")
    print(df["team1_win"].value_counts(dropna=False))

    print("\n---- Match Format Distribution ----")
    print(df["number_of_games"].value_counts(dropna=False).sort_index())

    print("\n---- Tournament Tier Distribution ----")
    print(df["tournament_tier"].value_counts(dropna=False))

    print("\n---- Time Coverage ----")
    print(f"Min begin_at: {df['begin_at'].min()}")
    print(f"Max begin_at: {df['begin_at'].max()}")

    print("\n---- Basic Sanity Checks ----")
    invalid_same_team = (df["team1_id"] == df["team2_id"]).sum()
    print(f"Rows where team1_id == team2_id: {invalid_same_team}")

    invalid_winner = (~df["winner_id"].isin(df["team1_id"]) & ~df["winner_id"].isin(df["team2_id"])).sum()
    print(f"Potential invalid winner rows (rough check): {invalid_winner}")


if __name__ == "__main__":
    main()