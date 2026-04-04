from __future__ import annotations

from itertools import product
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss
from xgboost import XGBClassifier


INPUT_PATH = Path("data/processed/features_dataset.parquet")

FEATURES = [
    "team1_winrate",
    "team2_winrate",
    "winrate_diff",

    "team1_recent_winrate_5",
    "team2_recent_winrate_5",
    "recent_winrate_diff_5",

    "team1_recent_winrate_10",
    "team2_recent_winrate_10",
    "recent_winrate_diff_10",

    "team1_recent_winrate_20",
    "team2_recent_winrate_20",
    "recent_winrate_diff_20",

    "team1_matches_played",
    "team2_matches_played",
    "matches_played_diff",

    "team1_elo",
    "team2_elo",
    "elo_diff",

    "h2h_team1_winrate",
    "h2h_matches_played",

    "team1_days_since_last_match",
    "team2_days_since_last_match",
    "days_since_diff",

    "tournament_tier_num",

    "is_bo1",
    "is_bo3",
    "is_bo5",
]


def main() -> None:
    df = pd.read_parquet(INPUT_PATH).copy()
    df = df.dropna(subset=FEATURES + ["team1_win", "begin_at"])
    df = df.sort_values("begin_at").reset_index(drop=True)

    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    X_train = train_df[FEATURES]
    y_train = train_df["team1_win"].astype(int)
    X_test = test_df[FEATURES]
    y_test = test_df["team1_win"].astype(int)

    grid = {
        "n_estimators": [200, 300, 500],
        "max_depth": [4, 5, 6],
        "learning_rate": [0.03, 0.05, 0.08],
        "min_child_weight": [1, 3],
        "subsample": [0.8, 0.9],
        "colsample_bytree": [0.8, 0.9],
    }

    keys = list(grid.keys())
    values = [grid[k] for k in keys]

    results = []

    for combo in product(*values):
        params = dict(zip(keys, combo))

        model = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            **params,
        )

        model.fit(X_train, y_train)
        probs = model.predict_proba(X_test)[:, 1]

        auc = roc_auc_score(y_test, probs)
        ll = log_loss(y_test, probs)
        brier = brier_score_loss(y_test, probs)

        row = params.copy()
        row.update({
            "auc": auc,
            "logloss": ll,
            "brier": brier,
        })
        results.append(row)

        print(
            f"params={params} | "
            f"AUC={auc:.4f} | LogLoss={ll:.4f} | Brier={brier:.4f}"
        )

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(["logloss", "brier", "auc"], ascending=[True, True, False])

    out_path = Path("reports/evaluation/xgb_tuning_results.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(out_path, index=False)

    print("\n==== BEST CONFIGS ====")
    print(results_df.head(10).to_string(index=False))
    print(f"\nSaved tuning results to {out_path}")


if __name__ == "__main__":
    main()