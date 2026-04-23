from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss
from xgboost import XGBClassifier


INPUT_PATH = Path("data/processed/features_dataset.parquet")
MODEL_PATH = Path("models/correct_score_xgb.joblib")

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

LABEL_MAP = {
    "2-0": 0,
    "2-1": 1,
    "1-2": 2,
    "0-2": 3,
}
INV_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}


def main() -> None:
    df = pd.read_parquet(INPUT_PATH).copy()

    df = df.dropna(subset=FEATURES + ["correct_score_label", "begin_at"])
    df = df[df["correct_score_label"].isin(LABEL_MAP.keys())].copy()

    df["target"] = df["correct_score_label"].map(LABEL_MAP)
    df = df.sort_values("begin_at").reset_index(drop=True)

    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    X_train = train_df[FEATURES]
    y_train = train_df["target"].astype(int)

    X_test = test_df[FEATURES]
    y_test = test_df["target"].astype(int)

    model = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.03,
        min_child_weight=3,
        subsample=0.8,
        colsample_bytree=0.9,
        objective="multi:softprob",
        num_class=4,
        eval_metric="mlogloss",
        random_state=42,
    )

    model.fit(X_train, y_train)

    test_probs = model.predict_proba(X_test)
    test_preds = test_probs.argmax(axis=1)

    acc = accuracy_score(y_test, test_preds)
    ll = log_loss(y_test, test_probs)

    print(f"Train rows: {len(train_df)}")
    print(f"Test rows: {len(test_df)}")
    print(f"Train date range: {train_df['begin_at'].min()} -> {train_df['begin_at'].max()}")
    print(f"Test date range: {test_df['begin_at'].min()} -> {test_df['begin_at'].max()}")
    print(f"Accuracy: {acc:.4f}")
    print(f"Multiclass LogLoss: {ll:.4f}")

    print("\nTarget distribution:")
    print(df["correct_score_label"].value_counts())

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "features": FEATURES,
            "label_map": LABEL_MAP,
            "inv_label_map": INV_LABEL_MAP,
            "model_type": "correct_score_xgboost",
        },
        MODEL_PATH,
    )

    print(f"\nSaved correct score model to {MODEL_PATH}")


if __name__ == "__main__":
    main()