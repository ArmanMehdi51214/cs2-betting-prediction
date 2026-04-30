from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.inference.veto import VetoEngine


MATCH_MODEL_PATH = Path("models/match_winner_xgb.joblib")
SCORE_MODEL_PATH = Path("models/correct_score_xgb.joblib")
MAP_MODEL_PATH = Path("models/map_winner_xgb.joblib")

MATCH_FEATURES_PATH = Path("data/processed/features_dataset.parquet")
MAP_FEATURES_PATH = Path("data/processed/map_features_dataset.parquet")


class HybridPredictor:
    def __init__(
        self,
        match_model_path: Path = MATCH_MODEL_PATH,
        score_model_path: Path = SCORE_MODEL_PATH,
        map_model_path: Path = MAP_MODEL_PATH,
        match_features_path: Path = MATCH_FEATURES_PATH,
        map_features_path: Path = MAP_FEATURES_PATH,
    ) -> None:
        self.match_artifact = joblib.load(match_model_path)
        self.score_artifact = joblib.load(score_model_path)
        self.map_artifact = joblib.load(map_model_path)

        self.match_model = self.match_artifact["model"]
        self.score_model = self.score_artifact["model"]
        self.map_model = self.map_artifact["model"]

        self.match_features = self.match_artifact["features"]
        self.score_features = self.score_artifact["features"]
        self.map_features = self.map_artifact["features"]

        self.inv_label_map = self.score_artifact["inv_label_map"]

        self.match_df = pd.read_parquet(match_features_path)
        self.map_df = pd.read_parquet(map_features_path)

        self.veto_engine = VetoEngine()

    @staticmethod
    def _find_latest_row(
        df: pd.DataFrame,
        team1: str,
        team2: str,
        time_col: str,
    ) -> pd.DataFrame:
        candidates = df[
            (df["team1_name"].str.lower() == team1.lower())
            & (df["team2_name"].str.lower() == team2.lower())
        ].copy()

        reversed_order = False
        if candidates.empty:
            candidates = df[
                (df["team1_name"].str.lower() == team2.lower())
                & (df["team2_name"].str.lower() == team1.lower())
            ].copy()
            reversed_order = not candidates.empty

        if candidates.empty:
            raise ValueError(f"No historical row found for matchup: {team1} vs {team2}")

        row = candidates.sort_values(time_col).iloc[-1:].copy()
        row["_reversed_order"] = reversed_order
        return row

    def _predict_match_winner(self, row: pd.DataFrame) -> dict[str, Any]:
        probs = self.match_model.predict_proba(row[self.match_features])[0]
        return {
            "team1_probability": float(probs[1]),
            "team2_probability": float(probs[0]),
        }

    def _predict_correct_score(self, row: pd.DataFrame) -> dict[str, float]:
        probs = self.score_model.predict_proba(row[self.score_features])[0]
        return {
            self.inv_label_map[i]: float(probs[i]) for i in range(len(probs))
        }

    def _predict_map_probs(
        self,
        row: pd.DataFrame,
        team1_name: str,
        team2_name: str,
    ) -> dict[str, dict[str, float]]:
        outputs: dict[str, dict[str, float]] = {}

        for pos in [1, 2, 3]:
            x = row[self.map_features].copy()
            x["map_position"] = pos
            x["is_map1"] = 1 if pos == 1 else 0
            x["is_map2"] = 1 if pos == 2 else 0
            x["is_map3"] = 1 if pos == 3 else 0
            x["is_map4"] = 0
            x["is_map5"] = 0

            probs = self.map_model.predict_proba(x)[0]
            outputs[f"map{pos}"] = {
                team1_name: float(probs[1]),
                team2_name: float(probs[0]),
            }

        return outputs

    @staticmethod
    def _derive_totals(score_probs: dict[str, float]) -> dict[str, float]:
        over_2_5 = score_probs.get("2-1", 0.0) + score_probs.get("1-2", 0.0)
        under_2_5 = score_probs.get("2-0", 0.0) + score_probs.get("0-2", 0.0)

        return {
            "over_2_5_maps": float(over_2_5),
            "under_2_5_maps": float(under_2_5),
        }

    @staticmethod
    def _derive_handicap(
        score_probs: dict[str, float],
        team1_name: str,
        team2_name: str,
    ) -> dict[str, float]:
        return {
            f"{team1_name}_minus_1_5": float(score_probs.get("2-0", 0.0)),
            f"{team1_name}_plus_1_5": float(
                score_probs.get("2-0", 0.0)
                + score_probs.get("2-1", 0.0)
                + score_probs.get("1-2", 0.0)
            ),
            f"{team2_name}_minus_1_5": float(score_probs.get("0-2", 0.0)),
            f"{team2_name}_plus_1_5": float(
                score_probs.get("0-2", 0.0)
                + score_probs.get("1-2", 0.0)
                + score_probs.get("2-1", 0.0)
            ),
        }

    def predict_match(self, team1: str, team2: str) -> dict[str, Any]:
        match_row = self._find_latest_row(self.match_df, team1, team2, "begin_at")
        map_row = self._find_latest_row(self.map_df, team1, team2, "game_begin_at")

        team1_name = str(match_row.iloc[0]["team1_name"])
        team2_name = str(match_row.iloc[0]["team2_name"])

        match_winner = self._predict_match_winner(match_row)
        correct_score = self._predict_correct_score(match_row)
        map_winner = self._predict_map_probs(map_row, team1_name, team2_name)
        totals = self._derive_totals(correct_score)
        handicap = self._derive_handicap(correct_score, team1_name, team2_name)
        veto = self.veto_engine.predict(team1_name, team2_name)

        predicted_winner = (
            team1_name
            if match_winner["team1_probability"] >= match_winner["team2_probability"]
            else team2_name
        )

        return {
            "matchup": {
                "team1": team1_name,
                "team2": team2_name,
            },
            "match_winner": {
                **match_winner,
                "predicted_winner": predicted_winner,
            },
            "correct_score": correct_score,
            "map_winner": map_winner,
            "totals": totals,
            "handicap": handicap,
            "veto": veto,
        }


def get_predictor() -> HybridPredictor:
    return HybridPredictor()