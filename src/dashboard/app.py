from __future__ import annotations

import pandas as pd
import streamlit as st

from src.inference.predictor import get_predictor


st.set_page_config(page_title="CS2 Betting Predictor", layout="wide")

st.title("CS2 Betting Prediction Dashboard")
st.caption("Milestone 3 basic UI")

predictor = get_predictor()

team1 = st.text_input("Team 1", value="aimclub")
team2 = st.text_input("Team 2", value="FUT Turkuaz")

if st.button("Predict"):
    try:
        result = predictor.predict_match(team1, team2)

        st.subheader("Match Winner")
        match_df = pd.DataFrame(
            {
                "Team": [
                    result["matchup"]["team1"],
                    result["matchup"]["team2"],
                ],
                "Win Probability": [
                    result["match_winner"]["team1_probability"],
                    result["match_winner"]["team2_probability"],
                ],
            }
        )
        st.dataframe(match_df, use_container_width=True)
        st.success(f"Predicted Winner: {result['match_winner']['predicted_winner']}")

        st.subheader("Correct Score")
        score_df = pd.DataFrame(
            {
                "Scoreline": list(result["correct_score"].keys()),
                "Probability": list(result["correct_score"].values()),
            }
        ).sort_values("Probability", ascending=False)
        st.dataframe(score_df, use_container_width=True)

        st.subheader("Map Winner Probabilities")
        for map_name, probs in result["map_winner"].items():
            st.markdown(f"**{map_name.upper()}**")
            map_df = pd.DataFrame(
                {
                    "Team": list(probs.keys()),
                    "Win Probability": list(probs.values()),
                }
            )
            st.dataframe(map_df, use_container_width=True)

        st.subheader("Totals")
        totals_df = pd.DataFrame(
            {
                "Market": list(result["totals"].keys()),
                "Probability": list(result["totals"].values()),
            }
        )
        st.dataframe(totals_df, use_container_width=True)

        st.subheader("Handicap")
        handicap_df = pd.DataFrame(
            {
                "Market": list(result["handicap"].keys()),
                "Probability": list(result["handicap"].values()),
            }
        )
        st.dataframe(handicap_df, use_container_width=True)

    except Exception as e:
        st.error(str(e))