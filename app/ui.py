"""Streamlit form for the campaign office. Uses the same saved pipeline as the API.

    streamlit run app/ui.py      then open http://localhost:8501
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from src import config, predict

st.set_page_config(page_title="Which seats to fight for?", layout="centered")
model, meta = predict.load()

st.title("Seat win probability")
st.caption(f"Model {meta['model_version']} ({meta['model_family']}), trained on ECN 2079 results. "
           f"MLflow run {meta['mlflow_run_id'][:8]}.")
st.warning("Trained on the 2079 election only. On the 2082 wave election it failed badly, "
           "so treat these numbers as a starting point for discussion, not a forecast.")

with st.form("candidate"):
    col1, col2 = st.columns(2)
    party = col1.selectbox("Party", list(config.PARTY_LABELS), format_func=lambda k: config.PARTY_LABELS[k])
    gender = col2.selectbox("Gender", list(config.GENDER_LABELS), format_func=lambda k: config.GENDER_LABELS[k])
    province = col1.selectbox("Province", list(config.PROVINCES.values()))
    district = col2.selectbox("District", sorted(config.DISTRICTS.values()), index=sorted(config.DISTRICTS.values()).index("Jhapa"))
    age = col1.number_input("Age", min_value=25, max_value=100, value=50)
    edu_choice = col2.selectbox("Education", ["unknown"] + list(config.EDU_LABELS),
                                format_func=lambda k: "Not given" if k == "unknown" else config.EDU_LABELS[k], index=5)
    has_experience = col1.checkbox("Nomination lists experience", value=True)
    n_candidates = col2.number_input("Candidates in this seat", min_value=1, max_value=60, value=14)
    n_major_rivals = col1.number_input("Congress/UML/Maoist rivals in this seat", min_value=0, max_value=5, value=1)
    submitted = st.form_submit_button("Predict")

if submitted:
    record = {
        "party_group": party, "gender": gender, "province": province, "district": district,
        "age": int(age), "edu_level": None if edu_choice == "unknown" else int(edu_choice),
        "has_experience": int(has_experience), "n_candidates": int(n_candidates), "n_major_rivals": int(n_major_rivals),
    }
    result = predict.predict(record)[0]
    st.metric("Win probability", f"{result['win_probability']:.0%}")
    st.subheader(result["band"].title())
    st.write(result["recommended_action"])
    st.caption(f"Swing band is {config.SWING_LOW:.0%} to {config.SWING_HIGH:.0%}. "
               f"The office can support about {config.CAMPAIGN_CAPACITY_SEATS} seats.")

with st.expander("What drives the model? (permutation importance on test seats)"):
    importance = pd.read_csv(config.REPORTS_DIR / "permutation_importance.csv")
    st.bar_chart(importance.set_index("feature")["importance_mean"])
    st.caption("How much test PR-AUC drops when one column is shuffled. Party is by far the biggest driver.")
