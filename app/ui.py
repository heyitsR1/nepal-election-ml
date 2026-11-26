"""Streamlit app for the campaign office. Runs on its own (no FastAPI needed), so it can go on
Streamlit Community Cloud. It loads models/model.joblib through src/predict.py.

    streamlit run app/ui.py      then open http://localhost:8501
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import altair as alt
import pandas as pd
import streamlit as st

from src import config, data, evaluate, predict
from src.features import to_frame

st.set_page_config(page_title="Which seats to fight for? Nepal FPTP", page_icon="🗳️", layout="wide")

BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#8a8a85"

# English names for the parties that matter. Anything else falls back to its group label.
PARTY_EN = {
    "नेपाली काँग्रेस": "Nepali Congress",
    "नेपाली कांग्रेस": "Nepali Congress",
    "नेपाल कम्युनिष्ट पार्टी (एमाले)": "CPN (UML)",
    "नेपाल कम्युनिष्ट पार्टी (एकीकृत मार्क्सवादी लेनिनवादी)": "CPN (UML)",
    "नेपाल कम्युनिष्ट पार्टी (माओवादी केन्द्र)(एकल चुनाव चिन्ह)": "CPN (Maoist Centre)",
    "नेपाली कम्युनिष्ट पार्टी": "Nepali Communist Party (Maoist Centre merger)",
    "नेपाल कम्युनिस्ट पार्टी (माओवादी)": "CPN (Maoist, Biplav)",
    "नेपाल कम्युनिष्ट पार्टी (एकिकृत समाजबादी)": "CPN (Unified Socialist)",
    "राष्ट्रिय स्वतन्त्र पार्टी": "Rastriya Swatantra Party (RSP)",
    "राष्ट्रिय प्रजातन्त्र पार्टी": "Rastriya Prajatantra Party (RPP)",
    "राष्ट्रिय प्रजातन्त्र पार्टी नेपाल": "RPP Nepal",
    "जनता समाजवादी पार्टी, नेपाल": "Janata Samajbadi Party (JSP)",
    "लोकतान्त्रिक समाजवादी पार्टी, नेपाल": "Loktantrik Samajbadi Party (LSP)",
    "जनमत पार्टी": "Janamat Party",
    "नागरिक उन्मुक्ति पार्टी": "Nagarik Unmukti Party",
    "नेपाल मजदुर किसान पार्टी": "Nepal Workers and Peasants Party",
    "मंगोल नेशनल अर्गनाइजेसन": "Mongol National Organisation",
    "हाम्रो नेपाली पार्टी": "Hamro Nepali Party",
    "राष्ट्रिय जनमुक्ति पार्टी": "Rastriya Janamukti Party",
    "नेपाली कांग्रेस (बी.पी.)": "Nepali Congress (B.P.)",
    "श्रम संस्कृति पार्टी": "Shram Sanskriti Party",
    "उज्यालो नेपाल पार्टी": "Ujyaalo Nepal Party",
    "राष्ट्रिय जनमोर्चा": "Rastriya Janamorcha",
    "स्वतन्त्र": "Independent",
}
GROUP_SHORT = {
    "congress": "Congress", "uml": "UML", "maoist": "Maoist", "unified_socialist": "Unified Socialist",
    "rsp": "RSP", "rpp": "RPP", "madhesh": "Madhesh parties", "other_party": "Other parties",
    "independent": "Independents",
}
INPUT_LABELS = {
    "party_group": "Party", "gender": "Gender", "province": "Province", "district": "District", "age": "Age",
    "edu_level": "Education", "has_experience": "Lists experience", "n_candidates": "Candidates in seat",
    "n_major_rivals": "Big-3 rivals in seat",
}


def party_english(row):
    return PARTY_EN.get(row["party_name"], GROUP_SHORT[row["party_group"]])


def edu_text(level):
    return "Not given" if pd.isna(level) else config.EDU_LABELS[int(level)]


def band_of(p):
    return predict.recommend(p)[0]


@st.cache_resource
def get_model():
    return predict.load()


@st.cache_data
def seats_2079():
    """2079 candidates with held-out win probabilities: out-of-fold for the 123 training seats and the
    final model for the 42 test seats. So no seat is scored by a model that saw its result."""
    df = data.load_clean(2079)
    train, test = data.split_by_seat(df)
    df = pd.concat([train.assign(split="train (out-of-fold)"), test.assign(split="test")], ignore_index=True)
    heldout = pd.read_csv(config.REPORTS_DIR / "heldout_predictions_2079.csv")
    # heldout was written in the same train-then-test order by train.py, this checks it lines up
    assert (heldout["seat_id"].values == df["seat_id"].values).all()
    assert (heldout["votes_received"].values == df["votes_received"].values).all()
    df["p_win"] = heldout["p_win"].values
    df["party_en"] = df.apply(party_english, axis=1)
    df["seat"] = df["district"] + " " + df["seat_id"].str.split("-").str[1]
    return df


@st.cache_data
def seats_2082():
    model, _ = get_model()
    df = data.load_clean(2082)
    df["p_win"] = model.predict_proba(to_frame(df[config.RAW_INPUT_FEATURES].to_dict("records")))[:, 1]
    df["party_en"] = df.apply(party_english, axis=1)
    df["seat"] = df["district"] + " " + df["seat_id"].str.split("-").str[1]
    return df


def seat_summary(df):
    """One row per seat: the model's top pick, its probability, and whether it won."""
    top = df.sort_values("p_win", ascending=False).groupby("seat_id").head(1)
    winners = df[df["won"] == 1].set_index("seat_id")["party_group"]
    out = top[["seat_id", "seat", "province", "district", "party_group", "p_win", "won"]].copy()
    out["actual_winner_group"] = out["seat_id"].map(winners)
    out["swing"] = out["p_win"].between(config.SWING_LOW, config.SWING_HIGH)
    return out


model, meta = get_model()
df79 = seats_2079()

st.title("Which seats are worth fighting for?")
st.markdown(
    "Win probability for every candidate in Nepal's first-past-the-post House election, built for a party's "
    "central campaign office. Trained on the **2079 (2022)** results from the Election Commission Nepal."
)
st.caption(
    f"Model {meta['model_version']} ({meta['model_family'].replace('_', ' ')}), MLflow run "
    f"{meta['mlflow_run_id'][:8]}. Swing band is {config.SWING_LOW:.0%} to {config.SWING_HIGH:.0%}, "
    f"capacity about {config.CAMPAIGN_CAPACITY_SEATS} seats."
)

tab_seats, tab_try, tab_2082, tab_about = st.tabs(
    ["🗺️ Seat explorer", "🧪 Try a candidate", "🌊 2082 reality check", "ℹ️ About"])

# ---------------- Seat explorer ----------------
with tab_seats:
    summary = seat_summary(df79)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Seats", f"{summary.shape[0]}")
    m2.metric("Model's top pick won", f"{(summary['won'] == 1).mean():.0%}")
    m3.metric("Swing seats (top pick 30-60%)", f"{summary['swing'].sum()}")
    m4.metric("Top pick won in swing seats", f"{summary.loc[summary['swing'], 'won'].mean():.0%}")

    c1, c2, c3 = st.columns(3)
    provinces = list(config.PROVINCES.values())
    province = c1.selectbox("Province (प्रदेश)", provinces, index=provinces.index("Bagmati"))
    districts = sorted(df79.loc[df79["province"] == province, "district"].unique())
    district = c2.selectbox("District (जिल्ला)", districts,
                            index=districts.index("Kathmandu") if "Kathmandu" in districts else 0)
    seat_ids = sorted(df79.loc[df79["district"] == district, "seat_id"].unique(), key=lambda s: int(s.split("-")[1]))
    seat_id = c3.selectbox("Constituency (निर्वाचन क्षेत्र)", seat_ids,
                           format_func=lambda s: f"{district} {s.split('-')[1]}")

    seat = df79[df79["seat_id"] == seat_id].sort_values("p_win", ascending=False).reset_index(drop=True)
    top_p = seat.loc[0, "p_win"]
    winner = seat[seat["won"] == 1].iloc[0]
    pick_right = seat.loc[0, "won"] == 1

    s1, s2, s3 = st.columns(3)
    s1.metric("Model's favourite", seat.loc[0, "party_en"], f"{top_p:.0%} win probability", delta_color="off", delta_arrow="off")
    s2.metric("Actual winner", winner["party_en"], winner["candidate_name"], delta_color="off", delta_arrow="off")
    if config.SWING_LOW <= top_p <= config.SWING_HIGH:
        s3.metric("Seat type", "Swing seat", "worth extra campaign support", delta_color="off", delta_arrow="off")
    elif top_p > config.SWING_HIGH:
        s3.metric("Seat type", "Safe for favourite", "light support is enough", delta_color="off", delta_arrow="off")
    else:
        s3.metric("Seat type", "Wide open", "no candidate above 30%", delta_color="off", delta_arrow="off")

    if pick_right:
        st.success("The model's favourite won this seat.")
    else:
        st.error(f"The model's favourite lost. It gave the real winner {winner['p_win']:.0%}.")

    table = pd.DataFrame({
        "Rank": range(1, len(seat) + 1),
        "Candidate (नाम)": seat["candidate_name"],
        "Party": seat["party_en"],
        "Age": seat["age"].astype("Int64"),
        "Education": seat["edu_level"].map(edu_text),
        "Win probability": seat["p_win"],
        "Model says": seat["p_win"].map(band_of),
        "Result": seat["won"].map({1: "🏆 Won", 0: ""}),
    })
    st.dataframe(
        table, hide_index=True, width="stretch",
        column_config={"Win probability": st.column_config.ProgressColumn(
            "Win probability", format="percent", min_value=0.0, max_value=1.0)},
    )
    st.caption(
        f"This seat was in the **{seat.loc[0, 'split']}** set. Every probability here comes from a model that did "
        "not see this seat's result. Probabilities inside a seat do not have to add up to 100%, because the model "
        "scores each candidate on their own."
    )

    with st.expander("All swing seats in 2079 (top candidate between 30% and 60%)"):
        swing = summary[summary["swing"]].sort_values("p_win", ascending=False)
        st.dataframe(pd.DataFrame({
            "Seat": swing["seat"], "Province": swing["province"],
            "Favourite": swing["party_group"].map(GROUP_SHORT), "Win probability": swing["p_win"].round(2),
            "Actual winner": swing["actual_winner_group"].map(GROUP_SHORT),
            "Favourite won": swing["won"].map({1: "yes", 0: "no"}),
        }), hide_index=True, width="stretch")

# ---------------- Try a candidate ----------------
with tab_try:
    st.markdown("Describe a candidate after nominations close. The model gives a win probability and the "
                "campaign office's next step.")
    left, right = st.columns([1, 1])
    with left:
        a, b = st.columns(2)
        party = a.selectbox("Party", list(config.PARTY_LABELS), format_func=lambda k: config.PARTY_LABELS[k])
        gender = b.selectbox("Gender", list(config.GENDER_LABELS), format_func=lambda k: config.GENDER_LABELS[k])
        try_province = a.selectbox("Province", provinces, key="try_province")
        try_districts = sorted(df79.loc[df79["province"] == try_province, "district"].unique())
        try_district = b.selectbox("District", try_districts, key="try_district",
                                   index=try_districts.index("Jhapa") if "Jhapa" in try_districts else 0)
        age = a.slider("Age", 25, 90, 55)
        edu_choice = b.selectbox("Education", ["unknown"] + list(config.EDU_LABELS), index=5,
                                 format_func=lambda k: "Not given" if k == "unknown" else config.EDU_LABELS[k])
        n_candidates = a.number_input("Candidates in this seat", min_value=2, max_value=60, value=14)
        n_major_rivals = b.number_input("Congress / UML / Maoist rivals", min_value=0, max_value=5, value=1)
        has_experience = st.toggle("Nomination form lists political experience", value=True)

    record = {
        "party_group": party, "gender": gender, "province": try_province, "district": try_district,
        "age": int(age), "edu_level": None if edu_choice == "unknown" else int(edu_choice),
        "has_experience": int(has_experience), "n_candidates": int(n_candidates),
        "n_major_rivals": int(n_major_rivals),
    }
    result = predict.predict(record)[0]

    with right:
        p = result["win_probability"]
        st.metric("Win probability", f"{p:.0%}")
        if result["band"] == "swing seat":
            st.warning(f"**Swing seat.** {result['recommended_action']}")
        elif result["band"] == "likely win":
            st.success(f"**Likely win.** {result['recommended_action']}")
        else:
            st.info(f"**Out of reach.** {result['recommended_action']}")

        # One-at-a-time swap: put each input back to the most common 2079 value and see how far the
        # probability moves. Easy to explain, and it works the same for any model.
        typical = {}
        for col in config.RAW_INPUT_FEATURES:
            if col in config.CATEGORICAL_FEATURES:
                typical[col] = df79[col].mode()[0]
            else:
                typical[col] = float(df79[col].median())
        swapped = [{**record, col: typical[col]} for col in config.RAW_INPUT_FEATURES]
        swapped_p = model.predict_proba(to_frame(swapped))[:, 1]
        contrib = pd.DataFrame({
            "input": [INPUT_LABELS[c] for c in config.RAW_INPUT_FEATURES],
            "change": p - swapped_p,
        })
        contrib = contrib[contrib["change"].abs() >= 0.005].sort_values("change", ascending=False)
        contrib["direction"] = contrib["change"].map(lambda v: "raises chance" if v > 0 else "lowers chance")
        st.markdown("**What moves this prediction**")
        if contrib.empty:
            st.caption("No single input moves the probability by more than half a point.")
        else:
            chart = alt.Chart(contrib).mark_bar(cornerRadiusEnd=4, height=16).encode(
                x=alt.X("change:Q", title="Change in win probability (points)", axis=alt.Axis(format="+%")),
                y=alt.Y("input:N", sort=None, title=None),
                color=alt.Color("direction:N", scale=alt.Scale(domain=["raises chance", "lowers chance"],
                                                               range=[BLUE, ORANGE]),
                                legend=alt.Legend(title=None, orient="top")),
                tooltip=[alt.Tooltip("input:N", title="Input"), alt.Tooltip("change:Q", format="+.1%", title="Change")],
            ).properties(height=36 * len(contrib) + 40)
            st.altair_chart(chart, width="stretch")
        st.caption(
            f"Each bar compares this candidate with the same candidate after one input is reset to the most "
            f"common 2079 value (party: {GROUP_SHORT[typical['party_group']].lower()}, age "
            f"{typical['age']:.0f}, {typical['n_candidates']:.0f} candidates)."
        )

    with st.expander("Which inputs matter most overall? (permutation importance on the 42 test seats)"):
        importance = pd.read_csv(config.REPORTS_DIR / "permutation_importance.csv")
        importance["input"] = importance["feature"].map(INPUT_LABELS)
        chart = alt.Chart(importance).mark_bar(color=BLUE, cornerRadiusEnd=4, height=16).encode(
            x=alt.X("importance_mean:Q", title="Drop in test PR-AUC when the input is shuffled"),
            y=alt.Y("input:N", sort="-x", title=None),
            tooltip=[alt.Tooltip("input:N", title="Input"),
                     alt.Tooltip("importance_mean:Q", format=".3f", title="Mean drop"),
                     alt.Tooltip("importance_std:Q", format=".3f", title="Std")],
        ).properties(height=330)
        st.altair_chart(chart, width="stretch")
        st.caption("Party is by far the biggest driver. Education and age barely matter, and their small "
                   "negative or zero values are within noise.")

# ---------------- 2082 reality check ----------------
with tab_2082:
    df82 = seats_2082()
    metrics_82 = evaluate.all_metrics(df82, df82["p_win"].values, meta["threshold_likely_winner"])
    summary82 = seat_summary(df82)
    st.markdown(
        "The same saved model, trained only on 2079, scored on the **2082 (2026)** nomination lists. "
        "This is the closest thing to using it for real in the next election."
    )
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Top pick won (2079 test)", f"{meta['test_metrics']['top1_seat_acc']:.0%}")
    k2.metric("Top pick won (2082)", f"{metrics_82['top1_seat_acc']:.0%}",
              f"{(metrics_82['top1_seat_acc'] - meta['test_metrics']['top1_seat_acc']) * 100:+.0f} points")
    k3.metric("PR-AUC (2079 test)", f"{meta['test_metrics']['pr_auc']:.2f}")
    k4.metric("PR-AUC (2082)", f"{metrics_82['pr_auc']:.2f}",
              f"{metrics_82['pr_auc'] - meta['test_metrics']['pr_auc']:+.2f}")

    st.subheader("Seats by party: what the model expected and what happened")
    order = ["congress", "uml", "maoist", "unified_socialist", "rsp", "rpp", "madhesh", "other_party", "independent"]
    counts = pd.concat([
        df79[df79["won"] == 1]["party_group"].value_counts().rename("2079 actual"),
        summary82["party_group"].value_counts().rename("2082 model's favourites"),
        df82[df82["won"] == 1]["party_group"].value_counts().rename("2082 actual"),
    ], axis=1).reindex(order).fillna(0).astype(int)
    counts.index = [GROUP_SHORT[g] for g in counts.index]
    long = counts.reset_index(names="party").melt("party", var_name="series", value_name="seats")
    series_order = ["2079 actual", "2082 model's favourites", "2082 actual"]
    chart = alt.Chart(long).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("party:N", sort=[GROUP_SHORT[g] for g in order], title=None, axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("series:N", sort=series_order),
        y=alt.Y("seats:Q", title="Seats won (of 165)"),
        color=alt.Color("series:N", sort=series_order, scale=alt.Scale(domain=series_order,
                                                                       range=[GREY, BLUE, ORANGE]),
                        legend=alt.Legend(title=None, orient="top")),
        tooltip=["party:N", "series:N", "seats:Q"],
    ).properties(height=340)
    st.altair_chart(chart, width="stretch")
    with st.expander("Show as a table"):
        st.dataframe(counts, width="stretch")

    st.markdown(
        f"**Why it fails.** RSP went from 7 seats to {counts.loc['RSP', '2082 actual']}. The model learned from "
        "2079, when RSP was a new party that won only in a few city seats, so it gives RSP candidates low scores "
        "almost everywhere. The 2079 Congress-Maoist alliance also broke up, so the seat-level rival counts look "
        "nothing like the training data. No input on the nomination form can show a national wave like this."
    )

    st.subheader("Did the drift checks see it coming?")
    psi = pd.read_csv(config.REPORTS_DIR / "psi_2079_vs_2082.csv")
    psi["feature"] = psi["feature"].map(lambda f: INPUT_LABELS.get(f, "Predicted win probability"))
    psi["status"] = psi["status"].map({"shifted": "🔴 shifted (PSI > 0.25)", "watch": "🟡 watch (0.10 to 0.25)",
                                       "stable": "🟢 stable (< 0.10)"})
    st.dataframe(psi.rename(columns={"feature": "Input", "psi": "PSI", "status": "Status"}).round({"PSI": 3}),
                 hide_index=True, width="stretch")
    st.caption(
        "PSI compares each input's 2082 distribution with 2079. The rival counts moved a lot, which flags the "
        "alliance break-up on nomination day. Party mix stayed 'stable' because every big party still fielded "
        "candidates everywhere, so the input checks could not see the size of the RSP wave. See MONITORING.md."
    )

    with st.expander("Look up a 2082 seat"):
        d1, d2 = st.columns(2)
        prov82 = d1.selectbox("Province", provinces, key="p82")
        dist82 = d2.selectbox("District", sorted(df82.loc[df82["province"] == prov82, "district"].unique()), key="d82")
        for sid in sorted(df82.loc[df82["district"] == dist82, "seat_id"].unique(), key=lambda s: int(s.split("-")[1])):
            s82 = df82[df82["seat_id"] == sid].sort_values("p_win", ascending=False).head(5)
            st.markdown(f"**{dist82} {sid.split('-')[1]}**")
            st.dataframe(pd.DataFrame({
                "Candidate": s82["candidate_name"], "Party": s82["party_en"],
                "Win probability": s82["p_win"].round(2), "Result": s82["won"].map({1: "🏆 Won", 0: ""}),
            }), hide_index=True, width="stretch")
        st.caption("Top five candidates by model score in each seat.")

# ---------------- About ----------------
with tab_about:
    st.subheader("The decision")
    st.markdown(
        f"After nominations close, a party's central campaign office has a fixed number of star campaigners and "
        f"a fixed budget. It has to choose about **{config.CAMPAIGN_CAPACITY_SEATS} seats** to support. The useful "
        f"seats are the close ones, where its own candidate has roughly a {config.SWING_LOW:.0%} to "
        f"{config.SWING_HIGH:.0%} chance. Below that, extra help is probably wasted. Above that, the seat is "
        "already strong. The model gives each candidate a win probability so the office can build that list."
    )
    st.subheader("Baselines against the model")
    results = pd.read_csv(config.REPORTS_DIR / "results_table.csv")
    names = {
        "baseline_constant_nobody_wins": "Constant: nobody wins",
        "baseline_rule_A_big3_win": "Rule A: any Congress / UML / Maoist candidate wins",
        "baseline_rule_B_one_pick_per_seat": "Rule B: one pick per seat (NC > UML > Maoist)",
        "baseline_logreg_party_only": "Logistic regression, party only",
        "tuned_logistic_regression": "Logistic regression, tuned",
        "tuned_hist_gradient_boosting": "Gradient boosting, tuned",
        "tuned_random_forest": "Random forest, tuned",
        "FINAL_random_forest": "Final model: random forest",
    }
    results = results[results["run"].isin(names)]
    table = pd.DataFrame({
        "Approach": results["run"].map(names),
        "CV PR-AUC": results["cv_pr_auc_mean"].round(3),
        "CV top-1": results["cv_top1_mean"].round(2),
        "Test PR-AUC": results["test_pr_auc"].round(3),
        "Test top-1": results["test_top1_seat_acc"].round(2),
        "Flagged": results["test_n_flagged"].astype("Int64"),
        "Precision": results["test_precision"].round(2),
        "Recall": results["test_recall"].round(2),
    })
    # tuning-only rows have no test numbers, show a dash instead of None
    for col in table.columns[1:]:
        table[col] = table[col].map(lambda v: "–" if pd.isna(v) else f"{v:g}")
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption("CV is 5 grouped folds over the 123 training seats. Test is the 42 held-out seats, opened once. "
               "Top-1 is the share of seats where the highest-scoring candidate won. Rows without test numbers "
               "were tuning runs only.")
    st.subheader("Limitations")
    st.markdown(
        "* **One election of training data.** Party strength is learned from 2079 only. When the party system "
        "changes, as it did in 2082, the model is wrong in a confident way.\n"
        "* **Small test set.** 42 seats. The gain in top-1 over Rule B is real on PR-AUC but within noise on CV top-1.\n"
        "* **No polls or local results.** Only what is on the nomination form and who else is standing.\n"
        "* **Candidates are scored one at a time.** Probabilities inside a seat do not add to 100%.\n"
        "* **Use it only when the drift checks pass,** and treat the list as a first draft for people to argue over."
    )
    st.subheader("Data")
    st.markdown(
        "Election Commission Nepal, *House of Representatives FPTP election results 2079 and 2082*, "
        "result.election.gov.np, accessed 26 November 2026. Candidate names, party and constituency are public "
        "candidacy information. Family names and addresses from the raw files are not stored in this app or its "
        "repository. Names are shown for reading only and are never a model input."
    )
