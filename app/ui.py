"""Streamlit app for the campaign office. Runs on its own (no FastAPI needed), so it can go on
Streamlit Community Cloud. It loads models/model.joblib through src/predict.py.

    streamlit run app/ui.py      then open http://localhost:8501
"""
import html
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import altair as alt
import pandas as pd
import streamlit as st

from src import config, data, evaluate, predict
from src.features import to_frame

st.set_page_config(page_title="Which seats are worth fighting for? Nepal FPTP 2079", layout="wide")

ACCENT, MUTED = "#1f4e8c", "#a3abb6"

# English names for the parties that matter. Anything else falls back to its group label.
PARTY_EN = {
    "नेपाली काँग्रेस": "Nepali Congress",
    "नेपाली कांग्रेस": "Nepali Congress",
    "नेपाल कम्युनिष्ट पार्टी (एमाले)": "CPN (UML)",
    "नेपाल कम्युनिष्ट पार्टी (माओवादी केन्द्र)(एकल चुनाव चिन्ह)": "CPN (Maoist Centre)",
    "नेपाल कम्युनिस्ट पार्टी (माओवादी)": "CPN (Maoist, Biplav)",
    "नेपाल कम्युनिष्ट पार्टी (एकिकृत समाजबादी)": "CPN (Unified Socialist)",
    "राष्ट्रिय स्वतन्त्र पार्टी": "Rastriya Swatantra Party",
    "राष्ट्रिय प्रजातन्त्र पार्टी": "Rastriya Prajatantra Party",
    "राष्ट्रिय प्रजातन्त्र पार्टी नेपाल": "RPP Nepal",
    "जनता समाजवादी पार्टी, नेपाल": "Janata Samajbadi Party",
    "लोकतान्त्रिक समाजवादी पार्टी, नेपाल": "Loktantrik Samajbadi Party",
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
    "congress": "Congress", "uml": "UML", "maoist": "Maoist Centre", "unified_socialist": "Unified Socialist",
    "rsp": "RSP", "rpp": "RPP", "madhesh": "Madhesh parties", "other_party": "Other party",
    "independent": "Independent",
}
INPUT_LABELS = {
    "party_group": "Party", "gender": "Gender", "province": "Province", "district": "District", "age": "Age",
    "edu_level": "Education", "has_experience": "Lists experience", "n_candidates": "Candidates in seat",
    "n_major_rivals": "Big-3 rivals in seat",
}
GENDER_PLAIN = {"male": "Male", "female": "Female", "other": "Other"}

CSS = """
<style>
@import url("https://fonts.googleapis.com/css2?family=Noto+Sans+Devanagari:wght@400;500;600&display=swap");
/* Type scale: 14 small labels / 15 body and tables / 17 lead and key values / 20 section and seat titles /
   28 metric numbers / 40 headline. Grey (--ink-2, 7:1 on white) only for secondary info. */
:root {
  --accent: #1f4e8c; --accent-soft: #edf2f9; --ink: #1b1f27; --ink-2: #4a5361; --ink-3: #6b7482;
  --line: #e2e5ea; --line-faint: #eef0f3; --well: #f7f8fa;
}
html { -webkit-tap-highlight-color: transparent; -webkit-text-size-adjust: 100%; }
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"], #MainMenu, footer, .stDeployButton { display: none !important; }
.block-container, [data-testid="stMainBlockContainer"] { max-width: 1200px; padding: 2.5rem 2rem 4rem; }
[data-testid="stMarkdownContainer"] p { line-height: 1.55; text-wrap: pretty; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { font-size: 14px !important; color: var(--ink-2) !important; }
.name, .fact .s, table.tbl { font-family: Inter, "Noto Sans Devanagari", sans-serif; }

.app-head { margin-bottom: 28px; }
.app-head .title { font-size: 40px; line-height: 1.15; font-weight: 650; color: var(--ink); letter-spacing: -0.022em;
  text-wrap: balance; }
.app-head .sub { font-size: 17px; color: var(--ink); opacity: .86; margin-top: 10px; max-width: 60ch; line-height: 1.5;
  text-wrap: pretty; }

.kpis { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin-bottom: 12px; }
.kpi { border: 1px solid var(--line); border-radius: 10px; padding: 16px 18px; background: #fff; }
.kpi .label { font-size: 15px; color: var(--ink); font-weight: 500; line-height: 1.3; }
.kpi .value { font-size: 28px; line-height: 1.15; font-weight: 650; color: var(--ink); margin-top: 8px;
  letter-spacing: -0.015em; font-variant-numeric: tabular-nums; }
.kpi .value small { font-size: 15px; color: var(--ink-2); font-weight: 500; letter-spacing: 0; }
.kpi .note { font-size: 14px; color: var(--ink-2); margin-top: 6px; line-height: 1.4; font-variant-numeric: tabular-nums;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.kpi.lead .value { color: var(--accent); }

div[data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid var(--line); }
button[data-baseweb="tab"] { padding: 10px 14px; user-select: none; touch-action: manipulation; }
button[data-baseweb="tab"] p { font-size: 15px !important; font-weight: 500; }
div[data-baseweb="tab-highlight"] { height: 2px; }
div[data-baseweb="tab-border"] { display: none; }
[data-testid="stTabs"] [data-baseweb="tab-panel"] { padding-top: 24px; }

.section-title { font-size: 20px; line-height: 1.25; font-weight: 600; color: var(--ink); margin: 4px 0 12px;
  letter-spacing: -0.01em; text-wrap: balance; }
.section-note { font-size: 15px; color: var(--ink-2); margin: -6px 0 14px; line-height: 1.5; max-width: 90ch;
  text-wrap: pretty; }
.body { font-size: 15px; color: var(--ink); line-height: 1.55; text-wrap: pretty; }

.seat-card { border: 1px solid var(--line); border-radius: 12px; padding: 20px 22px; margin: 4px 0 20px; }
.seat-top { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; flex-wrap: wrap; }
.seat-name { font-size: 20px; line-height: 1.25; font-weight: 650; color: var(--ink); letter-spacing: -0.01em; }
.seat-meta { font-size: 15px; color: var(--ink-2); margin-top: 4px; }
.facts { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 16px; margin-top: 18px;
  padding-top: 16px; border-top: 1px solid var(--line-faint); }
.fact .k { font-size: 14px; color: var(--ink-2); font-weight: 500; }
.fact .v { font-size: 17px; color: var(--ink); font-weight: 600; margin-top: 4px; line-height: 1.3;
  font-variant-numeric: tabular-nums; }
.fact .s { font-size: 15px; color: var(--ink-2); margin-top: 2px; line-height: 1.6; }

.pill { display: inline-block; font-size: 14px; font-weight: 600; padding: 4px 11px; border-radius: 999px;
  white-space: nowrap; line-height: 1.35; }
.pill.accent { background: var(--accent-soft); color: var(--accent); }
.pill.plain { background: var(--well); color: var(--ink-2); border: 1px solid var(--line); }

.tbl-wrap { overflow-x: auto; -webkit-overflow-scrolling: touch; }
table.tbl { width: 100%; border-collapse: collapse; font-size: 15px; color: var(--ink); line-height: 1.5; }
table.tbl th { font-size: 14px; font-weight: 500; color: var(--ink-2); text-align: left; padding: 8px 12px;
  border-bottom: 1px solid var(--line); white-space: nowrap; }
table.tbl td { padding: 10px 12px; border-bottom: 1px solid var(--line-faint); vertical-align: middle; }
table.tbl tr:last-child td { border-bottom: none; }
table.tbl .num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
table.tbl th.num { text-align: right; font-variant-numeric: normal; }
table.tbl .dim { color: var(--ink-2); }
table.tbl .name { font-weight: 500; }
table.tbl tr.winner td { background: #fafbfd; }
table.tbl tr.hl td { background: var(--accent-soft); font-weight: 600; }
.prob { display: flex; align-items: center; justify-content: flex-end; gap: 10px; }
.prob .track { width: 110px; height: 6px; border-radius: 3px; background: var(--line-faint); overflow: hidden; flex: none; }
.prob .fill { height: 100%; background: var(--accent); border-radius: 3px; }
.prob .fill.low { background: var(--ink-3); opacity: 0.45; }
.prob .val { width: 40px; text-align: right; }
.won { display: inline-flex; align-items: center; gap: 6px; font-size: 14px; font-weight: 600; color: var(--accent); }
.won::before { content: ""; width: 7px; height: 7px; border-radius: 50%; background: var(--accent); }

.result-card { border: 1px solid var(--line); border-radius: 12px; padding: 20px 22px; }
.result-card .label { font-size: 15px; color: var(--ink); font-weight: 500; }
.result-card .big { font-size: 40px; font-weight: 650; color: var(--ink); line-height: 1.15; margin: 6px 0 12px;
  letter-spacing: -0.02em; font-variant-numeric: tabular-nums; }
.result-card .action { font-size: 15px; color: var(--ink); margin-top: 14px; line-height: 1.55; text-wrap: pretty; }
.band-scale { position: relative; height: 8px; border-radius: 4px; background: var(--line-faint); margin: 18px 0 8px; }
.band-scale .zone { position: absolute; top: 0; bottom: 0; background: var(--accent-soft); }
.band-scale .mark { position: absolute; top: -4px; width: 3px; height: 16px; border-radius: 2px; background: var(--accent); }
.band-labels { position: relative; display: flex; justify-content: space-between; font-size: 14px; color: var(--ink-2);
  font-variant-numeric: tabular-nums; }
.band-labels .mid { position: absolute; transform: translateX(-50%); white-space: nowrap; }

.limits { margin: 0; padding-left: 18px; color: var(--ink); font-size: 15px; line-height: 1.55; }
.limits li { margin-bottom: 6px; text-wrap: pretty; }
.foot { font-size: 14px; color: var(--ink-2); margin-top: 32px; padding-top: 14px; border-top: 1px solid var(--line-faint);
  line-height: 1.5; text-wrap: pretty; }
[data-testid="stExpander"] details { border-radius: 10px; }
[data-testid="stExpander"] summary p { font-size: 15px; font-weight: 500; }
[data-testid="stWidgetLabel"] p { font-size: 14px !important; font-weight: 500; color: var(--ink); }

@media (max-width: 900px) {
  .kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 640px) {
  .block-container, [data-testid="stMainBlockContainer"] { padding: 1.5rem 1rem 3rem; }
  .app-head .title { font-size: 28px; line-height: 1.15; }
  .app-head .sub { font-size: 16px; }
  .facts { grid-template-columns: 1fr; gap: 12px; }
  .hide-sm { display: none; }
  .prob .track { display: none; }
  table.tbl.wide { min-width: 560px; }
  table.tbl { font-size: 14px; }
  table.tbl td, table.tbl th { padding: 9px 5px; }
  table.tbl th { font-size: 13px; }
  .kpi { padding: 13px 14px; }
  .kpi .label { font-size: 14px; }
  .kpi .value { font-size: 24px; }
  .kpi .note { white-space: normal; }
  .seat-card { padding: 16px; }
}
</style>
"""


def esc(text):
    return html.escape(str(text))


def party_english(row):
    return PARTY_EN.get(row["party_name"], GROUP_SHORT[row["party_group"]])


def edu_text(level):
    return "Not given" if pd.isna(level) else config.EDU_LABELS[int(level)]


def pct(p):
    return f"{p:.0%}"


def seat_label(seat_id, district):
    return f"{district} {seat_id.split('-')[1]}"


def prob_cell(p):
    low = " low" if p < config.SWING_LOW else ""
    return (f'<div class="prob"><div class="track"><div class="fill{low}" style="width:{p * 100:.1f}%"></div></div>'
            f'<span class="val">{pct(p)}</span></div>')


def table_html(headers, rows, row_classes=None, wide=False):
    """headers: list of (label, css class). rows: list of lists of html strings, same length as headers."""
    head = "".join(f'<th class="{cls}">{esc(label)}</th>' for label, cls in headers)
    body = []
    for i, row in enumerate(rows):
        row_cls = row_classes[i] if row_classes else ""
        cells, j = [], 0
        for cell in row:
            # a cell can be (html, span) to run across several columns
            text, span = cell if isinstance(cell, tuple) else (cell, 1)
            cls = headers[j][1] if span == 1 else "dim"
            cells.append(f'<td class="{cls}" colspan="{span}">{text}</td>')
            j += span
        cells = "".join(cells)
        body.append(f'<tr class="{row_cls}">{cells}</tr>')
    return f'<div class="tbl-wrap"><table class="tbl{' wide' if wide else ''}"><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


@st.cache_resource
def get_model():
    return predict.load()


@st.cache_data
def seats_2079():
    """2079 candidates with held-out win probabilities: out-of-fold for the 123 training seats and the
    final model for the 42 test seats. So no seat is scored by a model that saw its result."""
    df = data.load_clean()
    train, test = data.split_by_seat(df)
    df = pd.concat([train.assign(split="train"), test.assign(split="test")], ignore_index=True)
    heldout = pd.read_csv(config.REPORTS_DIR / "heldout_predictions_2079.csv")
    # heldout was written in the same train-then-test order by train.py, this checks it lines up
    assert (heldout["seat_id"].values == df["seat_id"].values).all()
    assert (heldout["votes_received"].values == df["votes_received"].values).all()
    df["p_win"] = heldout["p_win"].values
    df["party_en"] = df.apply(party_english, axis=1)
    return df


@st.cache_data
def seat_summary(df):
    seats = evaluate.seat_table(df, df["p_win"].values)
    info = df.groupby("seat_id").agg(district=("district", "first"), province=("province", "first"),
                                     n=("seat_id", "size"), split=("split", "first"))
    winners = df[df["won"] == 1].set_index("seat_id")["party_group"].rename("winner_party")
    return seats.join(info, on="seat_id").join(winners, on="seat_id")


@st.cache_data
def results_table():
    return pd.read_csv(config.REPORTS_DIR / "results_table.csv").set_index("run")


model, meta = get_model()
df79 = seats_2079()
summary = seat_summary(df79)
results = results_table()
test = meta["test_metrics"]
rule_b = results.loc["baseline_rule_B_one_pick_per_seat"]
rule_a = results.loc["baseline_rule_A_big3_win"]
swing = summary[summary["swing"]]
gap_points = round(config.SWING_GAP * 100)
provinces = list(config.PROVINCES.values())

st.html(CSS)
st.html(f"""
<div class="app-head">
  <div class="title">Which seats are worth fighting for?</div>
  <div class="sub">A win probability for every candidate in Nepal's 2079 (2022) election, so a campaign office
  can see which of the 165 seats are close enough to fight for.</div>
</div>
<div class="kpis">
  <div class="kpi lead"><div class="label">Seats called correctly</div><div class="value">{pct(test['top1_seat_acc'])}</div>
    <div class="note">Party rule: {pct(rule_b['test_top1_seat_acc'])}</div></div>
  <div class="kpi"><div class="label">PR-AUC</div><div class="value">{test['pr_auc']:.2f}</div>
    <div class="note">Party rule: {rule_a['test_pr_auc']:.2f}</div></div>
  <div class="kpi"><div class="label">Likely winners flagged</div><div class="value">{int(test['n_flagged'])}</div>
    <div class="note">{pct(test['precision'])} of them won</div></div>
  <div class="kpi"><div class="label">Swing seats</div><div class="value">{len(swing)} <small>of 165</small></div>
    <div class="note">Top two within {gap_points} points</div></div>
</div>
""")

tab_seats, tab_try, tab_how = st.tabs(["Seat explorer", "Try a candidate", "How the model works"])

# ---------------- Seat explorer ----------------
with tab_seats:
    c1, c2, c3 = st.columns(3)
    province = c1.selectbox("Province", provinces, index=provinces.index("Bagmati"))
    districts = sorted(df79.loc[df79["province"] == province, "district"].unique())
    district = c2.selectbox("District", districts, index=districts.index("Kathmandu") if "Kathmandu" in districts else 0)
    seat_ids = sorted(df79.loc[df79["district"] == district, "seat_id"].unique(), key=lambda s: int(s.split("-")[1]))
    seat_id = c3.selectbox("Constituency", seat_ids, format_func=lambda s: seat_label(s, district))

    seat = df79[df79["seat_id"] == seat_id].sort_values("p_win", ascending=False).reset_index(drop=True)
    info = summary.set_index("seat_id").loc[seat_id]
    fav, runner = seat.iloc[0], seat.iloc[1]
    winner = seat[seat["won"] == 1].iloc[0]
    lead = round(info["gap"] * 100)
    if info["swing"]:
        pill = f'<span class="pill accent">Swing seat, top two {lead} points apart</span>'
    else:
        pill = f'<span class="pill plain">Clear favourite, {lead}-point lead</span>'
    split_text = "Held-out test seat" if info["split"] == "test" else "Training seat, scored out-of-fold"
    called = "Favourite won" if fav["won"] == 1 else f"Favourite lost. The winner was rated {pct(winner['p_win'])}"

    st.html(f"""
<div class="seat-card">
  <div class="seat-top">
    <div><div class="seat-name">{esc(seat_label(seat_id, district))}</div>
      <div class="seat-meta">{esc(province)} &middot; {len(seat)} candidates &middot; {split_text}</div></div>
    {pill}
  </div>
  <div class="facts">
    <div class="fact"><div class="k">Model's favourite</div><div class="v">{esc(fav['party_en'])}, {pct(fav['p_win'])}</div>
      <div class="s">{esc(fav['candidate_name'])}</div></div>
    <div class="fact"><div class="k">Runner-up</div><div class="v">{esc(runner['party_en'])}, {pct(runner['p_win'])}</div>
      <div class="s">{esc(runner['candidate_name'])}</div></div>
    <div class="fact"><div class="k">Actual result</div><div class="v">{esc(winner['party_en'])} won</div>
      <div class="s">{called}</div></div>
  </div>
</div>
""")

    show_all = False
    if len(seat) > 10:
        show_all = st.session_state.get(f"all_{seat_id}", False)
    shown = seat if show_all else seat.head(10)
    rows, classes = [], []
    for i, r in shown.iterrows():
        rows.append([
            f'<span class="dim">{i + 1}</span>',
            f'<span class="name">{esc(r["candidate_name"])}</span>',
            esc(r["party_en"]),
            "" if pd.isna(r["age"]) else f"{int(r['age'])}",
            f'<span class="dim">{esc(edu_text(r["edu_level"]))}</span>',
            prob_cell(r["p_win"]),
            '<span class="won">Won</span>' if r["won"] == 1 else "",
        ])
        classes.append("winner" if r["won"] == 1 else "")
    st.html(table_html([("#", "num"), ("Candidate", ""), ("Party", ""), ("Age", "num hide-sm"),
                        ("Education", "hide-sm"), ("Win probability", "num"), ("Result", "")], rows, classes))
    if len(seat) > 10:
        st.toggle(f"Show all {len(seat)} candidates", key=f"all_{seat_id}")
    st.caption("Scored by a model that never saw this seat's result. Each candidate is scored on their own, "
               "so a seat need not add up to 100%.")

    with st.expander(f"All {len(swing)} swing seats"):
        st.markdown(
            f"A seat counts as a swing seat when the model's top two candidates are within {gap_points} points "
            f"of each other. That rule picks {len(swing)} of the 165 seats, close to the "
            f"{config.CAMPAIGN_CAPACITY_SEATS} an office can support. In these seats the favourite won only "
            f"{pct(swing['favourite_won'].mean())}, while one of the top two won "
            f"{pct((swing['favourite_won'] + swing['runner_up_won']).mean())}."
        )
        ordered = swing.sort_values("gap")
        rows = [[
            f'<span class="name">{esc(seat_label(s.seat_id, s.district))}</span>',
            f'<span class="dim">{esc(s.province)}</span>',
            f"{esc(GROUP_SHORT[s.favourite_party])} {pct(s.p_favourite)}",
            f"{esc(GROUP_SHORT[s.runner_up_party])} {pct(s.p_runner_up)}",
            f"{s.gap * 100:.1f}",
            esc(GROUP_SHORT[s.winner_party]),
        ] for s in ordered.itertuples()]
        st.html(table_html([("Seat", ""), ("Province", "hide-sm"), ("Favourite", ""), ("Runner-up", ""),
                            ("Gap (points)", "num"), ("Winner", "")], rows))

# ---------------- Try a candidate ----------------
with tab_try:
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        st.html('<div class="section-title">Candidate details</div>')
        with st.container(border=True):
            a, b = st.columns(2)
            party = a.selectbox("Party", list(config.PARTY_LABELS), format_func=lambda k: config.PARTY_LABELS[k])
            gender = b.selectbox("Gender", list(GENDER_PLAIN), format_func=lambda k: GENDER_PLAIN[k])
            a, b = st.columns(2)
            try_province = a.selectbox("Province", provinces, key="try_province")
            try_districts = sorted(df79.loc[df79["province"] == try_province, "district"].unique())
            try_district = b.selectbox("District", try_districts, key="try_district",
                                       index=try_districts.index("Jhapa") if "Jhapa" in try_districts else 0)
            a, b = st.columns(2)
            age = a.number_input("Age", min_value=25, max_value=90, value=55)
            edu_choice = b.selectbox("Education", ["unknown"] + list(config.EDU_LABELS), index=5,
                                     format_func=lambda k: "Not given" if k == "unknown" else config.EDU_LABELS[k])
            a, b = st.columns(2)
            n_candidates = a.number_input("Candidates in this seat", min_value=2, max_value=60, value=14)
            n_major_rivals = b.number_input("Congress, UML or Maoist rivals", min_value=0, max_value=5, value=1)
            has_experience = st.toggle("Nomination form lists political experience", value=True)

    record = {
        "party_group": party, "gender": gender, "province": try_province, "district": try_district,
        "age": int(age), "edu_level": None if edu_choice == "unknown" else int(edu_choice),
        "has_experience": int(has_experience), "n_candidates": int(n_candidates),
        "n_major_rivals": int(n_major_rivals),
    }
    result = predict.predict(record)[0]
    p = result["win_probability"]
    band_names = {"close race": "Close race", "likely win": "Likely win", "out of reach": "Out of reach"}
    pill_cls = "accent" if result["band"] == "close race" else "plain"

    # One-at-a-time swap: reset each input to the most common 2079 value and see how far the
    # probability moves. Easy to explain, and it works the same for any model.
    typical = {col: (df79[col].mode()[0] if col in config.CATEGORICAL_FEATURES else float(df79[col].median()))
               for col in config.RAW_INPUT_FEATURES}
    swapped = [{**record, col: typical[col]} for col in config.RAW_INPUT_FEATURES]
    swapped_p = model.predict_proba(to_frame(swapped))[:, 1]
    contrib = pd.DataFrame({"input": [INPUT_LABELS[c] for c in config.RAW_INPUT_FEATURES], "change": p - swapped_p})
    contrib = contrib[contrib["change"].abs() >= 0.005].sort_values("change", ascending=False)
    contrib["direction"] = contrib["change"].map(lambda v: "Raises chance" if v > 0 else "Lowers chance")

    with right:
        st.html(f"""
<div class="section-title">Prediction</div>
<div class="result-card">
  <div class="label">Win probability</div>
  <div class="big">{pct(p)}</div>
  <span class="pill {pill_cls}">{band_names[result['band']]}</span>
  <div class="band-scale">
    <div class="zone" style="left:{config.SWING_LOW * 100}%;width:{(config.SWING_HIGH - config.SWING_LOW) * 100}%"></div>
    <div class="mark" style="left:calc({min(p, 0.995) * 100:.1f}% - 1px)"></div>
  </div>
  <div class="band-labels"><span>0%</span><span class="mid" style="left:{(config.SWING_LOW + config.SWING_HIGH) * 50}%">Close race {config.SWING_LOW:.0%}–{config.SWING_HIGH:.0%}</span><span>100%</span></div>
  <div class="action">{esc(result['recommended_action'].split('. ', 1)[1] if result['band'] == 'close race' else result['recommended_action'])}</div>
</div>
""")
        st.html('<div class="section-title" style="margin-top:22px">What moves this prediction</div>'
                '<div class="section-note">Change when one input is reset to the typical 2079 value.</div>')
        if contrib.empty:
            st.caption("No single input moves the probability by more than half a point.")
        else:
            chart = alt.Chart(contrib).mark_bar(cornerRadiusEnd=3, height=16).encode(
                x=alt.X("change:Q", title=None, axis=alt.Axis(format="+.0%", tickCount=5)),
                y=alt.Y("input:N", sort=None, title=None, axis=alt.Axis(labelLimit=240, labelPadding=10)),
                color=alt.Color("direction:N", scale=alt.Scale(domain=["Raises chance", "Lowers chance"],
                                                               range=[ACCENT, MUTED]),
                                legend=None),
                tooltip=[alt.Tooltip("input:N", title="Input"), alt.Tooltip("change:Q", format="+.1%", title="Change")],
            ).properties(height=36 * len(contrib) + 40).configure_view(stroke=None).configure_axis(
                grid=False, domainColor="#e2e5ea", labelColor="#4a5361", labelFontSize=14, labelFont="Inter", tickColor="#e2e5ea",
            ).configure_legend(labelColor="#4a5361", labelFontSize=14)
            st.altair_chart(chart, width="stretch")

# ---------------- How the model works ----------------
with tab_how:
    st.html('<div class="section-title">Baselines against the model</div>'
            '<div class="section-note">CV: 5 grouped folds over 123 seats. Test: 42 held-out seats, opened once. '
            'Top-1: seats where the top-scored candidate won.</div>')
    names = [
        ("baseline_constant_nobody_wins", "Constant: nobody wins"),
        ("baseline_rule_A_big3_win", "Rule A: any Congress, UML or Maoist candidate wins"),
        ("baseline_rule_B_one_pick_per_seat", "Rule B: one pick per seat (Congress, then UML, then Maoist)"),
        ("baseline_logreg_party_only", "Logistic regression, party only"),
        ("tuned_logistic_regression", "Logistic regression, tuned"),
        ("tuned_hist_gradient_boosting", "Gradient boosting, tuned"),
        ("FINAL_random_forest", "Random forest, tuned (final model)"),
    ]

    def fmt(value, style):
        if pd.isna(value):
            return '<span class="dim">not tested</span>'
        return {"auc": f"{value:.3f}", "pct": pct(value), "int": f"{int(value)}"}[style]

    rows, classes = [], []
    for run, label in names:
        r = results.loc[run]
        if pd.isna(r["test_pr_auc"]):
            rows.append([esc(label), fmt(r["cv_pr_auc_mean"], "auc"), fmt(r["cv_top1_mean"], "pct"),
                         ("Tuning run only, not scored on the test seats", 5)])
            classes.append("")
            continue
        rows.append([esc(label), fmt(r["cv_pr_auc_mean"], "auc"), fmt(r["cv_top1_mean"], "pct"),
                     fmt(r["test_pr_auc"], "auc"), fmt(r["test_top1_seat_acc"], "pct"),
                     fmt(r["test_n_flagged"], "int"),
                     fmt(r["test_precision"], "pct") if r["test_n_flagged"] else '<span class="dim">none flagged</span>',
                     fmt(r["test_recall"], "pct")])
        classes.append("hl" if run.startswith("FINAL") else "")
    st.html(table_html([("Approach", ""), ("CV PR-AUC", "num"), ("CV top-1", "num"), ("Test PR-AUC", "num"),
                        ("Test top-1", "num"), ("Flagged", "num hide-sm"), ("Precision", "num hide-sm"),
                        ("Recall", "num hide-sm")], rows, classes, wide=True))

    st.write("")
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        st.html('<div class="section-title">What the model relies on</div>'
                '<div class="section-note">Drop in test PR-AUC when one input is shuffled. Party does most of the work.</div>')
        importance = pd.read_csv(config.REPORTS_DIR / "permutation_importance.csv")
        importance["input"] = importance["feature"].map(INPUT_LABELS)
        importance["shown"] = importance["importance_mean"].clip(lower=0)
        chart = alt.Chart(importance).mark_bar(color=ACCENT, cornerRadiusEnd=3, height=14).encode(
            x=alt.X("shown:Q", title=None, axis=alt.Axis(format=".2f", tickCount=5)),
            y=alt.Y("input:N", sort="-x", title=None, axis=alt.Axis(labelLimit=240, labelPadding=10)),
            tooltip=[alt.Tooltip("input:N", title="Input"),
                     alt.Tooltip("importance_mean:Q", format=".3f", title="Mean drop"),
                     alt.Tooltip("importance_std:Q", format=".3f", title="Std")],
        ).properties(height=320).configure_view(stroke=None).configure_axis(
            grid=False, domainColor="#e2e5ea", labelColor="#4a5361", labelFontSize=14, labelFont="Inter", tickColor="#e2e5ea")
        st.altair_chart(chart, width="stretch")
    with right:
        st.html(f"""
<div class="section-title">How swing seats are picked</div>
<div class="body">A seat is a swing seat when the model's top two candidates are
within {gap_points} points of each other. That gives {len(swing)} of 165 seats, about the
{config.CAMPAIGN_CAPACITY_SEATS} an office can support.</div>
<div class="section-title" style="margin-top:28px">Limitations</div>
<ul class="limits">
  <li>One election of training data, so the model can only repeat 2079's party strengths. It has not been tested on later elections.</li>
  <li>The test set is 42 seats. On CV the model only ties Rule B at picking each seat's winner.</li>
  <li>Women candidates get much weaker predictions (PR-AUC 0.25 against 0.61 for men).</li>
  <li>No polls or local results. Only the nomination form and who else is standing.</li>
</ul>
<div class="section-title" style="margin-top:28px">Monitoring</div>
<div class="body">Before the next election, compare the new nomination list with the
training seats using PSI. See MONITORING.md in the repository.</div>
""")

    st.html(f"""<div class="foot">Data: Election Commission Nepal, House of Representatives first-past-the-post results 2079 (2022),
result.election.gov.np, accessed 26 November 2026. Candidate names are public candidacy information and are never a
model input. Model {esc(meta['model_version'])} ({esc(meta['model_family'].replace('_', ' '))}), MLflow run
{esc(meta['mlflow_run_id'][:8])}.</div>""")
