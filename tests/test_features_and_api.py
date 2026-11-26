import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.api import app
from src import config, data, evaluate, features
from src.predict import EXAMPLE

client = TestClient(app)


def test_party_names_with_trailing_spaces_and_both_uml_spellings():
    assert data.map_party("नेपाली काँग्रेस") == "congress"
    assert data.map_party("जनता समाजवादी पार्टी, नेपाल ") == "madhesh"
    assert data.map_party("नेपाल कम्युनिष्ट पार्टी (एमाले)") == "uml"
    assert data.map_party("नेपाल कम्युनिष्ट पार्टी (एकीकृत मार्क्सवादी लेनिनवादी)") == "uml"
    assert data.map_party("स्वतन्त्र") == "independent"


def test_education_ladder_handles_messy_spellings():
    assert data.map_education("S.L.C.") == 3
    assert data.map_education("एस.एल.सी.") == 3
    assert data.map_education("UNDER SLC") == 2
    assert data.map_education("10+2") == 4
    assert data.map_education("स्‍नातक") == 5  # has a zero-width joiner inside
    assert data.map_education("स्नातकोत्तर") == 6
    assert data.map_education("साधारण लेखपढ") == 1
    assert data.map_education("Education N/A") is None
    assert data.map_education("") is None


@pytest.mark.skipif(not config.RAW_2079.exists(), reason="raw ECN file not downloaded (python scripts/download_data.py)")
def test_cleaning_raw_file_matches_processed():
    df = data.clean(data.load_raw())
    assert len(df) == 2411 and df["seat_id"].nunique() == 165 and df["won"].sum() == 165
    assert df["age"].between(25, 100).all()
    assert "candidate_name" in df and not any(c in df for c in ["FATHER_NAME", "SPOUCE_NAME", "ADDRESS"])


def test_swing_seats_use_the_top_two_gap():
    df = pd.DataFrame({"seat_id": ["a", "a", "a", "b", "b"], "party_group": ["congress", "uml", "rsp", "uml", "rpp"],
                       "won": [0, 1, 0, 1, 0]})
    seats = evaluate.seat_table(df, [0.40, 0.35, 0.10, 0.70, 0.20]).set_index("seat_id")
    assert seats.loc["a", "swing"] and not seats.loc["b", "swing"]
    assert seats.loc["a", "gap"] == pytest.approx(0.05)


def test_engineered_features():
    out = features.add_engineered_features(pd.DataFrame([{**EXAMPLE, "edu_level": None}]))
    assert out.loc[0, "party_province"] == "congress|Koshi"
    assert out.loc[0, "edu_missing"] == 1


def test_top1_does_not_reward_ties_by_row_order():
    df = pd.DataFrame({"seat_id": ["a", "a"], "won": [1, 0]})
    assert evaluate.top1_seat_accuracy(df, [0.0, 0.0]) == 0.5


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_valid():
    response = client.post("/predict", json=EXAMPLE)
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["win_probability"] <= 1
    assert body["band"] in {"out of reach", "close race", "likely win"}


def test_predict_rejects_bad_input():
    assert client.post("/predict", json={**EXAMPLE, "age": 12}).status_code == 422
    assert client.post("/predict", json={**EXAMPLE, "party_group": "whigs"}).status_code == 422
    assert client.post("/predict", json={**EXAMPLE, "district": "Atlantis"}).status_code == 422
