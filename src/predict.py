"""Load the saved pipeline once and turn inputs into a win probability plus a plain-words action.

    python -m src.predict      (prints a demo prediction)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib

from src import config
from src.features import to_frame

_model = None
_meta = None


def load():
    global _model, _meta
    if _model is None:
        _model = joblib.load(config.MODEL_PATH)
        _meta = json.loads(config.META_PATH.read_text())
    return _model, _meta


def recommend(p_win):
    """The campaign office's three actions, from the charter."""
    if p_win < config.SWING_LOW:
        return "out of reach", "Low chance even with extra help. Do not spend star campaigners here."
    if p_win <= config.SWING_HIGH:
        return "swing seat", "Close race. Put this seat on the list for star campaigners and extra money."
    return "likely win", "Already strong. Light support is enough, save the budget for swing seats."


def predict(records):
    """records: one dict or a list of dicts with the fields in config.RAW_INPUT_FEATURES."""
    model, meta = load()
    probs = model.predict_proba(to_frame(records))[:, 1]
    out = []
    for p in probs:
        band, action = recommend(float(p))
        out.append({
            "win_probability": round(float(p), 4),
            "likely_winner": bool(p >= meta["threshold_likely_winner"]),
            "band": band,
            "recommended_action": action,
            "model_version": meta["model_version"],
        })
    return out


EXAMPLE = {
    "party_group": "congress", "gender": "male", "province": "Koshi", "district": "Jhapa",
    "age": 55, "edu_level": 5, "has_experience": 1, "n_candidates": 14, "n_major_rivals": 1,
}

if __name__ == "__main__":
    print(predict(EXAMPLE))
