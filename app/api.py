"""FastAPI service. Loads models/model.joblib once at startup.

    uvicorn app.api:app --reload     then open http://127.0.0.1:8000/docs
"""
import sys
from pathlib import Path
from typing import Literal, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

from src import config, predict

PartyGroup = Literal["congress", "uml", "maoist", "unified_socialist", "rsp", "rpp", "madhesh", "other_party", "independent"]
Gender = Literal["male", "female", "other"]
Province = Literal["Koshi", "Madhesh", "Bagmati", "Gandaki", "Lumbini", "Karnali", "Sudurpashchim"]


class Candidate(BaseModel):
    party_group: PartyGroup = Field(description="Party group, see /options")
    gender: Gender
    province: Province
    district: str = Field(description="English district name, e.g. Jhapa")
    age: int = Field(ge=25, le=100, description="Candidates must be at least 25")
    edu_level: Optional[int] = Field(default=None, ge=1, le=7, description="1 literate ... 7 PhD, null if unknown")
    has_experience: int = Field(ge=0, le=1, description="1 if the nomination lists any experience")
    n_candidates: int = Field(ge=1, le=60, description="Number of candidates in this seat")
    n_major_rivals: int = Field(ge=0, le=5, description="Congress/UML/Maoist candidates in the seat other than this one")

    @field_validator("district")
    @classmethod
    def district_must_exist(cls, value):
        if value not in config.DISTRICTS.values():
            raise ValueError(f"unknown district '{value}', see /options for the 77 names")
        return value

    model_config = {"json_schema_extra": {"examples": [predict.EXAMPLE]}}


class Prediction(BaseModel):
    win_probability: float
    likely_winner: bool
    band: str
    recommended_action: str
    model_version: str


app = FastAPI(title="Nepal FPTP seat win-probability", version="1.0.0")
model, meta = predict.load()  # loaded once, not per request


@app.get("/health")
def health():
    return {"status": "ok", "model_version": meta["model_version"], "model_family": meta["model_family"],
            "mlflow_run_id": meta["mlflow_run_id"]}


@app.get("/options")
def options():
    return {"party_group": config.PARTY_LABELS, "gender": config.GENDER_LABELS,
            "province": list(config.PROVINCES.values()), "district": sorted(config.DISTRICTS.values()),
            "edu_level": config.EDU_LABELS}


@app.post("/predict", response_model=Prediction)
def predict_one(candidate: Candidate):
    return predict.predict(candidate.model_dump())[0]
