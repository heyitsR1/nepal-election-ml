"""Feature pipeline. The same code runs in training, in the notebooks and inside the API,
because the whole thing is saved inside models/model.joblib."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler, TargetEncoder

from src import config


def add_engineered_features(df):
    """Build columns that only need the candidate's own row. Seat-level counts
    (n_candidates, n_major_rivals) are built in data.clean because they need the whole seat."""
    df = df.copy()
    df["party_province"] = df["party_group"].astype(str) + "|" + df["province"].astype(str)
    df["edu_missing"] = df["edu_level"].isna().astype(int)
    return df


def build_preprocessor(numeric_features=None):
    numeric_features = numeric_features or config.NUMERIC_FEATURES
    one_hot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),  # edu_level is blank for ~13%, the flag keeps that signal
        ("scale", StandardScaler()),
    ])
    # "Party strength in province": the share of a party's candidates who won in that province.
    # TargetEncoder learns it from the training rows only, and inside fit it uses internal
    # cross-fitting so a row never sees its own label. That is the leakage guard for this feature.
    party_strength = TargetEncoder(target_type="binary", smooth="auto", cv=5, random_state=config.SEED)
    return ColumnTransformer([
        ("cat", one_hot, config.CATEGORICAL_FEATURES),
        ("num", numeric, numeric_features),
        ("party_strength", party_strength, config.TARGET_ENCODED_FEATURES),
    ])


def make_pipeline(model, numeric_features=None):
    return Pipeline([
        ("engineer", FunctionTransformer(add_engineered_features)),
        ("prep", build_preprocessor(numeric_features)),
        ("model", model),
    ])


def make_party_only_pipeline(model):
    """Baseline 'simple model': one-hot party group and nothing else."""
    prep = ColumnTransformer([("party", OneHotEncoder(handle_unknown="ignore"), ["party_group"])])
    return Pipeline([("prep", prep), ("model", model)])


def to_frame(records):
    """Turn API/UI input (a dict or list of dicts) into the DataFrame the pipeline expects."""
    if isinstance(records, dict):
        records = [records]
    df = pd.DataFrame(records)
    for col in config.RAW_INPUT_FEATURES:
        if col not in df.columns:
            df[col] = None
    df["edu_level"] = pd.to_numeric(df["edu_level"], errors="coerce")
    return df[config.RAW_INPUT_FEATURES]
