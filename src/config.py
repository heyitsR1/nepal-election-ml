"""Paths, seeds, feature lists and the operating point. Everything else imports from here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RAW_2079 = RAW_DIR / "ecn_2079_fptp_candidates.json"
CLEAN_2079 = PROCESSED_DIR / "candidates_2079_clean.csv"

MODEL_PATH = MODELS_DIR / "model.joblib"
META_PATH = MODELS_DIR / "model.json"

MLFLOW_URI = f"sqlite:///{ROOT / 'mlflow.db'}"
EXPERIMENT_NAME = "nepal-fptp-win-probability"
REGISTERED_MODEL_NAME = "nepal-fptp-candidate-win"

SEED = 42
TEST_SHARE = 0.25  # share of constituencies held out for the one final test
CV_FOLDS = 5

# The campaign office can put star campaigners and extra money into about this many seats.
CAMPAIGN_CAPACITY_SEATS = 40
# A candidate is "in play" for their own party when their win probability is in this band (the charter's band).
SWING_LOW = 0.30
SWING_HIGH = 0.60
# A seat is a "swing seat" when its top two candidates are within this many points of each other.
# 0.08 was picked so that roughly CAMPAIGN_CAPACITY_SEATS of the 165 seats qualify (42 on held-out scores).
SWING_GAP = 0.08

TARGET = "won"
GROUP_COL = "seat_id"

# Columns written only after the count. Never used as features.
LEAKY_COLS = ["votes_received", "vote_share", "rank"]

CATEGORICAL_FEATURES = ["party_group", "gender", "province", "district"]
NUMERIC_FEATURES = ["age", "edu_level", "edu_missing", "has_experience", "n_candidates", "n_major_rivals"]
# party x province, turned into a win rate by a TargetEncoder that is fit on training rows only
TARGET_ENCODED_FEATURES = ["party_province"]
# What the API asks for. edu_missing and party_province are rebuilt inside the pipeline.
RAW_INPUT_FEATURES = CATEGORICAL_FEATURES + ["age", "edu_level", "has_experience", "n_candidates", "n_major_rivals"]

# The three "established" parties used by the rule baselines.
MAJOR_PARTIES = ["congress", "uml", "maoist"]

PARTY_LABELS = {
    "congress": "Nepali Congress",
    "uml": "CPN (UML)",
    "maoist": "CPN (Maoist Centre)",
    "unified_socialist": "CPN (Unified Socialist)",
    "rsp": "Rastriya Swatantra Party (RSP)",
    "rpp": "Rastriya Prajatantra Party (RPP)",
    "madhesh": "Madhesh-based parties (JSP, LSP, Janamat)",
    "other_party": "Other smaller party",
    "independent": "Independent",
}

GENDER_LABELS = {"male": "Male (पुरुष)", "female": "Female (महिला)", "other": "Other (अन्य)"}

PROVINCES = {
    1: "Koshi",
    2: "Madhesh",
    3: "Bagmati",
    4: "Gandaki",
    5: "Lumbini",
    6: "Karnali",
    7: "Sudurpashchim",
}

# ECN district codes (76 is not used by ECN). English names added by hand.
DISTRICTS = {
    1: "Taplejung", 2: "Panchthar", 3: "Ilam", 4: "Jhapa", 5: "Sankhuwasabha", 6: "Terhathum",
    7: "Bhojpur", 8: "Dhankuta", 9: "Morang", 10: "Sunsari", 11: "Solukhumbu", 12: "Khotang",
    13: "Okhaldhunga", 14: "Udayapur", 15: "Saptari", 16: "Siraha", 17: "Dolakha", 18: "Ramechhap",
    19: "Sindhuli", 20: "Dhanusha", 21: "Mahottari", 22: "Sarlahi", 23: "Rasuwa", 24: "Dhading",
    25: "Nuwakot", 26: "Kathmandu", 27: "Bhaktapur", 28: "Lalitpur", 29: "Kavrepalanchok",
    30: "Sindhupalchok", 31: "Makwanpur", 32: "Rautahat", 33: "Bara", 34: "Parsa", 35: "Chitwan",
    36: "Gorkha", 37: "Manang", 38: "Lamjung", 39: "Kaski", 40: "Tanahun", 41: "Syangja",
    42: "Gulmi", 43: "Palpa", 44: "Arghakhanchi", 45: "Nawalparasi East", 46: "Rupandehi",
    47: "Kapilvastu", 48: "Mustang", 49: "Myagdi", 50: "Baglung", 51: "Parbat", 52: "Rukum East",
    53: "Rolpa", 54: "Pyuthan", 55: "Salyan", 56: "Dang", 57: "Dolpa", 58: "Mugu", 59: "Jumla",
    60: "Kalikot", 61: "Humla", 62: "Jajarkot", 63: "Dailekh", 64: "Surkhet", 65: "Banke",
    66: "Bardiya", 67: "Bajura", 68: "Achham", 69: "Bajhang", 70: "Doti", 71: "Kailali",
    72: "Darchula", 73: "Baitadi", 74: "Dadeldhura", 75: "Kanchanpur", 77: "Nawalparasi West",
    78: "Rukum West",
}

EDU_LABELS = {
    1: "Literate / informal",
    2: "Under SLC (below grade 10)",
    3: "SLC / grade 10",
    4: "+2 / intermediate / proficiency",
    5: "Bachelor",
    6: "Master / M.Phil",
    7: "PhD",
}
