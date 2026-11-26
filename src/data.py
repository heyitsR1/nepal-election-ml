"""Loading, cleaning and splitting the ECN candidate files.

Run `python -m src.data` to rebuild data/processed/ from data/raw/.
"""
import hashlib
import json
import re

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src import config


def file_md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def load_raw(year):
    path = config.RAW_2079 if str(year) == "2079" else config.RAW_2082
    with open(path, encoding="utf-8") as f:
        return pd.DataFrame(json.load(f))


# ---------- party ----------

def map_party(name):
    """Collapse ~60 party names into a few groups. Names are matched after stripping spaces."""
    name = (name or "").strip()
    if name == "स्वतन्त्र":
        return "independent"
    if name in ("नेपाली काँग्रेस", "नेपाली कांग्रेस"):
        return "congress"
    if "एमाले" in name or "एकीकृत मार्क्सवादी लेनिनवादी" in name:
        return "uml"
    # 2082: Maoist Centre merged with others into "Nepali Communist Party", so it is treated as the successor
    if "माओवादी केन्द्र" in name or name == "नेपाली कम्युनिष्ट पार्टी":
        return "maoist"
    if "एकिकृत समाजबादी" in name:
        return "unified_socialist"
    if name == "राष्ट्रिय स्वतन्त्र पार्टी":
        return "rsp"
    if name == "राष्ट्रिय प्रजातन्त्र पार्टी":
        return "rpp"
    if name.startswith("जनता समाजवादी पार्टी") or name.startswith("लोकतान्त्रिक समाजवादी पार्टी") or name == "जनमत पार्टी":
        return "madhesh"
    return "other_party"


# ---------- education ----------

def _norm(text):
    text = str(text or "").lower()
    text = text.replace("‍", "").replace("‌", "")  # zero-width joiners hide inside some Nepali spellings
    return re.sub(r"[\s\.\-,()।]", "", text)


# Checked top to bottom, so the more specific spellings come first.
EDU_RULES = [
    (7, ["phd", "पिएचडि", "पिएचडी", "पीएचडी", "विद्यावारिधि", "विद्यावारिधी", "विधावारिधि"]),
    (6, ["master", "mphil", "mba", "msc", "mcom", "mbs", "mabl", "स्नातकोत्तर", "स्नाकोत्तर", "स्नातकोतर",
         "स्तात्तकोतर", "स्नात्तकोतर", "स्नात्तकोत्तर", "स्नातोकतर", "एमए", "एमफिल", "मास्टर"]),
    (2, ["underslc", "अण्डर", "८", "आठ", "९", "कक्षा५", "आधारभुत", "प्राथमिक", "निम्नमाध्यमिक", "primary",
         "class8", "8pass", "8class", "कक्षा8", "8कक्षा", "9कक्षा"]),
    (5, ["bachelor", "batchalor", "स्नातक", "स्तनातक", "स्ननातक", "बिए", "बीए", "विए", "degree", "llb", "एलएलबि",
         "mbbs", "bsc", "bba", "bbs", "bed", "btech", "bcom", "becivil", "bmusic", "बिएल", "विएल", "विकम",
         "ब्याचलर", "व्याचलर", "engineer", "इन्जिनियर", "ईन्जिनियर", "शास्त्री"]),
    (4, ["+2", "+२", "10+2", "प्लस", "proficiency", "प्रविणता", "प्रमाणपत्र", "आईए", "आइए", "आए", "आईकम", "आइकम",
         "hseb", "intermediate", "diploma", "डिप्लोमा", "pcl", "११", "११पास", "11pass", "१२", "12"]),
    (3, ["slc", "एसएलसी", "एसएलसि", "एसएससी", "एसएससि", "एलएलसि", "llc", "प्रवेशिका", "see", "highschool",
         "माध्यमिक", "माध्यामिक", "दश", "१०", "10"]),
    (1, ["साक्षर", "साधारण", "सधारण", "साधरण", "सामान्य", "लेखपढ", "सलेप", "lekhapadh", "literate", "general",
         "basic", "निरक्षर"]),
]
# Exact short codes that would match too much as substrings
EDU_EXACT = {"ba": 5, "bl": 5, "be": 5, "ma": 6, "ms": 6, "ia": 4, "ha": 4, "ied": 4, "isc": 4, "icom": 4,
            "ica": 4, "11": 4, "7": 2, "8": 2, "9": 2}
EDU_MISSING = {"", "educationn/a", "n/a", "na", "0", "none", "nan", "y", "छैन"}


def map_education(raw):
    """Return an ordinal level 1-7, or None when the value is blank or unreadable."""
    text = _norm(raw)
    if text in EDU_MISSING:
        return None
    if text in EDU_EXACT:
        return EDU_EXACT[text]
    for level, keys in EDU_RULES:
        for key in keys:
            if _norm(key) in text:
                return level
    return None


# ---------- other columns ----------

GENDER_MAP = {"पुरुष": "male", "महिला": "female", "अन्य": "other"}
EMPTY_TEXT = {"", "-", "--", "0", "...", "छैन", "नभएको", "उल्लेख नभएको", "नखुलेको", "n/a", "na", "none", "no", "nan"}


def has_text(value):
    return str(value or "").strip().lower() not in EMPTY_TEXT


def clean(raw, year):
    """Turn one raw ECN file into a tidy table. Family names and addresses are not carried over.
    The candidate's own name is public candidacy info, kept only for display in the app."""
    year = str(year)
    df = pd.DataFrame()
    df["year"] = [int(year)] * len(raw)
    df["district_code"] = raw["DistrictCd"].astype(int)
    df["seat_id"] = df["district_code"].astype(str) + "-" + raw["SCConstID"].astype(str)
    df["province"] = raw["State"].astype(int).map(config.PROVINCES)
    df["district"] = df["district_code"].map(config.DISTRICTS)
    df["candidate_name"] = raw["CandidateName"].str.strip()
    df["party_name"] = raw["PoliticalPartyName"].str.strip()
    df["party_group"] = df["party_name"].map(map_party)
    df["gender"] = raw["Gender"].map(GENDER_MAP)

    # In the 2082 file the ECN swapped the columns: DOB holds the age and AGE holds the birth date.
    if year == "2079":
        df["age"] = pd.to_numeric(raw["Age"], errors="coerce")
    else:
        df["age"] = pd.to_numeric(raw["DOB"], errors="coerce")

    df["edu_raw"] = raw["QUALIFICATION"].fillna("").str.strip()
    df["edu_level"] = df["edu_raw"].map(map_education)
    df["edu_missing"] = df["edu_level"].isna().astype(int)
    df["has_experience"] = raw["EXPERIENCE"].map(has_text).astype(int)

    # Nomination lists are public weeks before voting, so these are known at decision time.
    df["n_candidates"] = df.groupby("seat_id")["seat_id"].transform("size")
    df["is_major"] = df["party_group"].isin(config.MAJOR_PARTIES).astype(int)
    df["n_major_rivals"] = df.groupby("seat_id")["is_major"].transform("sum") - df["is_major"]
    df = df.drop(columns="is_major")

    df["party_province"] = df["party_group"] + "|" + df["province"]

    # Post-count columns. Kept only so the notebook can show the leakage, never used as features.
    df["votes_received"] = pd.to_numeric(raw["TotalVoteReceived"], errors="coerce")
    # ECN's own Rank column is "1" for every candidate, so the vote rank is rebuilt from the votes.
    df["rank"] = df.groupby("seat_id")["votes_received"].rank(ascending=False, method="min")
    df["vote_share"] = df["votes_received"] / df.groupby("seat_id")["votes_received"].transform("sum")

    df["won"] = (raw["Remarks"] == "Elected").astype(int)
    return df


def load_clean(year):
    path = config.CLEAN_2079 if str(year) == "2079" else config.CLEAN_2082
    if not path.exists():
        build_processed()
    return pd.read_csv(path)


def build_processed():
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for year, out in [("2079", config.CLEAN_2079), ("2082", config.CLEAN_2082)]:
        df = clean(load_raw(year), year)
        df.to_csv(out, index=False)
        print(f"{year}: {len(df)} rows, {df['won'].sum()} winners, {df['seat_id'].nunique()} seats -> {out.name}")


def split_by_seat(df, test_share=config.TEST_SHARE, seed=config.SEED):
    """Whole constituencies go to train or test, so no seat's rivals leak across the split."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_share, random_state=seed)
    train_idx, test_idx = next(splitter.split(df, df[config.TARGET], groups=df[config.GROUP_COL]))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)


if __name__ == "__main__":
    build_processed()
