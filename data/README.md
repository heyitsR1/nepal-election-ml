# Data

## Source

Both files come from the Election Commission Nepal (ECN) results site.

| File | Election | Rows | Seats | MD5 |
|---|---|---|---|---|
| `raw/ecn_2079_fptp_candidates.json` | House of Representatives FPTP, 2079 B.S. (Nov 2022) | 2,411 candidates | 165 | `27dcfdfaeb659370620ed5e2ce3780da` |
| `raw/ecn_2082_fptp_candidates.json` | House of Representatives FPTP, 2082 B.S. (2026) | 3,405 candidates | 165 | `3de928194086fdf1b04397e1d46013fa` |

* **URL:** `https://result.election.gov.np/Handlers/SecureJson.ashx?file=JSONFiles/ElectionResultCentral2082.txt`
  (and the same with `2079`). The handler needs the session and `CsrfToken` cookies plus an `X-CSRF-Token`
  header, which you get by loading `https://result.election.gov.np/` first in the same session.
* **Download:** `python scripts/download_data.py` fetches both files into `data/raw/` and checks the MD5s below.
  `raw/` is git-ignored because the files contain personal data (see below). Checked again on 2026-11-26 and
  ECN still served byte-identical files.
* **Accessed:** 2026-11-26. Downloaded once and frozen. Every run logs the MD5 above to MLflow (`data_md5_2079` tag).
* **Size:** 2.4 MB and 3.4 MB of JSON.
* **Licence:** ECN publishes no explicit licence. These are public government election results. Cite them as:
  Election Commission Nepal, *House of Representatives FPTP election results 2079 and 2082*, result.election.gov.np, accessed 26 November 2026.

Check the hashes with `md5 data/raw/*.json` (macOS) or `md5sum data/raw/*.json` (Linux).

## Personal data

The raw files include each candidate's name, father's name, spouse's name and address. ECN publishes these as
public nomination disclosures. They are **not** used as features. Family names and addresses are **not** copied into `processed/` or anywhere else
in this repository, and `raw/` is git-ignored and was removed from the git history before the repository was made public.
Candidate names are kept in `processed/` (`candidate_name`), because a candidate's name, party and constituency are
public candidacy information and the Streamlit seat explorer shows them. Names are never a model input.

## Processed

`python -m src.data` rebuilds both files from `raw/`.

* `processed/candidates_2079_clean.csv`: the training data.
* `processed/candidates_2082_clean.csv`: the "future" slice used only for the drift check.

One row is one candidate in one constituency. Columns:

| Column | Meaning | Known at decision time? |
|---|---|---|
| `seat_id` | `DistrictCd-SCConstID`, the constituency | yes |
| `province`, `district`, `district_code` | English names added by hand from ECN codes | yes |
| `candidate_name` | Candidate's name as on the nomination (Nepali). Shown in the app, **never a feature** | yes |
| `party_name`, `party_group` | Party (Nepali, stripped) and one of 9 groups | yes |
| `gender` | male / female / other | yes |
| `age` | In 2082 taken from the `DOB` column, because ECN swapped `DOB` and `AGE` | yes |
| `edu_raw`, `edu_level`, `edu_missing` | Raw text, a 1-7 ladder, and a blank flag | yes |
| `has_experience` | `EXPERIENCE` field is filled in | yes |
| `n_candidates`, `n_major_rivals` | Candidates in the seat, and Congress/UML/Maoist rivals | yes, once nominations close |
| `party_province` | party group + province, target-encoded inside the pipeline | yes |
| `votes_received`, `vote_share`, `rank` | Count results. **Leaks. Never used as features** | **no** |
| `won` | Target: `Remarks == "Elected"` | no (it is the label) |

## Cleaning notes

* `QUALIFICATION` has 306 spellings in 2079 and 764 in 2082, in English and Nepali (S.L.C., SLC, एस.एल.सी., +2, 10+2,
  स्नातक, स्‍नातक with a zero-width joiner, Education N/A, and blanks). `data.map_education` maps them to:
  1 literate/informal, 2 under SLC, 3 SLC, 4 +2/proficiency, 5 bachelor, 6 master/M.Phil, 7 PhD, or blank.
* Party names have trailing spaces. UML is "नेपाल कम्युनिष्ट पार्टी (एमाले)" in 2079 and the full name in 2082.
  The 2082 "नेपाली कम्युनिष्ट पार्टी" (the merger that includes the Maoist Centre) is mapped to the `maoist` group.
* ECN's `Rank` column is "1" for everyone, so `rank` is rebuilt from the votes, for the leakage demo only.
* The raw files list each seat's winner first. Metrics must not break ties by row order.
