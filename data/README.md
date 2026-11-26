# Data

## Source

The file comes from the Election Commission Nepal (ECN) results site.

| File | Election | Rows | Seats | MD5 |
|---|---|---|---|---|
| `raw/ecn_2079_fptp_candidates.json` | House of Representatives FPTP, 2079 B.S. (Nov 2022) | 2,411 candidates | 165 | `27dcfdfaeb659370620ed5e2ce3780da` |

* **URL:** `https://result.election.gov.np/Handlers/SecureJson.ashx?file=JSONFiles/ElectionResultCentral2079.txt`. The handler needs the session and `CsrfToken` cookies plus an `X-CSRF-Token`
  header, which you get by loading `https://result.election.gov.np/` first in the same session.
* **Download:** `python scripts/download_data.py` fetches the file into `data/raw/` and checks the MD5 above.
  `raw/` is git-ignored because the file contains personal data (see below). Checked again on 2026-11-26 and
  ECN still served a byte-identical file.
* **Accessed:** 2026-11-26. Downloaded once and frozen. Every run logs the MD5 above to MLflow (`data_md5_2079` tag).
* **Size:** 2.4 MB of JSON.
* **Licence:** ECN publishes no explicit licence. These are public government election results. Cite them as:
  Election Commission Nepal, *House of Representatives FPTP election results 2079*, result.election.gov.np, accessed 26 November 2026.

Check the hash with `md5 data/raw/*.json` (macOS) or `md5sum data/raw/*.json` (Linux).

## Personal data

The raw file includes each candidate's name, father's name, spouse's name and address. ECN publishes these as
public nomination disclosures. They are **not** used as features. Family names and addresses are **not** copied into `processed/` or anywhere else
in this repository, and `raw/` is git-ignored and was removed from the git history before the repository was made public.
Candidate names are kept in `processed/` (`candidate_name`), because a candidate's name, party and constituency are
public candidacy information and the Streamlit seat explorer shows them. Names are never a model input.

## Processed

`python -m src.data` rebuilds the clean file from `raw/`.

* `processed/candidates_2079_clean.csv`: the training data.

One row is one candidate in one constituency. Columns:

| Column | Meaning | Known at decision time? |
|---|---|---|
| `seat_id` | `DistrictCd-SCConstID`, the constituency | yes |
| `province`, `district`, `district_code` | English names added by hand from ECN codes | yes |
| `candidate_name` | Candidate's name as on the nomination (Nepali). Shown in the app, **never a feature** | yes |
| `party_name`, `party_group` | Party (Nepali, stripped) and one of 9 groups | yes |
| `gender` | male / female / other | yes |
| `age` | Age on the nomination form | yes |
| `edu_raw`, `edu_level`, `edu_missing` | Raw text, a 1-7 ladder, and a blank flag | yes |
| `has_experience` | `EXPERIENCE` field is filled in | yes |
| `n_candidates`, `n_major_rivals` | Candidates in the seat, and Congress/UML/Maoist rivals | yes, once nominations close |
| `party_province` | party group + province, target-encoded inside the pipeline | yes |
| `votes_received`, `vote_share`, `rank` | Count results. **Leaks. Never used as features** | **no** |
| `won` | Target: `Remarks == "Elected"` | no (it is the label) |

## Cleaning notes

* `QUALIFICATION` has 306 spellings in 2079, in English and Nepali (S.L.C., SLC, एस.एल.सी., +2, 10+2,
  स्नातक, स्‍नातक with a zero-width joiner, Education N/A, and blanks). `data.map_education` maps them to:
  1 literate/informal, 2 under SLC, 3 SLC, 4 +2/proficiency, 5 bachelor, 6 master/M.Phil, 7 PhD, or blank.
* Party names have trailing spaces, so they are stripped before about 60 names are grouped into 9 groups.
* ECN's `Rank` column is "1" for everyone, so `rank` is rebuilt from the votes, for the leakage demo only.
* The raw file lists each seat's winner first. Metrics must not break ties by row order.
