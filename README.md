# Which seats are worth fighting for? Nepal FPTP win probability

**Recommendation.** Do not use this model to plan the next election as it stands. On held-out 2079 seats it beats the
simple party rules a campaign office uses today. It flags 52 candidates with 60% precision and 74% recall,
where "any Congress, UML or Maoist candidate wins" flags 71 with 45% precision. It also picks the right winner in
67% of test seats, against 55% for the best rule. Its 0.30 to 0.60 "swing band" is honest too, because 55% of the
candidates in it really won. But when the same model scored the 2082 election, it collapsed to 10% correct seats,
because RSP went from 7 seats to 125 and the 2079 alliance broke up. The input drift checks in MONITORING.md caught
the alliance break-up on nomination day. They could not see the size of the wave. A party could use this tool as a
first-draft swing list when the party system looks like the training election, and only if the drift checks pass.
It would need fresh signals such as polls or local-election results before it could be trusted in a changing election.

* Final model: random forest, **MLflow run ID `f56fa8792ae14e99bb9a388de7d0d557`**, registered as
  `nepal-fptp-candidate-win` version 1 with alias `champion`. `mlflow.db` is git-ignored, so on a fresh clone
  `python src/train.py` rebuilds the tracker with new run IDs. The committed `models/model.json` records the run it came from.
* **Live demo:** (add URL) · Deploy your own copy on Streamlit Community Cloud with
  [this one-click link](https://share.streamlit.io/deploy?repository=heyitsR1/nepal-election-ml&branch=main&mainModule=app/ui.py)
  (pick **Python 3.12** under Advanced settings).
* Charter: [CHARTER.md](CHARTER.md) · Monitoring: [MONITORING.md](MONITORING.md) · Data: [data/README.md](data/README.md)
* Report: [reports/report.md](reports/report.md) ([PDF](reports/report.pdf)) · Slides: [reports/slides.md](reports/slides.md) ([PDF](reports/slides.pdf))

## Problem

A party's central campaign office has a fixed budget of star campaigners and money. After nominations close, it decides
which constituencies get that support. The useful seats are the close ones, where its own candidate has roughly a
30% to 60% chance. The model gives each candidate a win probability, and the office looks at its own candidates in that
band, up to about 40 seats. Details are in [CHARTER.md](CHARTER.md).

## Data

Election Commission Nepal FPTP results for 2079 (2022, 2,411 candidates) and 2082 (2026, 3,405 candidates), with 165 seats
each. The data was accessed on 2026-11-26 and the MD5 hashes are in [data/README.md](data/README.md). There is no explicit
licence. It is public government data, cited to ECN. 2079 is the training data. 2082 is the "future" slice for the drift check.

The raw ECN files also list each candidate's father's name, spouse's name and address. Those files are **not** in this
repository or its history. `python scripts/download_data.py` downloads them from ECN into `data/raw/` and checks the MD5s.
The cleaned files in `data/processed/` are committed. They keep the candidate's name, party and constituency (public
candidacy information, shown in the app but never used as a feature) and drop the family and address fields.

## Results

All numbers come from MLflow runs logged by `src/train.py`. "CV" means 5 grouped folds on the 123 training seats.
"Test" means the 42 held-out seats, opened once. Top-1 is the share of seats where the highest-scoring candidate actually won.

| Approach | CV PR-AUC (mean ± std) | CV top-1 | Test PR-AUC | Test top-1 | Test flagged / precision / recall |
|---|---|---|---|---|---|
| Constant "nobody wins" | 0.071 ± 0.001 | 0.09 | 0.061 | 0.07 | 0 / – / 0.00 |
| Rule A: big-3 candidate wins | 0.319 ± 0.051 | 0.40 | 0.358 | 0.44 | 71 / 0.45 / 0.76 |
| Rule B: one pick per seat (NC > UML > Maoist) | 0.272 ± 0.075 | 0.47 | 0.342 | 0.55 | 40 / 0.58 / 0.55 |
| Logistic regression, party only | 0.452 ± 0.024 | 0.48 | 0.489 | 0.59 | 40 / 0.55 / 0.52 |
| Logistic regression, tuned (C=3) | 0.517 ± 0.018 | 0.51 | – | – | – |
| HistGradientBoosting, tuned | 0.587 ± 0.041 | 0.50 | – | – | – |
| **Random forest, tuned (final)** | **0.592 ± 0.042** | 0.48 | **0.647** | **0.67** | **52 / 0.60 / 0.74** |
| Leakage demo (votes + rank) | 1.000 | 1.00 | – | – | dropped |

On the 2082 election, scored with the 2079 model, the final model gets PR-AUC 0.126 and top-1 0.10. Rule A gets
0.053 and 0.07, and Rule B gets 0.055 and 0.11. The input PSI for `n_major_rivals` was 6.3 and for `n_candidates` 0.79.

Honest reading: the model clearly ranks candidates better than the rules overall (PR-AUC 0.59 against 0.32).
On CV it is only level with Rule B at picking each seat's single winner. The test-set gain in top-1 comes from 42 seats,
which is a small sample.

## Streamlit app

`app/ui.py` loads `models/model.joblib` through `src/predict.py`, so it runs on its own without the FastAPI service.
It has four tabs.

* **Seat explorer.** Pick a province, district and constituency from 2079 and see every candidate ranked by win
  probability, with party in English, age, education, the real winner marked, and whether it is a swing seat (top candidate
  between 30% and 60%). These are held-out scores: out-of-fold for training seats and the final model for test seats, so no
  seat is scored by a model that saw its result.
* **Try a candidate.** Enter party, gender, province, district, age, education, experience and the number of rivals. You get
  the win probability, the recommended action for the campaign office, a chart of which inputs move this one prediction,
  and the permutation importance from the test seats.
* **2082 reality check.** The same model scored on the 2082 nomination lists. It shows the drop from 67% to 10% of seats,
  seats by party (2079 actual, the model's 2082 favourites, 2082 actual) and the PSI drift table.
* **About.** The decision, baselines against the model, limitations and the data citation.

![Seat explorer](reports/screenshots/streamlit_ui.png)

More screenshots: [try a candidate](reports/screenshots/streamlit_try_candidate.png),
[2082 reality check](reports/screenshots/streamlit_2082_reality_check.png), [about](reports/screenshots/streamlit_about.png).

### Deploy on Streamlit Community Cloud

1. Open the [deploy link](https://share.streamlit.io/deploy?repository=heyitsR1/nepal-election-ml&branch=main&mainModule=app/ui.py)
   and sign in with GitHub. The repository, branch `main` and main file `app/ui.py` are filled in.
2. Under **Advanced settings**, pick **Python 3.12**. The pins in `requirements.txt` are tested on 3.12.
3. Deploy, then paste the app URL into the "Live demo" line at the top of this README.

Everything the app reads is committed: `models/`, `data/processed/` and the CSVs in `reports/`. No secrets are needed.

## How to run (about 5 minutes)

```bash
# 1. environment (Python 3.12)
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt          # or: python3.12 -m venv .venv && pip install -r requirements.txt

# 2. app only (no training needed, uses the committed model and data)
streamlit run app/ui.py                                  # http://localhost:8501

# 3. raw data from ECN -> data/raw/ (git-ignored), then rebuild data/processed/
python scripts/download_data.py
python -m src.data

# 4. train, log every run to MLflow, save models/model.joblib + model.json (~1 minute)
python src/train.py
mlflow ui --backend-store-uri sqlite:///mlflow.db        # http://127.0.0.1:5000

# 5. serve the API
uvicorn app.api:app --reload                             # http://127.0.0.1:8000/docs
python -m src.predict                                    # one prediction from the command line

# 6. tests (the 2082 age test is skipped until step 3 has run)
pytest -q

# 7. notebooks (register the venv kernel once, needs step 3)
python -m ipykernel install --sys-prefix --name nepal-election
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=nepal-election notebooks/*.ipynb

# 8. containers (API on :8000, UI on :8501)
docker compose up --build
```

Sample request:

```bash
curl -X POST localhost:8000/predict -H 'content-type: application/json' -d '{"party_group":"congress","gender":"male",
  "province":"Koshi","district":"Jhapa","age":55,"edu_level":5,"has_experience":1,"n_candidates":14,"n_major_rivals":1}'
# {"win_probability":0.451,"likely_winner":true,"band":"swing seat",
#  "recommended_action":"Close race. Put this seat on the list for star campaigners and extra money.","model_version":"1.0.0"}
```

To reload the registered model from MLflow instead of joblib:
`mlflow.sklearn.load_model("models:/nepal-fptp-candidate-win@champion")`.

## Layout

Own layout, following the course template.

```
CHARTER.md  MONITORING.md  requirements.txt  Dockerfile  docker-compose.yml  .streamlit/config.toml
data/       raw/ (ECN JSON, git-ignored), processed/ (clean CSVs, no family or address columns), README.md
scripts/    download_data.py (fetches data/raw/ from ECN and checks the MD5s)
notebooks/  01_data_audit_eda, 02_baselines_modelling, 03_evaluation_error_analysis
src/        config, data, features, train, evaluate, predict
models/     model.joblib (full pipeline), model.json (metadata)
app/        api.py (FastAPI), ui.py (Streamlit, runs on its own)
tests/      pytest for cleaning, features, the API and the Streamlit app
reports/    report, slides, figures, screenshots, CSV outputs from train.py
```
