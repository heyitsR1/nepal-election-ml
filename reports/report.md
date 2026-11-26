---
title: "Which Seats Are Worth Fighting For? Predicting FPTP Seat Wins in Nepal"
subtitle: "Applied Machine Learning, Course Project Final Report"
author: "Aarohan Niraula"
date: "November 27, 2026"
---

# 1. Recommendation

Do not use this model to plan the next election as it stands. On constituencies from the 2079 election that it never
saw, it does better than the party rules a campaign office would use today. It flags 52 likely winners with 60% precision
and 74% recall. The best simple rule flags 71 with only 45% precision, and the model picks the right winner in 67% of
held-out seats against 55% for the best rule. Its "swing band" also means what it says, since 55% of candidates in that
band really won. When the same model scored the 2082 election, it fell apart and called only 10% of seats correctly,
because a new party won 125 of 165 seats. A party could use it as a first draft of its swing-seat list when the party
system looks like the last election and the drift checks pass. Before it could be trusted in a changing election,
it would need fresh signals such as opinion polls or local-election results.

# 2. Problem and charter

A party's central campaign office has a fixed number of star campaigners and a fixed campaign budget. Once candidate lists
are final, about four to six weeks before polling day, the campaign coordinator decides which constituencies get heavy
support. Money spent on seats the party will win anyway, or can never win, is wasted. The seats that matter are the close
ones. The charter defines a close seat as one where the party's own candidate has a 30% to 60% chance of winning, and it
caps the list at about 40 seats, which is roughly what one office can support.

The model predicts, for every candidate, the probability of winning their seat. One row is one candidate in one
constituency, scored once after nominations close. The target is ECN's "Elected" flag. The charter was written before any
modelling. It set three success criteria. PR-AUC on held-out seats had to be at least 0.55. Per-seat top-1 accuracy had to
be at least 10 points above the best rule. The realised win rate inside the swing band had to sit between 25% and 65%.
There were two kill criteria. The first was failing to beat the best rule at picking seat winners. The second was falling
below the simplest rule when scored on the next election.

# 3. Data

Both files come from the Election Commission Nepal results site and were downloaded on 26 November 2026. The 2079 (2022)
file has 2,411 candidates and the 2082 (2026) file has 3,405, with 165 seats in each. ECN gives no explicit licence, so the
data is treated as public government data and cited to ECN. The files were frozen on download and their MD5 hashes are logged
with every MLflow run.

Every column was checked for when it is written. Nomination details such as party, age, gender, education, experience and
district exist before the decision. `TotalVoteReceived` exists only after counting, and a rank rebuilt from it gives a
perfect PR-AUC of 1.00. That is the leaked score the project brief warns about, so both columns were dropped. ECN's own
`Rank` column turned out to be "1" for every candidate. A sneakier leak was also found. The raw files list each seat's winner
first, so any metric that breaks ties by row order quietly looks better than it should. The seat-level metric therefore
counts ties as a fair random pick.

The split is grouped by constituency. A candidate's chance depends on who else is standing in the same seat, so splitting
rivals across train and test would let the model peek. 123 seats (1,721 rows) are used for training and tuning with five
grouped folds, and 42 seats (690 rows) are held out for one final test. The 2082 election is a second, time-based test of
how the model holds up in the future.

# 4. Preparation and features

Education was the messiest column. It had 306 spellings in 2079 and 764 in 2082, mixing English and Nepali. Some Nepali
spellings even hide a zero-width joiner, so two strings that look the same do not match. Every spelling was mapped to a
seven-step ladder from "literate" to PhD. About 13% of 2079 values were blank or "Education N/A". Candidates with a blank
won only 2.5% of the time against 7.5% for the rest, and blanks piled up among independents and tiny parties. Blank
education is a sign of a small campaign, so the median fill is paired with an `edu_missing` flag. Party names had trailing
spaces, and the UML name changed between the two years. About 60 party names were grouped into nine groups. In the 2082 file,
ECN swapped the date-of-birth and age columns, so age is read from the other column for that year.

What stood out to me most in the exploration was how much one fact explained. Congress contested only 91 seats in 2079
because it was in an alliance, and it won 57 of them. A feature counting how many other Congress, UML or Maoist candidates
stand in the same seat captures that alliance structure. It is public the moment nominations close. The engineered "party
strength in province" feature is a target encoding of party and province. It sits inside the scikit-learn pipeline, so it
is learned only from training folds, and scikit-learn's `TargetEncoder` cross-fits it internally so no row sees its own
label. All preprocessing (one-hot encoding, imputation, scaling and the target encoding) lives in `src/features.py` and is
saved inside the model file. The API and the notebooks run exactly the same code.

# 5. Modelling

Four baselines were measured and logged as MLflow runs. Only 6.8% of candidates win, so accuracy is meaningless and the
main metric is PR-AUC. Saito and Rehmsmeier (2015) showed that the precision-recall view is more informative than ROC when
positives are rare. Three model families were then tuned with grid search inside the grouped folds. These were regularised
logistic regression, histogram gradient boosting and random forest.

| Approach | CV PR-AUC (mean ± std) | CV top-1 | Test PR-AUC | Test top-1 | Test flagged / precision / recall |
|---|---|---|---|---|---|
| Constant "nobody wins" | 0.071 ± 0.001 | 0.09 | 0.061 | 0.07 | 0 / – / 0.00 |
| Rule A: big-3 candidate wins | 0.319 ± 0.051 | 0.40 | 0.358 | 0.44 | 71 / 0.45 / 0.76 |
| Rule B: one pick per seat | 0.272 ± 0.075 | 0.47 | 0.342 | 0.55 | 40 / 0.58 / 0.55 |
| Logistic regression, party only | 0.452 ± 0.024 | 0.48 | 0.489 | 0.59 | 40 / 0.55 / 0.52 |
| Logistic regression, tuned | 0.517 ± 0.018 | 0.51 | – | – | – |
| Gradient boosting, tuned | 0.587 ± 0.041 | 0.50 | – | – | – |
| **Random forest, tuned (final)** | **0.592 ± 0.042** | 0.48 | **0.647** | **0.67** | **52 / 0.60 / 0.74** |

: Baselines and models. Every number is a logged MLflow run.

The two tree models tie within one fold's spread. Random forest was chosen on its slightly higher CV mean, before the test
seats were opened. The honest picture is mixed. The models rank candidates far better than the rules overall, with PR-AUC
of 0.59 against 0.32. At picking the single winner in each seat, though, the cross-validated models are only level with
Rule B (0.48 to 0.51 against 0.47). The test set shows a 12-point gain on that measure, which just clears the charter's
10-point bar. It comes from only 42 seats, so I would not lean on it hard.

# 6. Evaluation and error analysis

There are two operating points, both fixed on out-of-fold training predictions. The "likely winner" threshold (0.32)
flags as many candidates as there are seats. At that point the test seats give 52 flags, 60% precision and 74% recall. Rule
A reaches almost the same recall (0.76) with 71 flags, so the model wastes about 18 fewer flags. The decision itself uses the 0.30 to 0.60 swing
band with a 40-seat cap. Using held-out predictions for all 165 seats, 182 candidates fall in the band and 55% of them won.
That meets the charter. Congress and UML each fill the 40-seat cap, and each wins about half of those seats. That is the kind
of list a coordinator wants, with no sure wins and no lost causes.

![Precision-recall on the held-out seats](figures/pr_curve_test.png){width=48%} ![Calibration of held-out predictions](figures/calibration_heldout.png){width=44%}

The slice analysis shows clear weak spots. For women, PR-AUC is 0.25 against 0.61 for men, and recall is 0.22. Only 9 of 225
women won in 2079, and most women were nominated by small parties. The model mostly repeats party patterns, so a coordinator
could end up underinvesting in their own women candidates. Madhesh is the weakest province (PR-AUC 0.40), because regional
parties and local deals there do not fit the coarse party groups. Young candidates aged 25 to 39 and independents are almost
never flagged. Permutation importance confirms that party drives the model (shuffling it costs 0.50 of PR-AUC). Province and
the alliance feature come next, while education, age and experience add almost nothing once party is known.

The 2082 election was the real test. RSP went from 7 seats to 125, and only 15 of the 97 winners from 2079 who ran again held
on. The 2079 model rates RSP candidates low, so top-1 accuracy fell from 0.67 to 0.10 and PR-AUC from 0.65 to 0.13. On paper
kill criterion (b) is not triggered, because the model still beats Rule A's 0.05. In practice the model is useless for that
election, and I treat it as failed.

# 7. Experiment tracking

`src/train.py` logs ten runs to a local MLflow server backed by SQLite. These are four baselines, the leakage demo, three
tuned families, the final model and a 2082 drift run. Every run records parameters, CV mean and standard deviation, a metric
for each fold, the data MD5 and the git commit. The final run also stores the pipeline, figures, slice tables and the
metadata JSON. Its model is registered as `nepal-fptp-candidate-win` version 1 with the alias `champion`. The final run ID is
`f56fa8792ae14e99bb9a388de7d0d557`, and the model can be reloaded with
`mlflow.sklearn.load_model("models:/nepal-fptp-candidate-win@champion")`.

![MLflow comparison of the eight modelling runs, with parameters, CV metrics and lineage tags](screenshots/mlflow_compare_metrics.png){width=70%}

# 8. Deployment

The whole pipeline is saved with joblib as `models/model.joblib`. Next to it, `model.json` holds the version, training date,
row count, data hash, feature lists, threshold, test metrics and library versions. Training reloads the file and checks
that it gives the same predictions. A FastAPI service (`app/api.py`) loads the model once at startup. It offers
`POST /predict` with a Pydantic schema that rejects unknown parties, unknown districts or ages under 25, plus `GET /health`.
A Streamlit app (`app/ui.py`) loads the same saved pipeline through `src.predict`, so it runs without the API and can be hosted on Streamlit Community Cloud. Its seat explorer lets the office pick a 2079 constituency and see every candidate ranked by win probability, with the real winner marked and the seat labelled a swing seat when the top candidate is between 30% and 60%. Those scores are held out, so no seat is scored by a model that saw its result. A second tab takes a candidate's nomination details and returns the probability, the band and the recommended action in plain words. It also shows which inputs move that one prediction, found by resetting each input to the most common 2079 value. A third tab replays 2082 with the drift table, and a fourth repeats the decision, the baselines and the limits. One Dockerfile serves the API and the app, and `docker compose up --build` starts the API on port 8000 and the UI on port 8501. Both containers were built and tested locally. A request for a Congress candidate in Jhapa returns a win probability of 0.45, "swing seat", and "Close race. Put this seat on the list for star campaigners and extra money."

![Streamlit seat explorer](screenshots/streamlit_ui_crop.png){width=60%}

# 9. Monitoring

Elections come five years apart, so labels arrive very late and most checks watch the inputs. The runbook in MONITORING.md
covers API errors and latency, schema checks for new party names, PSI on the main features once nominations close, the flag
rate, outside signals such as polls, and realised performance on counting day. Each check has an owner and an action. The
2082 replay showed both the value and the limit of these checks. The PSI for the alliance feature was 6.3, far above the
0.25 alarm, and that would have stopped use of the swing list on nomination day. The party mix of candidates barely moved
(PSI 0.09), though, and the wave only showed up in the winners' party mix, which is known after counting.

# 10. Limitations, ethics and next steps

The main limit is that one election is a very small history. Every seat appears once, and the model can only learn last
election's party strengths. That was exactly what failed in 2082. Kaufman et al. (2012) describe how quietly leakage can
enter data mining work, and the row-order issue here was a good reminder that leaks do not always sit in an obvious column.
With more time I would add earlier elections (2074 and before), local-election results by district, and any published polls.
I would also try a model that compares candidates within a seat directly instead of scoring each one alone.

Errors can hurt people. If a party trusted this list, its women and young candidates would tend to land in the "out of
reach" band, because past patterns say so, and they would get less support. That could keep the pattern going, so any real
use should review those candidates by hand. Candidate names were never used as features. They are kept in the processed
data only so the app can show who stood in each seat, since a name, party and constituency are public candidacy details.
Family names and addresses from the raw ECN files were never saved anywhere in the repository, and the raw files are
downloaded by a script instead of being committed.

An AI coding assistant (Claude) was used to help write the code, notebooks and first drafts of this report. All design
choices were checked and every number in this report comes from a logged MLflow run that I re-ran. I can explain every
line of the code.

# References

Election Commission Nepal. (2026). *House of Representatives first-past-the-post election results, 2079 and 2082* [Data set]. https://result.election.gov.np/ (accessed November 26, 2026)

Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data, 6*(4), 1–21. https://doi.org/10.1145/2382577.2382579

Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE, 10*(3), e0118432. https://doi.org/10.1371/journal.pone.0118432
