# Monitoring runbook

An election happens once every five years, so labels arrive very late, on counting day. The model is scored once per
election cycle, after nominations close. Most checks therefore look at the inputs, and the drift job
(`future_check_2082_drift` in MLflow, `reports/psi_2079_vs_2082.csv`) is the template for each check.

| Check | Frequency | Alarm | Action | Owner |
|---|---|---|---|---|
| API errors and latency | Continuous while the campaign office uses it | Error rate > 1% or p95 latency > 1 s | Restart the container, check the logs, roll back to the previous image tag | Party IT volunteer |
| Schema and nulls | Every time a new nomination list is loaded | New party name that maps to `other_party` with more than 50 candidates, a new district, or blank education above 30% | Update the party map in `src/data.py` before scoring. A big new party means the model has never seen it | Data analyst |
| PSI on inputs (`n_major_rivals`, `n_candidates`, `party_group`, `edu_level`) | Once nominations close, compared with the training election | Any feature PSI > 0.25 | Stop. The alliance structure or party field has changed. Do not use the swing list without a review meeting | Data analyst, then campaign coordinator |
| Prediction and flag rate | Once per scoring run | Share of candidates above the threshold moves by more than ±30%, or the swing list has fewer than 20 or more than 60 seats | Check the inputs first, then the threshold | Data analyst |
| Outside signals | Weekly during the campaign | Opinion polls, by-elections or local-election results show a party far above its last-election strength | Treat the model as out of date for that party. Adjust by hand or retrain with the new signal | Campaign coordinator |
| Realised performance | Counting day | Top-1 seat accuracy below Rule B, or PR-AUC below the charter's 0.55 | Write a post-mortem and retrain on the new election before the next one | Data analyst |

**What the 2082 test showed.** Run on the 2082 nominations, the input checks fired before any vote was counted.
`n_major_rivals` had a PSI of 6.3 and `n_candidates` 0.79, because the 2079 alliance broke up and every big party ran
everywhere. That alarm alone should have stopped use of the 2079 swing list. The check could not see the size of the RSP
wave, though. The party mix of *candidates* barely moved (PSI 0.09), and only the winners' party mix (PSI 3.7, known on
counting day) showed it. This is why the "outside signals" row exists.

**Retrain** after every general election, using the newest election as training data and keeping the previous one as the
check, and also when a party merger or split changes the party map. **Roll back** to the previous model version
(MLflow alias `champion` points at the version in use) if a new version gives a swing list that the campaign coordinator
cannot explain, or if the round-trip check in `train.py` fails.
