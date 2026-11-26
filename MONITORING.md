# Monitoring runbook

An election happens once every five years, so labels arrive very late, on counting day. The model is scored once per
election cycle, after nominations close. Most checks therefore look at the inputs. The drift job in `src/train.py`
(`drift_check_train_vs_test` in MLflow, `reports/psi_train_vs_test.csv`) is the template. Today it compares the
training seats with the held-out test seats. Before the next election, point it at the new nomination list instead.

| Check | Frequency | Alarm | Action | Owner |
|---|---|---|---|---|
| API errors and latency | Continuous while the campaign office uses it | Error rate > 1% or p95 latency > 1 s | Restart the container, check the logs, roll back to the previous image tag | Party IT volunteer |
| Schema and nulls | Every time a new nomination list is loaded | New party name that maps to `other_party` with more than 50 candidates, a new district, or blank education above 30% | Update the party map in `src/data.py` before scoring. A big new party means the model has never seen it | Data analyst |
| PSI on inputs (`n_major_rivals`, `n_candidates`, `party_group`, `edu_level`) | Once nominations close, compared with the training seats | Any feature PSI > 0.25 | Hold the swing list and review it in a meeting. Find out what changed (an alliance, a merger, many more candidates) before using it | Data analyst, then campaign coordinator |
| Prediction and flag rate | Once per scoring run | Share of candidates above the threshold moves by more than ±30%, or the swing-seat list has fewer than 20 or more than 60 seats | Check the inputs first, then the threshold | Data analyst |
| Outside signals | Weekly during the campaign | Opinion polls, by-elections or local-election results show a party far above or below its last-election strength | Treat the model as out of date for that party. Adjust by hand or retrain with the new signal | Campaign coordinator |
| Realised performance | Counting day | Top-1 seat accuracy below Rule B, or PR-AUC below the charter's 0.55 | Write a post-mortem and retrain on the new election before the next one | Data analyst |

**What the current check shows.** Between the 123 training seats and the 42 test seats, most inputs and the predicted
probability are stable (PSI below 0.1). The rival count (0.18) and province (0.12) are in the watch zone. `n_candidates` has a PSI of 0.42 because the test seats happen to be more
crowded, with about 16 candidates per seat against 14. The test scores held up anyway, which is why a PSI alarm means
"review" and not "stop". A simulated alliance break-up, where Congress, UML and Maoist all stand in every seat, gives
`n_major_rivals` a PSI of 7.6. A change like that would be caught on nomination day, before any vote is counted.

**What inputs cannot see.** A party can become much more popular without changing who is nominated. Nothing on the
nomination form shows that, which is why the "outside signals" row exists.

**Retrain** after every general election, using the newest election as training data and keeping the previous one as the
check, and also when a party merger or split changes the party map. **Roll back** to the previous model version
(MLflow alias `champion` points at the version in use) if a new version gives a swing list that the campaign coordinator
cannot explain, or if the round-trip check in `train.py` fails.
