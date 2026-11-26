# Project Charter: Which seats are worth fighting for?

Written on 2026-11-26, before any model was trained. The success and kill criteria below were not changed after seeing results.

| Field | What it says |
|---|---|
| **Business problem** | A party's central campaign office has a fixed number of star campaigners, helicopter days and extra money. In the 2079 (2022) House election there were 165 first-past-the-post seats and 2,411 candidates. Offices usually spread support by gut feeling and seniority. Money ends up in seats the party was always going to win or never could win. |
| **Decision changed** | About 4 to 6 weeks before polling day, once the final candidate lists are published, the campaign office decides **which constituencies get star campaigners and extra money**. The possible actions per seat are: heavy support (swing seat), light support (safe seat), or no extra support (out of reach). |
| **Decision owner** | The party's central campaign coordinator (election management committee secretary). |
| **ML task** | Binary classification. For each candidate, predict the probability that they win their seat. The office then looks at its own candidates whose win probability is between 0.30 and 0.60. At seat level, a swing seat is one where the model's top two candidates are within 8 points of each other. |
| **Target** | `won` = 1 when ECN's `Remarks` column says "Elected". It is observed once, on counting day, a few weeks after the decision. |
| **Unit of prediction** | One candidate in one constituency, scored once after nominations close and before voting. |
| **Baseline to beat** | Measured on 2079, not assumed. (1) Constant "nobody wins". (2) Rule A: "a Congress, UML or Maoist candidate wins". (3) Rule B: "per seat, pick the Congress candidate, else UML, else Maoist". (4) Logistic regression on party alone. |
| **Offline criterion** | On held-out 2079 constituencies: PR-AUC of at least **0.55**, and per-seat top-1 accuracy (the highest-probability candidate in each seat is the winner) at least **10 points above Rule B**. Probabilities in the 0.30 to 0.60 swing band must be roughly honest, with a realised win rate between 0.25 and 0.65. |
| **Business criterion** | Out of a capacity of about **40 seats**, the swing list should contain seats the party actually wins about half the time. That is the band where extra effort can change the result. A list of near-certain wins or near-certain losses wastes the budget. |
| **Guardrails** | No candidate names, family names or addresses are used as features. Gender is used as a feature, and errors are checked by gender, province, party type and age band, so the model does not quietly fail for women or small-party candidates. Predictions must come with a plain-language reason. Latency under 1 second per request. |
| **Kill criteria** | Do not deploy if (a) the model does not beat Rule B on per-seat top-1 accuracy, or (b) held-out PR-AUC falls below Rule A. Before any later election, do not use the swing list if the input drift check fires and the review cannot explain why. In that case the model needs retraining on fresh signals such as opinion polls or by-election results. |
| **Known risks** | **Leakage:** `TotalVoteReceived` and `Rank` are written on counting day and would give a perfect score. **Party strength feature:** a party's win rate in a province must be computed from training rows only. **Shifting conditions:** a new party or a broken alliance can change everything between elections. **Data quality:** education is typed in about 20 different spellings in two scripts. |
