# Slides: 10-minute talk with a live demo

Each slide shows one idea. The line under **Slide** is all that appears on screen. **Say** is what you say out loud.
The PDF version is `reports/slides.pdf`. Timings add up to about 10 minutes.

---

**Slide 1** · Which seats are worth fighting for?
*small:* Predicting FPTP seat wins in Nepal, 2079 election

**Say (30 s):** A party has a fixed budget of star campaigners and money. This project asks which constituencies should get it, and whether a model can help decide.

---

**Slide 2** · 40 seats

**Say (45 s):** After nominations close, about a month before voting, the central campaign coordinator picks roughly 40 seats for heavy support. Today that is gut feeling and seniority. Money goes to seats the party would win anyway or never could. The decision owner is the campaign coordinator. A false positive wastes a helicopter day, and a false negative loses a winnable seat.

---

**Slide 3** · 30% – 60%

**Say (30 s):** The useful seats are the close ones. So the model gives each candidate a win probability, and the office looks at its own candidates between 30 and 60 percent. Those targets were written in the charter before any modelling.

---

**Slide 4** · 2,411 candidates. 165 winners.

**Say (40 s):** This is ECN data for the 2079 election, with one row per candidate per seat. Only 6.8 percent win, so accuracy is useless, because "nobody wins" is 93 percent accurate. I use PR-AUC, plus how often the top candidate in each seat is the real winner. Education came in 306 spellings across two scripts, and I mapped it to a seven-step ladder.

---

**Slide 5** · PR-AUC 1.00

**Say (45 s):** This is the score you get if the vote count sneaks in. It is perfect, and it is useless, because votes exist only after counting. I dropped it. There was a sneakier leak too. The raw file lists every seat's winner first, so a metric that breaks ties by row order cheats. My seat metric counts ties as a random pick.

---

**Slide 6** · Split by seat, not by row

**Say (30 s):** A candidate's chance depends on their rivals. If rivals from one seat land in both train and test, the model peeks. So whole seats go to one side: 123 for training with grouped 5-fold CV, and 42 held out and opened once.

---

**Slide 7** · The bar to beat

| | PR-AUC (CV) | Seats called right (CV) |
|---|---|---|
| Rule A: big-3 candidate wins | 0.32 | 40% |
| Rule B: one pick per seat | 0.27 | 47% |
| Party-only logistic regression | 0.45 | 48% |

**Say (40 s):** These are measured, not assumed. Party alone already carries most of the signal.

---

**Slide 8** · 0.65 vs 0.36
*image:* figures/pr_curve_test.png

**Say (50 s):** I tuned logistic regression, gradient boosting and random forest inside the grouped folds. Random forest won on CV with 0.59 ± 0.04. On the held-out seats it flags 52 candidates at 60 percent precision and 74 percent recall. Rule A needs 71 flags for the same recall. Honestly, at picking the single winner per seat it only ties Rule B in CV. The 67 against 55 percent gain on test comes from just 42 seats.

---

**Slide 9** · 55% of the swing list won
*image:* figures/calibration_heldout.png

**Say (30 s):** The band is honest. 182 candidates landed between 30 and 60 percent, and 55 percent of them won. Congress and UML each fill the 40-seat cap. That is a useful list, with no sure wins and no lost causes.

---

**Slide 10** · Women: 0.25 vs 0.61

**Say (40 s):** Here is where it fails. For women, PR-AUC is 0.25 against 0.61 for men, because only 9 women won and most ran for small parties. Madhesh province, young candidates and independents are weak too. A party trusting this list would underinvest in its own women candidates.

---

**Slide 11** · 42 swing seats

**Say (40 s):** At seat level I call a seat a swing seat when the model's top two candidates are within 8 points. That picks 42 of 165 seats, about the 40 an office can support. In those seats the favourite won only 31 percent of the time, against 60 percent elsewhere. But one of the top two won 79 percent. So these really are two-way races, which is where extra money can change the result.

---

**Slide 12** · PSI 7.6 if the alliance breaks

**Say (40 s):** With one election, the drift check compares the training seats with the 42 test seats. Most inputs are stable. Candidates per seat has a PSI of 0.42, because the test seats are more crowded, and the scores held up anyway. So an alarm means review the list, not throw it away. When I simulate an alliance break-up, the rival-count PSI jumps to 7.6, so that kind of change shows up on nomination day. Before the next election the same check runs on the new nomination list. Inputs cannot show a party suddenly getting popular, which is why the runbook also watches polls and local results.

---

**Slide 13** · Live demo

**Say (2 min):** (1) Open the Streamlit app (the live link in the README, or `docker compose up` and localhost:8501). Point at the four numbers in the header, all from the held-out test seats. In the seat explorer, pick Bagmati, Kathmandu, Kathmandu 1: every candidate ranked, the winner marked, a clear favourite with a 27-point lead. Then open "All 42 swing seats" and pick Jhapa 5, where Congress and UML are tied. (2) In "Try a candidate", the default is a Congress candidate in Jhapa: 45%, close race. Switch to a woman independent and watch it drop to out of reach, and point at the bars that show party doing most of the work. (3) Open "How the model works": the baselines table with the final model highlighted, and the importance chart. (4) Open localhost:8000/docs and send a bad district to show the 422 error. (5) Open MLflow, show the compare view, then the FINAL run with data hash and git commit, then the registered model with the `champion` alias.
*Backup if Docker fails:* `uvicorn app.api:app` and `streamlit run app/ui.py` from the venv, or the screenshots in `reports/screenshots/`.

---

**Slide 14** · A first draft, not a forecast.

**Say (40 s):** On held-out seats it beats the rules a campaign office uses today, and its probabilities are honest. It has only seen one election, though. So my recommendation is to use it as a first draft of the swing list, have people check it, run the drift check before every use, and add polls or local results when they exist.

---

**Slide 15** · Questions?

---

## Likely questions

* **Why random forest and not gradient boosting?** They tie within one fold's spread. I picked the higher CV mean before opening the test set.
* **Is party strength in province a leak?** It is a target encoding fit inside the pipeline on training folds only, with internal cross-fitting, so no row sees its own label.
* **Why not accuracy?** 93% of candidates lose. A model that says "nobody wins" would be 93% accurate.
* **Why use gender at all?** It is public on the nomination, and keeping it lets me measure the gap. Dropping it would not remove the party pattern behind the gap.
* **Why a gap of 8 points?** It picks about as many seats as the office can support (42 of 165), and the seats it picks really are close: the favourite wins only 31% of them.
* **What would make it more robust?** Data that moves between elections: polls, local-election results, and by-elections.
