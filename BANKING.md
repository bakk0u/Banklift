# BankLift

**How much does a trained model add to a simple campaign rule?**

Logistic regression captured 436 historical subscribers in a shortlist of 617. Random selection would capture 237 on average. A rule prioritizing customers with a previous campaign success would capture 432. The evidence supports ranking over random selection, but does not establish a meaningful advantage over this simpler rule.

[Two-page report](results/BankLift.pdf) · [Demo video](results/BankLift.mp4) · [Test scores](results/scores.csv) · [Validation trials](results/validation.json)

![BankLift simulator](results/preview.png)

See [the main README](README.md) for reproduction commands. This document covers the initial banking study only.

## Experimental design

- The unit is a historical record. The task is to rank already-contacted records before knowing the outcome. A fixed budget selects floor(q × n) records. Cutoff ties are averaged uniformly, making expected counts fractional. Lift is selected subscription rate divided by overall rate. Recall is selected subscribers divided by all subscribers.
- DuckDB preserves the original CSV order with an explicit row index. The ordered partitions end at exclusive offsets 24713, 30891, 35010 and 41188. No randomization is used for model selection. Twelve identical rows were kept because the source lacks stable client IDs. Consecutive rows are an approximation to time. Customer overlap and delayed label availability cannot be ruled out.
- Features are age, job, marital status, education, default, housing, loan, previous contact count, previous outcome, a flag for known prior contact recency and days since that contact. The 999 sentinel maps to zero days with a separate indicator. Unknown categories remain explicit. Customer attributes and prior campaign history are assumed to be available at scoring time. No timestamped snapshots verify that assumption.
- The allowlist excludes call duration, final campaign count, last contact channel, month, weekday and five economic indicators without verified release dates. Age and social categories raise fairness concerns. No operational targeting is recommended without subgroup, consent and compliance review.
- Scikit-learn fits one-hot encoding and scaling inside each logistic pipeline. CatBoost uses native categorical features. Each family maximizes validation Lift@10%, breaking ties by grid order. The winners were C=0.01 and depth 4, learning rate 0.04, 300 iterations. Both were refitted on the first 30,891 rows. A logistic mapping on the next 4,119 CatBoost margins learned slope 0.640 and intercept −0.953. The last 6,178 rows were reserved for evaluation. The history comparator was added post hoc.
- Random selection uses the refit population rate for probability metrics. AP is average precision, the stepwise summary of the precision–recall curve. Reliability uses width-0.1 bins. Inference latency includes preprocessing and prediction on existing data frames, excluding disk and network, with five warmups then 50 repetitions per batch.
- Paired circular block bootstrap resamples contiguous row sequences with replacement, wraps at the end, trims to test length and recomputes each shortlist. Percentile intervals use 1,000 draws each at 100 and 300 rows. These intervals condition on the trained models and observed sample. They cannot capture future regime changes or model selection uncertainty.

## Results and limitations

| Model | Lift@10% | Recall@10% | Precision@10% | AP | ROC AUC | Brier | Log loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random | 1.000 | 9.99% | 38.46% | .385 | .500 | .339 | 1.097 |
| Logistic | 1.837 | 18.35% | 70.66% | .555 | .643 | .267 | .824 |
| CatBoost | 1.553 | 15.51% | 59.74% | .531 | .640 | .262 | .796 |
| Calibrated CatBoost | 1.553 | 15.51% | 59.74% | .531 | .640 | .291 | .869 |

**Leakage.** A separate fixed CatBoost diagnostic on the development data produced 1.73× forward lift without duration and 3.57× with duration. Shuffling gave 1.88× and 6.63×. The shuffled and forward validation populations have different base rates, so the gap cannot be attributed solely to temporal leakage.

**Drift.** The calibration and test subscription rates were 6.85% and 38.46%. Raw CatBoost averaged 18.11%, and calibration pushed it further down to 12.36%. The paired Brier difference was +.0284 [+.0216, +.0350]. A monotone calibration can preserve rankings and still make probabilities worse. Do not use these estimates for revenue forecasts.

**Errors.** Among 1,171 prior successes, calibrated CatBoost averaged 23.75% against 70.03% observed. Row 35187 subscribed despite a score of 4.83%. Row 38834 did not subscribe despite a score of 46.52%, with age and prior contact history driving its raw score upward. Native CatBoost SHAP contributions are verified to sum to the uncalibrated margin. Correlated history fields can share attribution. The separate logistic coefficients describe encoded features and standardized numeric inputs.

**Business decision.** Logistic lift exceeded CatBoost by 0.284 [0.131, 0.391] but exceeded history by only 0.017 [−0.073, 0.079]. Confirm the history rule on a new period before choosing a system. Within four successive holdout windows logistic lift ranged from 1.40 to 1.67. A pooled ranking is an optimistic guide for shorter batches in this sample. Selection effects, historical policy and the absence of untreated records prevent causal or profit claims. A future study should fix a batch schedule, use recent data and randomize outreach within eligible groups.

## Reproduction audit

Two runs in separate working directories with the same Python environment produced identical numerical files apart from timing. The reference predictions SHA-256 is `c7be244dbdb6ed31a09502c8dd7a61d1598856c81d419e9bd55044ee527ff78a`. Different hardware can change floating point rounding. The tests and HTML narrative target the supplied configuration. If changing the experiment, review the new CSVs and revise the narrative and regression fixtures deliberately. PDF, preview and silent video are snapshots. Print the HTML to A4 with backgrounds to regenerate the PDF.

- study.py handles ingestion, model selection, MLflow logging, evaluation, timing, intervals and explanations.
- report.py generates the simulator data, exploratory comparison and standalone HTML. The static study text is guarded by reference scores.
- results/ contains split summaries, frozen settings, all 16 trial metrics, row scores, intervals, subgroup errors, local explanations, SHAP importance, coefficients and calibration bins.
- data/model.joblib contains both refitted models and the sigmoid mapping. Generated binary data files are excluded from Git. The source archive is included.

## Data attribution

S. Moro, P. Rita and P. Cortez, [Bank Marketing](https://doi.org/10.24432/C5K306), UCI Machine Learning Repository, 2014. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original ZIP is unmodified. Parquet, derived fields and study outputs are adaptations of bank-additional-full.csv, 41,188 Portuguese campaign records from May 2008 to November 2010. The sample provides no evidence about present-day German customer behavior.
