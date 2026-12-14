# BankLift · Who should receive the next offer?

**A model can find likely buyers without showing that a message changes their minds.** BankLift evaluates both questions separately, then asks what to do when contact capacity, evidence and customer behavior change.

[Research paper](BankLift.pdf) · [57-second walkthrough](BankLift.mp4) · [Offline dashboard](BankLift.html) · [Analysis protocol](PROTOCOL.md) · [Banking appendix](BANKING.md)

![BankLift offline dashboard](preview.png)

## Decision summary

| What we tested | Result | Decision |
|---|---|---|
| 617 contacts among 6,178 bank records | Logistic found 436 historical subscribers. Random selection would find 237.3. Prior success would find 432.1. | Retain the simple rule as a serious benchmark. The rule was added after the initial results. |
| Email assignment in a separate randomized retail trial | +4.51 conversions per 1,000 if everyone was assigned email versus nobody, 95% interval +2.07 to +7.18. | Evidence for the average campaign effect. No causal inference about bank customers. |
| Forest versus CatBoost at 10% capacity | +0.10 conversions per 1,000 eligible, 95% interval −0.80 to +1.03. | Insufficient evidence to switch. Only 20 conversions among records where the policies disagreed. |
| 20 out-of-time bank batches | Rolling refits captured 594.9 subscribers versus 406.3 with static training, across 2,000 slots. | Prospectively test rolling refits. This exploratory replay overlaps the original holdout. |
| Constrained assignment | MILP increased the predicted objective by 87.28 units. Test advantage per 1,000 was +12.26 [−24.12, +51.20]. | The solver optimizes an assumed objective. Real incremental profit remains unknown. |

## See the results without setup

Download and open BankLift.html in a modern browser. It contains the charts and study summaries and makes no service calls. File previews that disable JavaScript may show a blank page. The optimizer displays 27 precomputed budget, capacity and conversion-value combinations. The profile explorer uses 108 hypothetical profiles. No emails are sent.

## Reproduce from the archive or a Git checkout

Use Linux x86-64, Python 3.12, GNU Make, libgomp and internet access to PyPI and GitHub Releases. Run the following in the project root. On a fresh checkout, first run `sha256sum -c SHA256SUMS`. Rebuilding changes generated files and timings. Checksums check integrity, not authorship. Never unpickle an untrusted model. The pipeline retrains before loading its own artifacts.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
make all
make api
```

Open http://127.0.0.1:8000 for the dashboard, /docs for interactive scoring and planning, /metrics for Prometheus or /health for loaded model names. Use `make demo` separately to open the banking appendix in Streamlit on port 8501. These are local research services without public authentication or rate limiting. Keep them on localhost.

The repository includes the fitted banking and email models for the published study. Training regenerates them. The original UCI ZIP is included. The two email and advertising data files are fetched on first use and verified against SHA-256. For offline execution after dependency installation, place the two exact gzip files in data/ in advance. No private customer files are needed.

| File | Source and verification |
|---|---|
| data/bank.zip | [UCI](https://archive.ics.uci.edu/static/public/222/bank+marketing.zip), inner bank-additional-full.csv SHA-256 in study.py |
| data/hillstorm_no_indices.csv.gz | [Hillstrom mirror](https://github.com/maks-sh/scikit-uplift-data/releases/download/hillstrom-v1/hillstorm_no_indices.csv.gz), keep the mirror’s spelling |
| data/criteo10.csv.gz | [Criteo mirror](https://github.com/maks-sh/scikit-uplift-data/releases/download/criteo-v1/criteo10.csv.gz), 10% sample |

The two mirror checksums are in trial.py. The release files matched the corresponding scikit-uplift checksums. No Hillstrom or Criteo raw data is redistributed here. The data sources retain their respective terms. See the paper and BANKING.md for attribution.

## Where the evidence lives

Make runs the stages in order, even when invoked with parallel jobs. The following modules are independently inspectable.

| Stage | Implementation | Evidence |
|---|---|---|
| Bank study | study.py, report.py | results/validation.json, scores.csv, diagnostic.csv, intervals.csv, reliability.csv, shap.csv, errors.csv, local MLflow under mlruns/ |
| Email selection | trial.py | outputs/selection.json with 14 runs, selected settings, feature order and protocol digest |
| Policy comparison | policy.py | outputs/effects.json, gains.csv, arms.csv, ranking.json, balance.csv, subgroups.json |
| Decision constraints | policy.py, display.py | outputs/allocation.json and scenarios.json |
| Power and robustness | audit.py, sensitivity.py | outputs/precision.json, stratified.json, sensitivity.json, bank_detail.json |
| Historical monitoring | replay.py | outputs/strategies.csv, replay.csv, alarms.json |
| Scale | scale.py | outputs/scale.json |
| Service and UI | service.py, ui/main.tsx | Local FastAPI, React and Plotly interface |
| Regression | verify.py, test_study.py, test_decisions.py | Reference values, 31 pytest cases including property-based solver checks |

The bank grid selects within each family on validation Lift@10%. The email grid selects using validation DR gain at 10% only. The test shortlists are fixed before evaluating policy outcomes. Random seeds are 42 for the bank and 819 for the trial. Source order is preserved for banking. The trial uses an assignment-stratified split. The primary bootstrap resamples paired contributions conditional on the fitted policies. An assignment-stratified resampling check and unadjusted contrasts are additional diagnostics. The protocol is a local analysis plan, not third-party preregistration.

`make verify` checks the causal and replay summaries against reference.json with absolute and relative tolerances of 1e-6. The banking script separately guards its narrative. Timing and memory statistics are machine-dependent. Keep the published reference frozen. For a new experiment use a separate results directory and write a new interpretation. The existing paper and dashboard are release snapshots. CI is configured to exercise the study, tests and UI build. Hosted Actions and Docker were not executed here.

## Optional interface and paper rebuild

Run after make all. Use Node 22 or compatible, npm and the locked UI packages.

```bash
npm ci --prefix ui
python build.py
python paper.py
python -m venv .browser
.browser/bin/pip install playwright
.browser/bin/python -m playwright install chromium
.browser/bin/python browser_test.py
.browser/bin/python print_paper.py
.browser/bin/python walkthrough.py
```

The last step needs ffmpeg with libx264. CHROME can point to an existing Chromium executable. Browser checks cover each tab and change controls at desktop and mobile widths. The release paper combines verified tables with authored interpretation and reference timings. The video is a silent walkthrough of rendered interface states.

## Local API and operations

```bash
curl -s http://127.0.0.1:8000/score -H 'Content-Type: application/json' \
  -d '{"recency":4,"history":250,"mens":1,"womens":1,"newbie":0,"zip_code":"Urban","channel":"Web"}'
```

POST /plan accepts profiles, budget, limit, per_group and value. Each profile is one distinct eligible record. Cost assumptions use purchase-history groups and apply no actual communication. Supply deduplicated inputs. No cross-batch frequency capping is possible without stable identifiers. The /score results are magnitudes from two independently fitted models. Never interpret a profile estimate as an observed individual causal effect.

Use a separate optional environment for load testing and Evidently. Stop the API before ops/check.sh, which launches its own loopback server. Keep the main environment active for uvicorn and psycopg2.

```bash
python3.12 -m venv .monitor
.monitor/bin/pip install -r ops/requirements.txt
MONITOR=.monitor/bin bash ops/check.sh
.monitor/bin/python ops/postgres_test.py
```

The PostgreSQL smoke test uses a transient local Linux cluster, needs a non-root account and port 54819. Set BANKLIFT_DB to a PostgreSQL connection URI to persist operation time, name and batch count. Raw requests are not logged to that table. Optional Compose runs the API with an isolated database. Use a fresh local alphanumeric DB_PASSWORD and run `docker compose up --build`. The Docker build trains models, verifies checksums and runs tests. Without PostgreSQL use `docker build -t banklift .` and `docker run --rm -p 127.0.0.1:8000:8000 banklift`.

## Boundaries and warnings

This is a research prototype. It lacks production controls for access, consent, audit retention, monitoring response and fairness. Neither historical sample establishes current German market performance. The toolkit reports some dependency deprecations, including an ignored SciPy optimizer display option. The fitted models completed without a convergence failure. The optional Evidently diagnostic encounters undefined correlations on constant historical fields. The primary drift gate uses a separate score histogram. Artificial score shifts test sensitivity only. Historical alarm truth is unknown.

The source includes third-party UI notices in ui/licenses. The study paper explains estimator units, multiple comparisons, recovery limits and prospective design. In an interview, start with the difference between selecting likely subscribers and causing additional purchases.
