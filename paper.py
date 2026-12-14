"""Generate the reference paper after checking all frozen results."""

import json
from pathlib import Path

import pandas as pd

from verify import verify

verify()


def load(k):
    return json.loads(Path("outputs/" + k + ".json").read_text())


def csv(k):
    return pd.read_csv("outputs/" + k + ".csv")


def table(head, rows):
    return (
        "<table><tr>"
        + "".join("<th>" + v + "</th>" for v in head.split("|"))
        + "</tr>"
        + "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows)
        + "</table>"
    )


def bars(rows, maximum):
    return (
        '<div class="bars">'
        + "".join(
            f'<div class="bar">{n}<div><i style="width:{v / maximum * 100:.3f}%"></i></div><b>{v:.2f}</b></div>'
            for n, v in rows
        )
        + "</div>"
    )


def p(text):
    return "<p>" + text + "</p>"


def h(text):
    return "<h2>" + text + "</h2>"


def note(text):
    return "<aside>" + text + "</aside>"


def eq(text):
    return '<div class="eq">' + text + "</div>"


def ci(v):
    return f"{v['low']:+.2f} to {v['high']:+.2f}"


def line(rows, xlabel, unit):
    series = list(rows.values())
    lo = min(0, min(map(min, series)))
    hi = max(map(max, series)) * 1.08
    content = ""
    for i in range(5):
        y = 185 - 40 * i
        content += f'<path d="M50 {y}H650" stroke="#d7e5df"/><text x="40" y="{y + 4}" text-anchor="end">{lo + (hi - lo) * i / 4:.2f}</text>'
    for j, (k, ys) in enumerate(rows.items()):
        c = ["#007c68", "#d16a2a", "#514ca0"][j]
        coords = " ".join(
            f"{50 + i * 600 / (len(ys) - 1):.1f},{185 - 160 * (v - lo) / (hi - lo):.1f}"
            for i, v in enumerate(ys)
        )
        content += f'<polyline points="{coords}" fill="none" stroke="{c}" stroke-width="2.6"/><text x="{55 + 208 * j}" y="222" fill="{c}" font-weight="bold">{k}</text>'
    return (
        "<small>"
        + unit
        + '</small><svg viewBox="0 0 680 235">'
        + content
        + '</svg><div class="sub">'
        + xlabel
        + "</div>"
    )


pages = []


def page(section, title, body):
    pages.append((section, title, body))


page(
    "Executive findings",
    "Who should receive the next offer?",
    '<div class="by">Anas Bakkoury · TU Darmstadt &nbsp; / &nbsp; BankLift 2.0</div>'
    + note(
        "A simple history rule nearly matched the bank model. In a separate randomized retail trial, email increased conversions on average, but the causal model did not show a reliable targeting advantage."
    )
    + h("Banking · Whom can we identify?")
    + p(
        "With room for 617 contacts among 6,178 records, logistic regression captured 436 historical subscribers. Prioritizing previous successes would capture about 432. The difference is compatible with sampling variation."
    )
    + bars(
        [
            ("Logistic", 436),
            ("Prior success", 432.06),
            ("CatBoost", 368.6),
            ("Random", 237.29),
        ],
        500,
    )
    + h("Retail email · What would change because of contact?")
    + p(
        "On 19,200 randomized test records, assigning everyone to email rather than no email was estimated to add 4.51 conversions per 1,000. At a 10% cap, the causal forest’s advantage over a response model was +0.10 per 1,000, with a 95% interval from −0.80 to +1.03."
    )
    + h("Recommendation")
    + p(
        "Carry the low-cost history rule forward as a banking benchmark. Run a prospective test before replacing a response model with uplift targeting. Keep the two findings separate. The retail trial does not identify a causal effect for banking clients."
    ),
)
page(
    "Design & data",
    "Three datasets, three different claims",
    table(
        "Source|Records|Use|Evidence",
        [
            ["UCI Bank Marketing", "41,188", "Rank subscribers", "Observational"],
            ["Hillstrom", "64,000", "Estimate policy effects", "Random assignment"],
            ["Criteo sample", "1,397,960", "Exercise the pipeline", "Scale only"],
        ],
    )
    + h("Bank marketing")
    + p(
        "The ordered Portuguese records run from May 2008 to November 2010. The unit is a campaign record. We retained 12 exact duplicates because the file contains no stable customer IDs. Repeated customers, label availability and precise dates cannot be reconstructed. Row order is a proxy for time."
    )
    + h("Hillstrom email challenge")
    + p(
        "The experiment assigned customers to one of two email creatives or no email. The study pools the creatives into a single policy that preserves the randomized mix. Assignment probability is 2/3. Outcomes are conversion, visit and spend over the post-campaign observation period. The analysis uses assignment, irrespective of whether the customer opened the message."
    )
    + h("Criteo advertising sample")
    + p(
        "The 10% file has 85% treatment assignment. Exposure is recorded for only 3.60% of the assigned group. Exposure is downstream of assignment. We exclude both from visit prediction and make no causal comparison because the underlying sampling and campaign mix were not independently reconstructed."
    )
    + note(
        "The project does not merge datasets. No customer information or learned coefficients move from one population into another. All monetary assumptions in the optimizer are illustrative."
    ),
)
page(
    "Banking / 01",
    "Forecast subscriptions before contact",
    table(
        "Partition|Rows|Subscribers|Rate",
        [
            [r.split, f"{r.n:,}", r.positives, f"{100 * r.rate:.2f}%"]
            for r in pd.read_csv("results/splits.csv").itertuples()
        ],
    )
    + h("Leakage controls")
    + p(
        "The model uses age, job, marital status, education, default, housing and loan categories plus prior count, outcome and recency. A separate indicator marks the 999 recency sentinel. Unknown categories remain explicit. Availability of customer attributes is assumed because timestamped snapshots are absent."
    )
    + p(
        "Call duration, final contact count, channel, month, weekday and five macroeconomic indicators are excluded. On forward validation, adding duration raised a fixed CatBoost model’s lift from 1.73× to 3.57×. Shuffled validation gave 1.88× and 6.63×. These splits differ in prevalence and customer mix, so shuffling alone cannot explain the change."
    )
    + h("Model selection")
    + p(
        "Four logistic regularization settings and twelve CatBoost settings competed on validation lift at 10%. The winners used C = 0.01 and depth 4 with learning rate 0.04 over 300 steps. Each was refitted on the first 30,891 records. The next 4,119 fitted a sigmoid to CatBoost margins."
    )
    + eq("Lift(q) = subscription rate in the selected q fraction / overall rate")
    + p(
        "Select the floor of q times the batch size. At a tied cutoff give each tied record the same inclusion probability. Fractional counts are expectations. Only the diagnostic experiment uses call duration."
    ),
)
page(
    "Banking / 02",
    "What the 1.84× lift actually buys",
    table(
        "Ranker|Lift|Recall|AP|ROC AUC|Brier ↓",
        [
            [
                r.model,
                f"{r.lift:.3f}",
                f"{100 * r.recall:.2f}%",
                f"{r.ap:.3f}",
                f"{r.auc:.3f}",
                f"{r.brier:.3f}",
            ]
            for r in pd.read_csv("results/scores.csv").itertuples()
        ],
    )
    + p(
        "Logistic regression captured 436 of 2,376 subscribers. Precision was 70.66%. The 95% interval for lift was 1.66–2.00×. The paired advantage over CatBoost was 0.284 lift units [0.131, 0.391]. AP denotes average precision. The random baseline uses a constant development probability."
    )
    + h("Why the history rule is hard to beat")
    + p(
        "Of the 617 selected records, 566 had a prior success. The historical subscription rate among all 1,171 previous successes was 70.03%. Drawing 617 from them at random would capture 432.06 subscribers on average. The lift difference was +0.017 [−0.073, +0.079]. This rule was introduced after seeing the results, so it requires prospective confirmation."
    )
    + h("Probability calibration failed under shift")
    + p(
        "The calibrated model averaged 12.36% against 38.46% observed. The Brier loss rose by 0.0284 [0.0216, 0.0350]. The fitted sigmoid preserved ordering while moving probabilities downward. For prior successes it predicted 23.75% against 70.03% observed. These probabilities are unsuitable for revenue forecasts."
    )
    + note(
        "Intervals use 1,000 paired circular block resamples of 100 rows with re-ranking. Using 300 rows gives a history contrast of −0.083 to +0.076. Both widths are sensitivity choices, not calendar intervals."
    ),
)
page(
    "Banking / 03",
    "Would periodic refitting help?",
    p(
        "An exploratory replay scores 20 consecutive batches of 1,000 starting at zero-based row 21,188. Each strategy sees labels only through the batch before the immediately preceding one. The final 1,000 earlier labels are withheld at each step. The replay overlaps the original test period and is not independent confirmation."
    )
    + table(
        "Strategy|Captured|Lift|Brier ↓|ECE ↓|Updates",
        [
            [
                r.method,
                f"{r.hits:.1f}",
                f"{r.lift:.2f}",
                f"{r.brier:.3f}",
                f"{r.ece:.3f}",
                r.fits,
            ]
            for r in csv("strategies").itertuples()
        ],
    )
    + h("How the comparison works")
    + p(
        "All strategies use the same logistic specification. Static trains on the first 16,000. Expanding fits all available rows. Rolling fits the latest 8,000. Recalibration maps static logits using 4,000 recent labeled records. Triggered trains only after a score alarm. The windows are design choices, not optimized hyperparameters."
    )
    + p(
        "Within each batch, target 100 records. Pooled lift divides the sum of expected hits by 10% of all subscribers in the replay. Brier and expected calibration error (ECE) are averaged over batches. ECE weights absolute probability gaps by bin frequency across ten equal-width bins."
    )
    + note(
        "Rolling captured about 189 more subscribers than static across 2,000 slots. It used 20 refits. Triggered captured about 103 more with three challenger fits. Refits differ in training history as well as frequency. This comparison does not isolate a unique cause."
    ),
)
r = csv("replay").query("method=='Triggered'")
page(
    "Banking / 04",
    "When should the model change?",
    line(
        {"Observed": 100 * r.rate, "Triggered forecast": 100 * r.score},
        "Batches 1–20 in chronological order · equal spacing",
        "Subscription rate (%)",
    )
    + p(
        "Compare the distribution of frozen model scores against rows 16,000–19,999. Use reference deciles, 0.5 pseudocounts, a population stability index (PSI) threshold of 0.20, a KS statistic and Jensen–Shannon divergence. Only PSI triggers fitting. An 8,000-row challenger must beat the incumbent on Brier loss over the next 1,000 available labels."
    )
    + h("Three alerts, one replacement")
    + p(
        "Batch 11 promoted a challenger. The other alerts retained the incumbent. A score alarm detects a distribution change. It cannot establish that the relationship between inputs and outcomes changed."
    )
    + table(
        "Planted multiplier|Batch alerts|Detected in 5|Mean delay¹",
        [
            [
                r["multiplier"],
                f"{100 * r['batch_alert']:.1f}%",
                f"{100 * r['detected']:.0f}%",
                "—" if r["delay"] is None else f"{r['delay']:.2f}",
            ]
            for r in load("sensitivity")
        ],
    )
    + p(
        "¹ Synthetic stress test only. Resample historical reference scores in 100 runs of five batches, scale and clip at one. First-batch detection counts as zero delay. Delay excludes missed runs. No alarms in 500 stationary batches cannot guarantee zero real false alarms."
    ),
)
page(
    "Randomized trial / 01",
    "Fix the policy before seeing the test",
    p(
        "Primary question. At the same 10% capacity, does a validation-selected uplift model cause more incremental conversions than a validation-selected response model? The internal protocol was written before test scoring. Its checksum is recorded in selection.json. It is not an externally registered protocol."
    )
    + table(
        "Assignment|Train|Validation|Test|Test conversions",
        [
            ["Men’s creative", "10,654", "4,261", "6,392", 76],
            ["Women’s creative", "10,693", "4,278", "6,416", 58],
            ["No email", "10,653", "4,261", "6,392", 38],
        ],
    )
    + h("Assignment and covariates")
    + p(
        "Split 50/20/30 by assignment only with seed 819. Features are recency, prior spend, previous category flags, area, newcomer status and channel. The largest absolute standardized mean difference across pooled treatment and control is below 0.01. This is a balance check, not proof of randomization. Identification relies on the documented experimental design, consistent interventions and no spillovers."
    )
    + h("Seven families, two settings each")
    + p(
        "Response models fit treated customers only. Logistic C is 0.01 or 1. CatBoost uses depth 3 or 5, 160 steps and learning rate 0.05. S adds assignment as a feature. T uses separate trees by arm. X imputes missing effects, fits two Extra Trees regressions and weights control-side effects by 2/3. Their leaf minima are 100 or 400."
    )
    + p(
        "CausalForestDML uses three folds, 100 trees, depth 8, leaf minima 80 or 300 and logistic nuisance models. The DR learner fits Extra Trees to four-fold cross-fitted pseudo-outcomes using known assignment probability. The response and uplift validation winners stay trained on the original 32,000 rows."
    ),
)
page(
    "Randomized trial / 02",
    "Estimate gains over no contact",
    p(
        "Let T represent assignment, Y the recorded outcome, e = 2/3 and m₁ and m₀ the fitted outcome regressions in the assigned and control groups. The doubly robust (DR) pseudo-outcome combines fitted differences with inverse-weighted residuals."
    )
    + eq("Z = m₁ − m₀ + T(Y − m₁)/e − (1 − T)(Y − m₀)/(1 − e)")
    + p(
        "Fit nuisance regressions on training only. Logistic regression handles conversion and visit. Ridge handles spend. For the IPW check, set both regressions to zero. The primary contribution is the difference of the two frozen selection weights multiplied by Z. We report the mean multiplied by 1,000."
    )
    + eq("Gain(π) = 1,000 × mean[π(X) Z]")
    + h("Count the full eligible population")
    + p(
        "A 10% allocation selects 1,920 of 19,200 eligible customers. An estimated gain of 0.66 per 1,000 eligible corresponds to 6.6 per 1,000 contacts. Counting only contacted people would inflate the reported effect by a factor of ten if the denominator were mislabeled."
    )
    + h("Uncertainty and limits")
    + p(
        "The primary percentile interval resamples 19,200 paired record contributions with replacement 2,000 times. It holds training, selected models and shortlist cutoffs fixed. It does not include uncertainty from model selection, future customer populations or a new ranking cutoff. A secondary bootstrap fixes all three assignment counts."
    )
    + note(
        "Only the conversion difference between the two prespecified winners at 10% is primary. Other capacities, endpoints, subgroups, models and budget scenarios are exploratory. Their intervals are pointwise with no multiplicity correction."
    ),
)
eff = load("effects")


def erow(k, policy):
    return next(r for r in eff[k] if r["policy"] == policy)


page(
    "Randomized trial / 03",
    "The message works on average",
    table(
        "Policy|DR gain|95% interval|IPW gain",
        [
            [k, f"{r['estimate']:+.3f}", ci(r), f"{r['ipw']:+.3f}"]
            for k in [
                "All",
                "Random",
                "CatBoost",
                "Forest",
                "uplift minus response",
                "uplift minus random",
            ]
            for r in [erow("conversion", k)]
        ],
    )
    + p(
        "All means email for every eligible record. The other policies use 10% capacity. Random is the expectation over uniform contact. Gains are estimated additional conversions per 1,000 eligible versus no contact. The last two rows compare policies directly."
    )
    + h("Check against raw randomized counts")
    + table(
        "Shortlist|Assigned events|Control events|Direct gain",
        [
            ["Everyone", "134 / 12,808", "38 / 6,392", "4.517"],
            ["Forest", "18 / 1,275", "5 / 645", "0.637"],
            ["CatBoost", "19 / 1,286", "6 / 634", "0.531"],
        ],
    )
    + p(
        "The direct estimator multiplies the observed rate difference inside each shortlist by the selected share and 1,000. It closely follows the adjusted estimates. The assignment-stratified bootstrap gives −0.78 to +0.94 for the policy contrast. IPW gives +0.078 with an interval of −0.86 to +1.02."
    )
    + note(
        "The primary interval, −0.80 to +1.03, includes zero. We cannot show a targeting advantage for the forest. We also cannot conclude that the two policies are equivalent. The evidence for a positive average email effect does not resolve which customers should be prioritized."
    ),
)
g = csv("gains")
page(
    "Randomized trial / 04",
    "Selection depends on the objective",
    line(
        {
            "Forest": g[g.model == "Forest"].gain,
            "CatBoost": g[g.model == "CatBoost"].gain,
            "Random": g[g.model == "Forest"].random,
        },
        "Capacity from 0% to 100% in one-point steps",
        "Additional conversions per 1,000 eligible",
    )
    + table(
        "Family|Validation at 10%|Test at 10%|AUUC|Qini",
        [
            [
                r["model"],
                f"{load('selection')['winners'][r['model']]['value']:.3f}",
                f"{r['uplift10'] * 100:.3f}",
                f"{r['auuc']:.3f}",
                f"{r['qini']:.3f}",
            ]
            for r in load("ranking")
        ],
    )
    + p(
        "AUUC integrates the gain curve over capacity as a fraction. Qini integrates its difference from uniform allocation. These are unnormalized DR-based definitions. Neither area was used to select the primary models. Each curve ends at the all-contact effect."
    )
    + p(
        "Logistic regression had the largest test estimate at 10%. X had the largest integrated gain. Neither was the validation winner in its class. Reporting the best test result as the chosen policy would reward test-set selection."
    ),
)
page(
    "Randomized trial / 05",
    "Only 20 informative purchases",
    p(
        "The two policies shared 1,097 of 1,920 contacts. Each uniquely selected 823. Shared customers cancel in the paired difference, as do customers selected by neither model. Of 172 test conversions, just 20 occurred in the 1,646 records where the policies disagreed. Nonconverters still contribute to the adjusted estimator."
    )
    + h("How large should a follow-up trial be?")
    + eq("Approximate detectable difference = (1.96 + 0.842) × 0.460 = 1.29")
    + p(
        "The empirical standard error of paired gain is 0.460 conversions per 1,000. At two-sided 5% significance and 80% power, detecting a difference of 0.5 per 1,000 would take roughly 127,537 evaluation records. A difference of 1.0 would take roughly 31,885. These planning estimates assume the same variance, fixed policies and assignment design. Recalculate before a new campaign."
    )
    + h("Secondary outcomes and concentration")
    + table(
        "Forest minus CatBoost|Estimate per 1,000|95% interval",
        [
            [k, f"{r['estimate']:+.3f}", ci(r)]
            for k in ["visit", "spend"]
            for r in [erow(k, "uplift minus response")]
        ],
    )
    + p(
        "The forest selected 34.4% of customers with multichannel histories, compared with 6.8% of phone and 6.6% of web histories. Every subgroup contrast spans zero. Channel history is not the delivery mechanism. All treated customers were assigned email. Concentration warrants a review of eligibility and fairness before deployment."
    )
    + note(
        "A fitted individual effect is a conditional estimate. The trial never reveals both potential outcomes for a single customer."
    ),
)
page(
    "Allocation",
    "A better objective is not proof of profit",
    p(
        "Treat a conversion as worth 50 illustrative units. Contact costs are 0.04, 0.10 and 0.07 for web, phone and multichannel histories. These costs are invented scenarios. There are no observed delivery costs. Limit spending to 100 units, select at most 1,920 customers, cap each history group at 850 and select each record at most once."
    )
    + eq("Maximize Σ xᵢ (50 × estimated effectᵢ − costᵢ), with binary xᵢ")
    + h("Solve exactly by sorting within groups")
    + p(
        "Within each group, costs are constant. The best k records therefore form a prefix sorted by predicted net value. A mixed-integer program chooses the three integer prefix lengths under the caps. Linear inequalities bound each payoff by its piecewise-linear cumulative gain. The comparator greedily accepts feasible records in descending net value."
    )
    + table(
        "Method|Selected|Cost|Predicted total|Test net / 1,000",
        [
            [
                r["method"],
                r["n"],
                f"{r['cost']:.2f}",
                f"{r['predicted_net']:.2f}",
                f"{r['estimate']:.2f}",
            ]
            for r in load("allocation")
        ],
    )
    + p(
        "MILP raises the modeled objective by 87.28 units. Held-out net is 1,000 times mean selected DR gain times value less selected costs. The estimated difference is +12.26 per 1,000 [−24.12, +51.20]. The forecast totals and normalized test estimates use different denominators."
    )
    + note(
        "The dashboard recalculates displays from 27 precomputed combinations. It must not be used to pick a winning scenario on these test outcomes. Longitudinal contact-frequency caps require customer identifiers and histories that the trial does not supply."
    ),
)
page(
    "Engineering & audit",
    "What the implementation verifies",
    h("Data, models and services")
    + p(
        "DuckDB preserves bank order in Parquet. Pandera checks trial fields. Each source is checksummed. MLflow records bank trials and the causal study saves every validation score in JSON. The local FastAPI service scores synthetic profiles, optimizes batches, exposes Prometheus metrics and optionally writes aggregate operation counts to PostgreSQL."
    )
    + h("Scale experiment")
    + p(
        "Polars read the Criteo sample. Standardized logistic regression used only f0 through f11, with a seeded random 80/20 split. On 279,592 held-out records, average precision was 0.483 against 0.047 visit prevalence. A warm vectorized run scored about 5.91 million rows per second, excluding loading and HTTP. Peak process memory was about 879 MiB. This measures batch scoring on this host only."
    )
    + h("Serving and monitoring")
    + p(
        "In a 15-second local Locust run, four users made 544 successful single-profile calls, with zero failures and P95 latency of 52 ms. This is a smoke test. It excludes network deployment and database logging. A separate PostgreSQL test wrote and read an operation. The browser checks exercised six screens at 390 and 1,380 pixels."
    )
    + p(
        "Evidently flagged all four monitored banking fields between the reference and final windows. Two history fields are constant in the reference region, making some correlations undefined. The separate PSI replay is the actual decision rule. No hosted deployment, production service level or live retraining is claimed."
    )
    + note(
        "Two Python environments agreed on the primary analysis. Timing, memory use and last-digit floating-point differences can vary. The regression suite checks policy totals and compares the optimizer with exhaustive search on small cases."
    ),
)
page(
    "Decision memo & references",
    "What to do with the evidence",
    h("1 · Bank targeting")
    + p(
        "Use the history rule as the benchmark in a new chronological period. Compare the same weekly capacity across customers who are eligible for contact. Retain the rolling model as a challenger. The existing study identifies historical subscribers and cannot demonstrate additional subscriptions caused by outreach."
    )
    + h("2 · Retail email")
    + p(
        "Keep the validation winner fixed. Specify the minimum economically relevant difference, repeat the randomized assignment with a fresh evaluation cohort and monitor unsubscribe rates as well as sales. Do not select a model by retrospective spend or gains at another capacity."
    )
    + h("3 · Deployment boundary")
    + p(
        "Real use would need consent and suppression checks, protected-group assessment, monitoring of customer harm, access controls, secure model provenance, verified costs and prospective evaluation. The demo is a local research system. It does not send communications or process live customer data."
    )
    + h("Data and methods")
    + p(
        '<a href="https://doi.org/10.24432/C5K306">Moro, Rita and Cortez · UCI Bank Marketing</a> (CC BY 4.0). Bank features, scores and figures are derived. <a href="https://www.tensorflow.org/datasets/catalog/hillstrom">Kevin Hillstrom · MineThatData email challenge</a>. <a href="https://ailab.criteo.com/criteo-uplift-prediction-dataset/">Criteo AI Lab · Uplift Prediction Dataset</a>. Exact experiment files are retrieved from the <a href="https://github.com/maks-sh/scikit-uplift-data/releases">scikit-uplift data releases</a>.'
    )
    + p(
        "Künzel et al. (2019), Metalearners for estimating heterogeneous treatment effects. Wager and Athey (2018), Estimation and inference of heterogeneous treatment effects using random forests. Dudík, Langford and Li (2011), Doubly robust policy evaluation and learning."
    )
    + note(
        "Reproduce from the source bundle with make all. See PROTOCOL.md for the primary comparison and README.md for environment setup, source hashes and output locations."
    ),
)
css = """@page{size:A4;margin:0}*{box-sizing:border-box}body{margin:0;color:#153640;font:15.5px/1.49 Arial,sans-serif;print-color-adjust:exact}section{width:210mm;height:296.8mm;position:relative;break-after:page;padding:16mm 17mm}section:last-child{break-after:auto}header,footer{display:flex;justify-content:space-between;font:bold 11px monospace;letter-spacing:1.3px;color:#007767;text-transform:uppercase}header{border-top:5px solid #087c68;padding:15px 0 25px}footer{position:absolute;bottom:12mm;left:17mm;right:17mm;border-top:1px solid #aec5bf;padding-top:12px}h1{font-size:35px;line-height:1.08;letter-spacing:-1.1px;margin:5px 0 23px}h2{font-size:20px;margin:22px 0 6px}p{margin:11px 0}aside,.eq{padding:17px 20px;background:#e4f3ec;border-left:4px solid #007867;margin:19px 0}aside{font-weight:600}section:first-child h1{font-size:46px}section:first-child aside,.eq{background:#123d42;color:white;border:0;border-radius:8px}.eq{font-size:16px;text-align:center}table{width:100%;border-collapse:collapse;font-size:14px;margin:16px 0}td,th{text-align:right;border-bottom:1px solid #dfe6e4;padding:8px 6px}th{background:#e5efeb}th:first-child,td:first-child{text-align:left}a,.by{color:#007667}.bar{display:grid;grid-template-columns:125px 1fr 65px;gap:12px;align-items:center;margin:10px 0}.bar div{background:#eff3ef}.bar i{display:block;height:16px;background:#007d68}.bar:nth-child(2) i{background:#d77d36}.bar b{text-align:right}.sub,small{font-size:12px;color:#496469}svg{display:block;font:12px Arial;width:100%}.sub{text-align:center}"""
Path("paper.html").write_text(
    '<!doctype html><meta charset="utf-8"><title>BankLift · Decision study</title><style>'
    + css
    + "</style>"
    + "".join(
        f"<section><header><span>BankLift &nbsp; / &nbsp; 02</span><span>{s}</span></header><h1>{t}</h1>{body}<footer><span>Anas Bakkoury · Decision study</span><span>{i:02} / {len(pages)}</span></footer></section>"
        for i, (s, t, body) in enumerate(pages, 1)
    )
)
