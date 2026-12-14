"""Exploratory deployment replay. Each batch scores before seeing its labels."""

import time

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from study import FEATURES, margin, model, predict, read, topweights
from trial import R, write


def drift(ref, now):
    bins = np.unique(np.r_[-np.inf, np.quantile(ref, np.arange(0.1, 1, 0.1)), np.inf])
    a, b = [np.histogram(p, bins)[0] + 0.5 for p in (ref, now)]
    a, b = a / a.sum(), b / b.sum()
    return (
        float((np.log(b / a) * (b - a)).sum()),
        ks_2samp(ref, now, method="asymp").statistic,
        jensenshannon(a, b, base=2) ** 2,
    )


def ece(y, p):
    return sum(abs((p - y)[(p * 10).astype(int) == i].sum()) for i in range(11)) / len(
        y
    )


def run():
    d = read()
    x = d[FEATURES]
    y = d.label.values

    def fit(lo, hi):
        return model("Logistic", dict(C=0.01)).fit(x.iloc[lo:hi], y[lo:hi])

    base = fit(0, 16000)
    static = predict(base, x)
    ref = static[16000:20000]
    live = base
    last = 16000
    rows = []
    for j, h in enumerate(range(21188, len(d), 1000)):
        end = h - 1000
        hi = h + 1000
        psi, ks, js = drift(ref, static[h:hi])
        flag = psi > 0.2
        action = "monitor"
        for method in ["Static", "Expanding", "Rolling", "Recalibrate", "Triggered"]:
            tic = time.perf_counter()
            trained = 0
            if method == "Static":
                p = static[h:hi]
            elif method == "Recalibrate":
                c = LogisticRegression().fit(
                    margin(static[end - 4000 : end]), y[end - 4000 : end]
                )
                p = predict(c, margin(static[h:hi]))
                trained = 1
            elif method == "Triggered":
                if flag:
                    m = fit(end - 9000, end - 1000)
                    trained = 1
                    xx = x.iloc[end - 1000 : end]
                    yy = y[end - 1000 : end]
                    action = "retain"
                    if brier_score_loss(yy, predict(m, xx)) < brier_score_loss(
                        yy, predict(live, xx)
                    ):
                        live = m
                        last = end - 1000
                        action = "promote"
                p = predict(live, x.iloc[h:hi])
            else:
                m = fit(0 if method == "Expanding" else end - 8000, end)
                p = predict(m, x.iloc[h:hi])
                trained = 1
            elapsed = time.perf_counter() - tic
            truth = y[h:hi]
            hits = truth @ topweights(p, 0.1)
            rows.append(
                dict(
                    batch=j + 1,
                    start=h,
                    available_stop=end,
                    method=method,
                    rate=truth.mean(),
                    score=p.mean(),
                    hits=hits,
                    lift=hits / 100 / truth.mean(),
                    brier=brier_score_loss(truth, p),
                    ece=ece(truth, p),
                    psi=psi,
                    ks=ks,
                    js=js,
                    alert=flag,
                    action=action if method == "Triggered" else "",
                    fits=trained,
                    seconds=elapsed,
                    model_stop=last
                    if method == "Triggered"
                    else (16000 if method == "Static" else end),
                )
            )
    f = pd.DataFrame(rows)
    f.to_csv(R / "replay.csv", index=False)
    summary = f.groupby("method").agg(
        hits=("hits", "sum"),
        brier=("brier", "mean"),
        ece=("ece", "mean"),
        fits=("fits", "sum"),
        seconds=("seconds", "sum"),
    )
    summary["lift"] = summary.hits / (0.1 * y[21188:].sum())
    summary.to_csv(R / "strategies.csv")
    # Synthetic sensitivity only. Change point is the first batch after 5 stable draws.
    rng = np.random.default_rng(819)
    delays = []
    false = miss = 0
    for _ in range(100):
        for i in range(5):
            false += int(drift(ref, rng.choice(ref, 1000))[0] > 0.2)
        for i in range(5):
            if drift(ref, np.minimum(1, rng.choice(ref, 1000) * 1.25))[0] > 0.2:
                delays.append(i)
                break
        else:
            miss += 1
    write(
        "alarms.json",
        dict(
            false_per_batch=false / 500,
            missed=miss,
            delay=float(np.mean(delays)) if delays else None,
            n_alert=int(f.alert.sum() / 5),
            promotions=int((f.action == "promote").sum()),
        ),
    )


if __name__ == "__main__":
    run()
