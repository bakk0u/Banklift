"""Additional diagnostics, never used for selection."""

import json

import numpy as np
import pandas as pd

from policy import interval
from trial import R, topweights, write


def run():
    f = pd.read_parquet("data/test.parquet")
    s = json.loads((R / "selection.json").read_text())
    a, b = [topweights(f[k].values, 0.1) for k in (s["uplift"], s["response"])]
    z = f.dr.values * (a - b) * 1000
    se = z.std(ddof=1) / np.sqrt(len(z))
    write(
        "precision.json",
        dict(
            shared=np.minimum(a, b).sum(),
            n=len(f),
            discordant_events=f.outcome[a != b].sum(),
            events=f.outcome.sum(),
            se=se,
            mde=2.802 * se,
            n_for_half=int(np.ceil(len(z) * (2.802 * se / 0.5) ** 2)),
            n_for_one=int(np.ceil(len(z) * (2.802 * se) ** 2)),
            ipw=interval(f.ipw.values * (a - b) * 1000),
            overlap_events=f.outcome[(a > 0) & (b > 0)].sum(),
        ),
    )
    # Exact tied shortlists on the bank campaign and the capacity sensitivity grid.
    from study import D, read

    r = pd.read_csv("results/predictions.csv", float_precision="round_trip")
    success = (read().iloc[D:].poutcome == "success").values
    w = topweights(r.Logistic.values, 0.1)
    write(
        "bank_detail.json",
        dict(
            prior_success_selected=w @ success,
            selected=w.sum(),
            total_success=success.sum(),
            rate=r.label.values[success].mean(),
        ),
    )
    # Known planted drift strengths on the reference distribution.
    from replay import drift
    from study import FEATURES, model, predict

    d = read()
    m = model("Logistic", dict(C=0.01)).fit(
        d[FEATURES].iloc[:16000], d.label.values[:16000]
    )
    ref = predict(m, d[FEATURES].iloc[16000:20000])
    rng = np.random.default_rng(819)
    rows = []
    for mult in [1, 1.05, 1.10, 1.15, 1.25]:
        flags = []
        for _ in range(100):
            batch = rng.choice(ref, (5, 1000))
            flags.append([drift(ref, np.minimum(1, p * mult))[0] > 0.2 for p in batch])
        flags = np.array(flags)
        ok = flags.any(axis=1)
        rows.append(
            dict(
                multiplier=mult,
                batch_alert=flags.mean(),
                detected=ok.mean(),
                delay=flags[ok].argmax(axis=1).mean() if ok.any() else None,
            )
        )
    write("sensitivity.json", rows)


if __name__ == "__main__":
    run()
