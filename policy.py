"""Frozen ranking comparisons on a disjoint randomized test split."""

import json

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from trial import R, S, dr, logit, names, pair, pred, score, topweights, trial, write


def interval(a):
    rng = np.random.default_rng(S)
    boots = np.concatenate(
        [a[rng.integers(len(a), size=(40, len(a)))].mean(axis=1) for _ in range(50)]
    )
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(estimate=a.mean(), low=lo, high=hi)


def allocate(gain, cost, groups, budget, limit, per_group, value=50):
    # Costs and value are scenario assumptions, expressed in the same units.
    net = gain * value - cost
    mat = np.vstack(
        [cost, np.ones(len(cost)), *[groups == g for g in np.unique(groups)]]
    )
    cap = np.array([budget, limit] + [per_group] * (len(mat) - 2))
    # Within each cost stratum the best k records form a sorted prefix.
    # An integer prefix length and a continuous payoff per stratum suffice.
    classes = np.unique(groups)
    idx = [np.flatnonzero(groups == g) for g in classes]
    assert all(np.ptp(cost[i]) == 0 for i in idx)
    ids = [i[np.argsort(-net[i], kind="stable")][:per_group] for i in idx]
    m = len(ids)
    eye = np.eye(2 * m)
    rows = [
        np.r_[[cost[i[0]] for i in ids], np.zeros(m)],
        np.r_[np.ones(m), np.zeros(m)],
    ]
    rhs = [budget, limit]
    for j, i in enumerate(ids):
        # Concave cumulative gain lies below each linear segment extended.
        for p, (slope, total) in enumerate(zip(net[i], np.cumsum(net[i])), 1):
            rows.append(eye[m + j] - slope * eye[j])
            rhs.append(total - p * slope)
    ans = milp(
        np.r_[np.zeros(m), -np.ones(m)],
        integrality=np.r_[np.ones(m), np.zeros(m)],
        bounds=Bounds(0, np.r_[[len(i) for i in ids], np.full(m, np.inf)]),
        constraints=LinearConstraint(rows, -np.inf, rhs),
        options={"mip_rel_gap": 1e-8, "time_limit": 30},
    )
    if not ans.success:
        raise RuntimeError(ans.message)
    w = np.zeros(len(net))
    for j, i in enumerate(ids):
        w[i[: round(ans.x[j])]] = 1
    greedy = np.zeros(len(w))
    left = cap.astype(float)
    for i in np.argsort(-net, kind="stable"):
        if net[i] > 0 and (left + 1e-8 >= mat[:, i]).all():
            greedy[i] = 1
            left -= mat[:, i]
    assert (mat @ w <= cap + 1e-6).all() and w @ net >= greedy @ net - 1e-5
    return w, greedy


def evaluate():
    selected = json.loads((R / "selection.json").read_text())
    u, b = selected["uplift"], selected["response"]
    d, f, t, tr, va, h = trial()
    x = f.values.astype(float)
    ranks = {k: score(k, joblib.load("data/" + k + ".joblib"), x[h]) for k in names}
    assert all(v.shape == (len(h),) and np.isfinite(v).all() for v in ranks.values())
    w = {k: topweights(v, 0.1) for k, v in ranks.items()}
    w["Random"] = np.full(len(h), 0.1)
    w["All"] = np.ones(len(h))
    group = d.channel.values[h]
    cost = np.array(
        [{"Web": 0.04, "Phone": 0.10, "Multichannel": 0.07}[g] for g in group]
    )
    opt, greedy = allocate(ranks[u], cost, group, 100, 1920, 850)
    out = {}
    curves = []
    metrics = []
    checks = []
    for col in f:
        a = f[col].values[t == 1]
        v = f[col].values[t == 0]
        checks.append(
            dict(
                feature=col,
                smd=(a.mean() - v.mean()) / np.sqrt((np.var(a) + np.var(v)) / 2),
            )
        )
    pd.DataFrame(checks).to_csv(R / "balance.csv", index=False)
    for endpoint in ["conversion", "visit", "spend"]:
        y = d[endpoint].values
        fn = (
            logit
            if endpoint != "spend"
            else lambda: make_pipeline(StandardScaler(), Ridge(alpha=10))
        )
        a, c = pair(fn, x[tr], t[tr], y[tr])
        predict = pred if endpoint != "spend" else lambda m, v: m.predict(v)
        z = dr(y[h], t[h], predict(a, x[h]), predict(c, x[h]))
        ipw = dr(y[h], t[h], 0.0, 0.0)
        rows = []
        for k, r in {
            **w,
            "uplift minus response": w[u] - w[b],
            "uplift minus random": w[u] - w["Random"],
        }.items():
            rows.append(
                dict(policy=k, **interval(1000 * r * z), ipw=1000 * np.mean(r * ipw))
            )
        out[endpoint] = rows
        if endpoint != "conversion":
            continue
        write(
            "allocation.json",
            [
                dict(
                    method=k,
                    n=int(r.sum()),
                    cost=r @ cost,
                    predicted_net=r @ (50 * ranks[u] - cost),
                    **interval(1000 * r * (50 * z - cost)),
                )
                for k, r in [
                    ("MILP", opt),
                    ("Greedy", greedy),
                    ("Difference", opt - greedy),
                ]
            ],
        )
        for k, s in ranks.items():
            qs = np.arange(0, 101) / 100
            gain = (
                np.array([0] + [np.mean(z * topweights(s, q)) for q in qs[1:]]) * 1000
            )
            metrics.append(
                dict(
                    model=k,
                    auuc=np.trapezoid(gain, qs),
                    qini=np.trapezoid(gain - qs * gain[-1], qs),
                    uplift10=gain[10] / 100,
                )
            )
            for i, g in enumerate(gain):
                curves.append(dict(model=k, share=i, gain=g, random=i * gain[-1] / 100))
        groups = []
        for g in np.unique(group):
            mask = group == g
            groups.append(
                dict(
                    channel=g,
                    n=int(mask.sum()),
                    share=w[u][mask].mean(),
                    **interval(1000 * ((w[u] - w[b]) * z)[mask]),
                )
            )
        write("subgroups.json", groups)
        pd.DataFrame(
            dict(
                row=h,
                assignment=t[h],
                outcome=y[h],
                dr=z,
                ipw=ipw,
                optimized=opt,
                **ranks,
            )
        ).to_parquet("data/test.parquet", index=False)

    write("effects.json", out)
    write("ranking.json", metrics)
    pd.DataFrame(curves).to_csv(R / "gains.csv", index=False)
    pd.concat(
        [
            d.iloc[i]
            .groupby("segment")
            .agg(
                n=("conversion", "size"),
                events=("conversion", "sum"),
                rate=("conversion", "mean"),
                visits=("visit", "mean"),
                spend=("spend", "mean"),
            )
            .assign(split=k)
            for k, i in [("train", tr), ("validation", va), ("test", h)]
        ]
    ).to_csv(R / "arms.csv")
    print(u, b, out["conversion"][-2:])


if __name__ == "__main__":
    evaluate()
