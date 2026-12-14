"""Descriptive workload only. No causal inference on the Criteo sample."""

import resource
import time

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score

from trial import S, asset, logit, pred, write


def run():
    path = asset(1)
    start = time.perf_counter()
    d = pl.read_csv(path)
    cols = [f"f{i}" for i in range(12)]
    assert sum(d.null_count().row(0)) == 0
    x = d.select(cols).to_numpy()
    y = d["visit"].to_numpy()
    idx = np.random.default_rng(S).permutation(len(y))
    a, b = idx[: int(0.8 * len(y))], idx[int(0.8 * len(y)) :]
    prep = time.perf_counter() - start
    start = time.perf_counter()
    m = logit().fit(x[a], y[a])
    fit = time.perf_counter() - start
    elapsed = []
    for _ in range(11):
        start = time.perf_counter()
        p = pred(m, x[b])
        elapsed.append(time.perf_counter() - start)
    write(
        "scale.json",
        dict(
            rows=len(y),
            test=len(b),
            treated=d["treatment"].mean(),
            prevalence=y[b].mean(),
            ap=average_precision_score(y[b], p),
            read_seconds=prep,
            fit_seconds=fit,
            records_sec=len(b) / np.median(elapsed[1:]),
            peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            arms=d.group_by("treatment")
            .agg(pl.len(), pl.col("visit").mean(), pl.col("exposure").mean())
            .sort("treatment")
            .to_dicts(),
        ),
    )


if __name__ == "__main__":
    run()
