"""Exploratory assignment-stratified check and direct arm contrasts."""

import numpy as np
import pandas as pd

from trial import topweights, trial, write


def run():
    d, _, _, _, _, ix = trial()
    f = pd.read_parquet("data/test.parquet")
    assert np.array_equal(f.row, ix)
    a, b = [topweights(f[k].values, 0.1) for k in ("Forest", "CatBoost")]
    values = 1000 * f.dr.values * (a - b)
    rng = np.random.default_rng(108)
    boot = np.zeros(2000)
    for k in sorted(d.segment.unique()):
        v = values[d.segment.values[ix] == k]
        for j in range(0, 2000, 50):
            boot[j : j + 50] += v[rng.integers(len(v), size=(50, len(v)))].sum(
                axis=1
            ) / len(f)
    rates = []
    for w in [a, b, np.ones(len(f))]:
        treated = f.outcome[(w > 0) & (f.assignment == 1)]
        ctrl = f.outcome[(w > 0) & (f.assignment == 0)]
        rates.append(
            dict(
                treated=len(treated),
                events=int(treated.sum()),
                controls=len(ctrl),
                control_events=int(ctrl.sum()),
                gain=1000 * w.mean() * (treated.mean() - ctrl.mean()),
            )
        )
    write(
        "stratified.json",
        dict(bounds=np.percentile(boot, [2.5, 97.5]).tolist(), direct=rates),
    )


if __name__ == "__main__":
    run()
