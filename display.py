"""Assemble offline optimizer scenarios and synthetic profile perturbations."""

import json

import numpy as np
import pandas as pd

from policy import allocate
from service import Profile, infer
from trial import R, trial, write


def run():
    f = pd.read_parquet("data/test.parquet")
    s = json.loads((R / "selection.json").read_text())
    g = f[s["uplift"]].values
    d, *_, h = trial()
    group = d.channel.values[h]
    cost = np.array(
        [{"Web": 0.04, "Phone": 0.10, "Multichannel": 0.07}[k] for k in group]
    )
    rows = []
    for budget in [50, 100, 150]:
        for limit in [960, 1920, 3840]:
            for value in [10, 50, 100]:
                opt, greedy = allocate(g, cost, group, budget, limit, 850, value)
                for k, r in [("MILP", opt), ("Greedy", greedy)]:
                    rows.append(
                        dict(
                            method=k,
                            budget=budget,
                            limit=limit,
                            value=value,
                            n=int(r.sum()),
                            cost=r @ cost,
                            forecast=r @ (g * value - cost),
                            estimate=r @ (f.dr.values * value - cost),
                        )
                    )
    write("scenarios.json", rows)
    profiles = [
        Profile(
            recency=r,
            history=v,
            mens=1,
            womens=1,
            newbie=0,
            zip_code="Urban",
            channel=c,
        )
        for c in ["Web", "Phone", "Multichannel"]
        for r in range(1, 13)
        for v in [50, 250, 750]
    ]
    a, b = infer(profiles)
    write(
        "profiles.json",
        [
            dict(**p.model_dump(), response=x, effect=y)
            for p, x, y in zip(profiles, a, b)
        ],
    )


if __name__ == "__main__":
    run()
