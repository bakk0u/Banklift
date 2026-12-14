"""Generate self-contained report and exploratory history-rule comparison."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from study import C, D, R, S, read, save, targeting

df = pd.read_csv(R / "predictions.csv", float_precision="round_trip")
df["History"] = (read().iloc[D:].poutcome == "success").to_numpy(float)
y = df.label.values
n = len(y)
unc = []
for size in C["block_sizes"]:
    rng = np.random.default_rng(S)
    ds = []
    a, b = df.Logistic.values, df.History.values
    for _ in range(C["resamples"]):
        idx = (
            (rng.integers(n, size=(n + size - 1) // size)[:, None] + np.arange(size))
            % n
        ).ravel()[:n]
        ds.append(targeting(y[idx], a[idx])["lift"] - targeting(y[idx], b[idx])["lift"])
    unc.append(
        dict(block=size, low=np.percentile(ds, 2.5), high=np.percentile(ds, 97.5))
    )
save(unc, "exploratory_intervals.json")
curves = []
for q in range(5, 51):
    for k in ["Logistic", "History", "CatBoost", "Random"]:
        p = df[k].values
        curves.append(
            dict(
                capacity=q,
                model=k,
                selected=int(n * q / 100),
                **targeting(y, p, q / 100),
            )
        )
pd.DataFrame(curves).to_csv(R / "capacity.csv", index=False)
# The prose describes the published experiment only.
reference = pd.read_csv("reference_scores.csv")
current = pd.read_csv(R / "scores.csv")
if not np.allclose(reference.iloc[:, 1:], current.iloc[:, 1:], atol=1e-6):
    (R / "BankLift.html").unlink(missing_ok=True)
    raise SystemExit(
        "Results differ from the published study. Review the CSVs and update the narrative before regenerating HTML."
    )
html = (
    Path("template.html")
    .read_text()
    .replace("DATA_HERE", json.dumps(curves))
    .replace("BOUNDS_HERE", f"{unc[0]['low']:+.3f} to {unc[0]['high']:+.3f}")
)
(R / "BankLift.html").write_text(html)
