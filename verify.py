"""Fail closed if published study and regenerated results diverge materially."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


def snapshot():
    r = Path("outputs")
    out = {}
    for name in [
        "stratified",
        "allocation",
        "effects",
        "alarms",
        "sensitivity",
        "precision",
        "ranking",
        "bank_detail",
        "subgroups",
        "selection",
        "scenarios",
        "profiles",
        "scale",
    ]:
        d = json.loads((r / (name + ".json")).read_text())
        if name == "scale":
            d = {
                k: v
                for k, v in d.items()
                if k not in ["peak_mib", "fit_seconds", "read_seconds", "records_sec"]
            }
        out[name] = d
    for name in ["strategies", "replay", "gains", "arms", "balance"]:
        out[name] = json.loads(
            pd.read_csv(r / (name + ".csv"))
            .drop(columns=["seconds"], errors="ignore")
            .to_json(orient="records")
        )
    return out


def compare(a, b, path="study"):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for k in a:
            compare(a[k], b[k], path + "/" + k)
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, path + "/" + str(i))
    elif isinstance(a, float):
        assert np.isclose(a, b, atol=1e-6, rtol=1e-6), (path, a, b)
    else:
        assert a == b, (path, a, b)


def verify():
    compare(json.loads(Path("reference.json").read_text()), snapshot())
    print("Reference decisions, effects, curves, scenarios and replay verified")


if __name__ == "__main__":
    verify()
