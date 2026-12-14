"""Assignment-only partitioning and prospective selection. No test scoring here."""

import hashlib
import json
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from study import topweights

R = Path("outputs")
R.mkdir(exist_ok=True)
S = 819
E = 2 / 3
names = ["Logistic", "CatBoost", "S", "T", "X", "Forest", "DR"]
assets = {
    "hillstrom-v1/hillstorm_no_indices.csv.gz": "bab6578f60db5d792f1c2372c502f029152a5249cf5ea84390f3b7f885d7234f",
    "criteo-v1/criteo10.csv.gz": "020cfae1dab2ab02fa3d0cea89eccbc6f1e8ad32de43afbe142fbce4aa8f8b44",
}


def asset(i):
    key = list(assets)[i]
    p = Path("data") / Path(key).name
    if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() == assets[key]:
        return p

    p.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=p.parent) as tmp:
        download = Path(tmp) / p.name
        urllib.request.urlretrieve(
            "https://github.com/maks-sh/scikit-uplift-data/releases/download/" + key,
            download,
        )
        if hashlib.sha256(download.read_bytes()).hexdigest() != assets[key]:
            raise ValueError(f"Checksum mismatch for {p.name}")
        download.replace(p)
    return p


def write(name, d):
    (R / name).write_text(
        json.dumps(d, indent=2, default=lambda v: v.item(), allow_nan=False)
    )


def trial():
    import pandera.pandas as pa

    d = pd.read_csv(asset(0))
    pa.DataFrameSchema(
        {
            "segment": pa.Column(
                str, pa.Check.isin(["No E-Mail", "Mens E-Mail", "Womens E-Mail"])
            ),
            "conversion": pa.Column(int, pa.Check.isin([0, 1])),
            "visit": pa.Column(int, pa.Check.isin([0, 1])),
            "spend": pa.Column(float, pa.Check.ge(0)),
        }
    ).validate(d)
    assert len(d) == 64000 and not d.isna().any().any()
    f = pd.get_dummies(
        d[["recency", "history", "mens", "womens", "zip_code", "newbie", "channel"]],
        dtype=float,
    )
    t = (d.segment != "No E-Mail").values.astype(int)
    tr, r = train_test_split(
        np.arange(len(d)), train_size=0.5, stratify=d.segment, random_state=S
    )
    va, te = train_test_split(
        r, train_size=12800, stratify=d.segment.iloc[r], random_state=S
    )
    return d, f, t, tr, va, te


def dr(y, t, a, b):
    return b - a + t * (y - b) / E - (1 - t) * (y - a) / (1 - E)


def logit(c=0.1):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=500))


def pred(m, x):
    return m.predict_proba(x)[:, 1]


def pair(fn, x, t, y):
    return [fn().fit(x[t == i], y[t == i]) for i in [0, 1]]


def score(k, m, x):
    if k in names[:2]:
        return pred(m, x)
    if k == "S":
        return pred(m, np.c_[x, np.ones(len(x))]) - pred(m, np.c_[x, np.zeros(len(x))])
    if k == "T":
        return pred(m[1], x) - pred(m[0], x)
    if k == "X":
        return E * m[0].predict(x) + (1 - E) * m[1].predict(x)
    if k == "Forest":
        return m.effect(x).ravel()
    return m.predict(x)


def fit(k, j, x, t, y, z):
    from econml.dml import CausalForestDML

    def cat():
        return CatBoostClassifier(
            depth=[3, 5][j],
            iterations=160,
            learning_rate=0.05,
            random_seed=S,
            thread_count=2,
            verbose=False,
            allow_writing_files=False,
        )

    def tree():
        return ExtraTreesRegressor(
            n_estimators=100, min_samples_leaf=[100, 400][j], random_state=S, n_jobs=1
        )

    if k == "Logistic":
        return logit([0.01, 1][j]).fit(x[t == 1], y[t == 1])
    if k == "CatBoost":
        return cat().fit(x[t == 1], y[t == 1])
    if k == "S":
        return cat().fit(np.c_[x, t], y)
    if k == "T":
        return pair(cat, x, t, y)
    if k == "X":
        a, b = pair(cat, x, t, y)
        return [
            tree().fit(x[t == 0], pred(b, x[t == 0]) - y[t == 0]),
            tree().fit(x[t == 1], y[t == 1] - pred(a, x[t == 1])),
        ]
    if k == "Forest":
        return CausalForestDML(
            model_y=logit(),
            model_t=logit(),
            discrete_treatment=True,
            discrete_outcome=True,
            n_estimators=100,
            min_samples_leaf=[80, 300][j],
            max_depth=8,
            cv=3,
            random_state=S,
            n_jobs=2,
            inference=False,
        ).fit(y, t, X=x)
    return tree().fit(x, z)


def train():
    d, f, t, tr, va, _ = trial()
    x = f.values.astype(float)
    y = d.conversion.values
    z = np.zeros(len(d))
    for a, b in StratifiedKFold(4, shuffle=True, random_state=S).split(tr, t[tr]):
        i, h = tr[a], tr[b]
        u, v = pair(logit, x[i], t[i], y[i])
        z[h] = dr(y[h], t[h], pred(u, x[h]), pred(v, x[h]))
    nuisance = pair(logit, x[tr], t[tr], y[tr])
    val = dr(y[va], t[va], *[pred(m, x[va]) for m in nuisance])
    result = []
    winners = {}
    for k in names:
        best = -np.inf
        for j in [0, 1]:
            m = fit(k, j, x[tr], t[tr], y[tr], z[tr])
            s = score(k, m, x[va])
            v = 1000 * np.mean(topweights(s, 0.1) * val)
            result.append(dict(family=k, setting=j, validation=v))
            print(result[-1], flush=True)
            if v > best:
                best = v
                winners[k] = dict(value=v, setting=j)
                joblib.dump(m, Path("data") / (k + ".joblib"), compress=3)
    write(
        "selection.json",
        dict(
            response=max(names[:2], key=lambda k: winners[k]["value"]),
            uplift=max(names[2:], key=lambda k: winners[k]["value"]),
            winners=winners,
            trials=result,
            features=list(f.columns),
            protocol=hashlib.sha256(Path("PROTOCOL.md").read_bytes()).hexdigest(),
        ),
    )


if __name__ == "__main__":
    train()
