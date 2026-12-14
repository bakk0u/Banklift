"""Reproduce the BankLift experiments from the project root."""

import hashlib
import io
import json
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

C = json.loads(Path("config.json").read_text())
S = C["seed"]
A, B, D = C["cuts"]
R = Path("results")
R.mkdir(exist_ok=True)
URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
SHA = "74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8"
CAT = ["job", "marital", "education", "default", "housing", "loan", "poutcome"]
FEATURES = CAT + ["age", "previous", "prior_recent", "days_since"]
NAMES = ["Random", "Logistic", "CatBoost", "Calibrated"]


def save(obj, name):
    (R / name).write_text(json.dumps(obj, indent=2, default=float) + "\n")


def ingest():
    p = Path("data/bank.zip")
    p.parent.mkdir(exist_ok=True)
    if not p.exists():
        urllib.request.urlretrieve(URL, p)
    with zipfile.ZipFile(p) as z:
        with zipfile.ZipFile(io.BytesIO(z.read("bank-additional.zip"))) as inner:
            raw = inner.read("bank-additional/bank-additional-full.csv")
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("CSV checksum mismatch")
    source = pd.read_csv(io.BytesIO(raw), sep=";")
    assert source.shape == (41188, 21) and not source.isna().any().any()
    assert set(source.y) == {"no", "yes"} and source.age.between(17, 100).all()
    source.insert(0, "idx", np.arange(len(source)))
    with duckdb.connect() as db:
        db.register("source", source)
        db.execute("""COPY (SELECT *, (pdays<>999)::INT prior_recent,
        if(pdays=999,0,pdays) days_since, (y='yes')::INT AS label
        FROM source ORDER BY idx) TO 'data/bank.parquet' (FORMAT PARQUET)""")
        db.sql(
            "select job,count(*) as records,round(avg((y='yes')::int),5) as rate from source where idx<24713 group by job order by records desc"
        ).df().to_csv(R / "training_jobs.csv", index=False)
    save(
        dict(
            url=URL,
            sha256=SHA,
            rows=len(source),
            duplicate_rows=int(source.drop(columns="idx").duplicated().sum()),
            unknowns=(source == "unknown").sum().to_dict(),
        ),
        "audit.json",
    )


def read():
    return duckdb.sql("SELECT * FROM 'data/bank.parquet' ORDER BY idx").df()


def topweights(p, q):
    # Uniform selection among cutoff ties, evaluated in expectation.
    k = max(1, int(len(p) * q))
    t = np.partition(p, -k)[-k]
    above = p > t
    return above.astype(float) + (p == t) * ((k - above.sum()) / (p == t).sum())


def targeting(y, p, q=0.1):
    w = topweights(p, q)
    hits = w @ y
    return dict(
        lift=hits / w.sum() / y.mean(),
        recall=hits / y.sum(),
        precision=hits / w.sum(),
        hits=hits,
    )


def metrics(y, p):
    return dict(
        **targeting(y, p, C["capacity"]),
        ap=average_precision_score(y, p),
        auc=roc_auc_score(y, p),
        brier=brier_score_loss(y, p),
        logloss=log_loss(y, p),
        mean_score=p.mean(),
    )


def model(kind, params):
    if kind == "Logistic":
        return make_pipeline(
            ColumnTransformer(
                [("cat", OneHotEncoder(handle_unknown="ignore"), CAT)],
                remainder=StandardScaler(),
            ),
            LogisticRegression(max_iter=1500, **params),
        )
    return CatBoostClassifier(
        **params,
        cat_features=CAT,
        random_seed=S,
        verbose=False,
        allow_writing_files=False,
        thread_count=3,
        loss_function="Logloss",
    )


def predict(m, x):
    return m.predict_proba(x)[:, 1]


def margin(p):
    p = np.clip(p, 1e-10, 1 - 1e-10)
    return np.log(p / (1 - p)).reshape(-1, 1)


def train():
    import mlflow

    mlflow.set_tracking_uri(Path("mlruns").resolve().as_uri())
    mlflow.set_experiment("BankLift")
    df = read().iloc[:D]
    x = df[FEATURES]
    y = df.label.to_numpy()
    trials = []
    grids = {
        "Logistic": [dict(C=c) for c in C["regularization_C"]],
        "CatBoost": [
            dict(depth=d, learning_rate=r, iterations=i)
            for d in C["depths"]
            for r in C["rates"]
            for i in C["iterations"]
        ],
    }
    best = {}
    for kind, grid in grids.items():
        for params in grid:
            m = model(kind, params).fit(x[:A], y[:A])
            scores = metrics(y[A:B], predict(m, x[A:B]))
            trials.append(dict(kind=kind, params=params, **scores))
            with mlflow.start_run(run_name=kind):
                mlflow.log_params(dict(**params, seed=S, source=SHA))
                mlflow.log_metrics(scores)
            if kind not in best or scores["lift"] > best[kind][0]:
                best[kind] = (scores["lift"], params)
    save(trials, "validation.json")
    bundle = {"base": float(y[:B].mean()), "params": {k: v[1] for k, v in best.items()}}
    for k, (_, params) in best.items():
        bundle[k] = model(k, params).fit(x[:B], y[:B])
    raw = predict(bundle["CatBoost"], x[B:D])
    cal = LogisticRegression(C=1e5).fit(margin(raw), y[B:D])
    bundle["cal"] = cal
    save(
        dict(
            params=bundle["params"],
            slope=cal.coef_[0, 0],
            intercept=cal.intercept_[0],
            config=C,
            features=FEATURES,
            sha256=SHA,
        ),
        "frozen.json",
    )
    # Fixed diagnostic: identical sample sizes, random rows vs future rows.
    diag = []
    for name, (tr, va) in [
        ("Forward", (np.arange(A), np.arange(A, B))),
        ("Shuffled", train_test_split(np.arange(B), train_size=A, random_state=S)),
    ]:
        for leak in [False, True]:
            z = df[FEATURES + (["duration"] if leak else [])]
            m = model(
                "CatBoost", dict(depth=5, learning_rate=0.08, iterations=150)
            ).fit(z.iloc[tr], y[tr])
            diag.append(
                dict(
                    split=name,
                    duration=leak,
                    rate=y[va].mean(),
                    **metrics(y[va], predict(m, z.iloc[va])),
                )
            )
    pd.DataFrame(diag).to_csv(R / "diagnostic.csv", index=False)
    joblib.dump(bundle, "data/model.joblib")
    print((R / "frozen.json").read_text())


def intervals(y, preds):
    out = []
    n = len(y)
    for size in C["block_sizes"]:
        rng = np.random.default_rng(S)
        samples = []
        for _ in range(C["resamples"]):
            starts = rng.integers(n, size=(n + size - 1) // size)
            idx = ((starts[:, None] + np.arange(size)) % n).ravel()[:n]
            yy = y[idx]
            a, b, c = [preds[k][idx] for k in NAMES[1:]]
            la = targeting(yy, a)["lift"]
            lb = targeting(yy, b)["lift"]
            samples.append([la, lb, lb - la, np.mean((c - yy) ** 2 - (b - yy) ** 2)])
        for k, bounds in zip(
            [
                "Logistic lift",
                "CatBoost lift",
                "CatBoost minus logistic lift",
                "Calibrated minus raw Brier",
            ],
            np.percentile(samples, [2.5, 97.5], axis=0).T,
        ):
            out.append(dict(block=size, metric=k, low=bounds[0], high=bounds[1]))
    pd.DataFrame(out).to_csv(R / "intervals.csv", index=False)


def evaluate():
    df = read()
    b = joblib.load("data/model.joblib")
    x = df[FEATURES].iloc[D:]
    y = df.label.to_numpy()[D:]
    preds = {"Random": np.full(len(y), b["base"])}
    for k in NAMES[1:3]:
        preds[k] = predict(b[k], x)
    preds["Calibrated"] = predict(b["cal"], margin(preds["CatBoost"]))
    rule = (x.poutcome == "success").to_numpy(dtype=float)
    save(
        dict(previous_success_count=int(rule.sum()), **targeting(y, rule)),
        "exploratory_rule.json",
    )
    pipe = b["Logistic"]
    pd.DataFrame(
        dict(feature=pipe[0].get_feature_names_out(), weight=pipe[1].coef_[0])
    ).sort_values("weight", ascending=False).to_csv(R / "coefficients.csv", index=False)
    scores = pd.DataFrame([dict(model=k, **metrics(y, p)) for k, p in preds.items()])
    scores.to_csv(R / "scores.csv", index=False)
    print(scores.to_string(index=False))
    pd.DataFrame(dict(row_id=x.index, label=y, **preds)).to_csv(
        R / "predictions.csv", index=False
    )
    periods = []
    for j, idx in enumerate(np.array_split(np.arange(len(y)), 4)):
        for k, p in preds.items():
            periods.append(
                dict(
                    period=j + 1,
                    model=k,
                    n=len(idx),
                    rate=y[idx].mean(),
                    **metrics(y[idx], p[idx]),
                )
            )
    pd.DataFrame(periods).to_csv(R / "periods.csv", index=False)
    split = []
    for name, l, h in zip(
        ["Train", "Validation", "Calibration", "Test"], [0, A, B, D], [A, B, D, len(df)]
    ):
        split.append(
            dict(
                split=name,
                start=l,
                stop=h,
                n=h - l,
                positives=int(df.label.iloc[l:h].sum()),
                rate=df.label.iloc[l:h].mean(),
            )
        )
    pd.DataFrame(split).to_csv(R / "splits.csv", index=False)
    bins = []
    for k, p in preds.items():
        for i in np.unique((p * 10).astype(int)):
            mask = (p * 10).astype(int) == i
            bins.append(
                dict(
                    model=k,
                    bin=i,
                    n=mask.sum(),
                    observed=y[mask].mean(),
                    predicted=p[mask].mean(),
                )
            )
    pd.DataFrame(bins).to_csv(R / "reliability.csv", index=False)
    vals = b["CatBoost"].get_feature_importance(
        Pool(x, cat_features=CAT), type="ShapValues", thread_count=3
    )
    np.testing.assert_allclose(
        vals.sum(axis=1), margin(preds["CatBoost"]).ravel(), atol=1e-6
    )
    pd.DataFrame(
        dict(feature=FEATURES, importance=np.abs(vals[:, :-1]).mean(axis=0))
    ).sort_values("importance", ascending=False).to_csv(R / "shap.csv", index=False)
    errors = []
    for group in ["poutcome", "job"]:
        for v in x[group].unique():
            mask = (x[group] == v).values
            p = preds["Calibrated"][mask]
            errors.append(
                dict(
                    group=group,
                    value=v,
                    n=len(p),
                    observed=y[mask].mean(),
                    score=p.mean(),
                    brier=np.mean((p - y[mask]) ** 2),
                )
            )
    pd.DataFrame(errors).to_csv(R / "errors.csv", index=False)
    for goal in [0, 1]:
        ids = np.where(y == goal)[0]
        i = ids[np.argmax(abs(y[ids] - preds["Calibrated"][ids]))]
        save(
            dict(
                row=int(x.index[i]),
                truth=goal,
                score=preds["Calibrated"][i],
                raw_logit_contributions=dict(zip(FEATURES + ["bias"], vals[i])),
            ),
            f"error_{goal}.json",
        )
    timing = []
    for k in NAMES[1:]:
        for n in [1, 1024]:
            z = x.iloc[:n]
            ts = []
            for _ in range(55):
                t = time.perf_counter()
                raw = predict(b["CatBoost" if k == "Calibrated" else k], z)
                if k == "Calibrated":
                    predict(b["cal"], margin(raw))
                ts.append((time.perf_counter() - t) * 1000)
            timing.append(
                dict(
                    model=k,
                    batch=n,
                    p50_ms=np.median(ts[5:]),
                    p95_ms=np.percentile(ts[5:], 95),
                )
            )
    pd.DataFrame(timing).to_csv(R / "latency.csv", index=False)
    intervals(y, preds)


if __name__ == "__main__":
    {"data": ingest, "train": train, "evaluate": evaluate}[sys.argv[1]]()
