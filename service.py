"""Local research serving. No request features or identifiers stored."""

import json
import os
from functools import lru_cache
from typing import Literal

import joblib
import numpy as np
from fastapi import FastAPI, Response
from fastapi.responses import FileResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field

from policy import allocate
from trial import R, score

calls = Counter("banklift_calls", "Successful calls", ["action"])
latency = Histogram("banklift_seconds", "End to end scoring compute")
scores = Histogram(
    "banklift_effect",
    "Predicted assignment effects",
    buckets=(-0.05, -0.01, 0, 0.005, 0.01, 0.015, 0.02, 0.05, 0.1),
)
app = FastAPI(title="BankLift · offline research", version="2.0")


class Profile(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    recency: int = Field(ge=1, le=12)
    history: float = Field(ge=0, le=100000)
    mens: Literal[0, 1]
    womens: Literal[0, 1]
    newbie: Literal[0, 1]
    zip_code: Literal["Urban", "Rural", "Suburban"]
    channel: Literal["Phone", "Web", "Multichannel"]

    def vector(self):
        return [
            self.recency,
            self.history,
            self.mens,
            self.womens,
            self.newbie,
            *[int(self.zip_code == k) for k in ("Rural", "Suburban", "Urban")],
            *[int(self.channel == k) for k in ("Multichannel", "Phone", "Web")],
        ]


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    profiles: list[Profile] = Field(min_length=1, max_length=1000)
    budget: float = Field(ge=0, le=10000)
    limit: int = Field(ge=0, le=1000)
    per_group: int = Field(ge=1, le=1000)
    value: float = Field(gt=0, le=10000)


@lru_cache
def models():
    conf = json.loads((R / "selection.json").read_text())
    return [
        (k, joblib.load("data/" + k + ".joblib"))
        for k in (conf["response"], conf["uplift"])
    ]


def infer(profiles):
    x = np.array([p.vector() for p in profiles], dtype=float)
    return [score(k, m, x) for k, m in models()]


def audit(action, n):
    calls.labels(action).inc()
    url = os.getenv("BANKLIFT_DB")
    if url:
        from contextlib import closing

        import psycopg2

        with (
            closing(psycopg2.connect(url, connect_timeout=3)) as db,
            db,
            db.cursor() as c,
        ):
            c.execute(
                "CREATE TABLE IF NOT EXISTS operations (logged timestamptz DEFAULT now(), action text, batch integer)"
            )
            c.execute("INSERT INTO operations(action,batch) VALUES(%s,%s)", (action, n))


@app.get("/")
def home():
    return FileResponse("BankLift2.html")


@app.get("/health")
def health():
    return {"models": [k for k, m in models()]}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), headers={"Content-Type": CONTENT_TYPE_LATEST})


@app.post("/score")
def scoring(p: Profile):
    with latency.time():
        a, b = infer([p])
        scores.observe(b[0])
        audit("score", 1)
        return dict(
            response=float(a[0]),
            estimated_effect=float(b[0]),
            scope="Hillstrom email assignment only",
        )


@app.post("/plan")
def planning(plan: Plan):
    _, g = infer(plan.profiles)
    groups = np.array([p.channel for p in plan.profiles])
    cost = np.array(
        [{"Web": 0.04, "Phone": 0.10, "Multichannel": 0.07}[k] for k in groups]
    )
    w, _ = allocate(
        g, cost, groups, plan.budget, plan.limit, plan.per_group, plan.value
    )
    audit("plan", len(w))
    return dict(
        indices=np.flatnonzero(w).tolist(),
        cost=float(cost @ w),
        scenario_net=float(w @ (g * plan.value - cost)),
    )
