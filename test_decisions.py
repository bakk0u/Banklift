import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st

import trial as trial_module
from policy import allocate
from replay import drift, ece
from service import Profile, app
from trial import E, R, dr, topweights, trial
from verify import verify


def info(k):
    return json.loads((R / (k + ".json")).read_text())


@pytest.fixture(scope="module")
def dataset():
    return trial()


def test_no_outcome_features(dataset):
    d, x, t, a, b, c = dataset
    assert not {"segment", "visit", "spend", "conversion", "treatment"} & set(x.columns)
    assert list(x) == info("selection")["features"]
    assert np.array_equal(np.sort(np.r_[a, b, c]), np.arange(64000))
    assert list(map(len, [a, b, c])) == [32000, 12800, 19200]
    for i in [a, b, c]:
        assert abs(t[i].mean() - E) < 0.002


def test_feature_order(dataset):
    d, x, *_ = dataset
    for i in range(25):
        r = d.iloc[i].to_dict()
        r["zip_code"] = r["zip_code"].replace("Surburban", "Suburban")
        p = Profile(**{k: r[k] for k in Profile.model_fields})
        np.testing.assert_array_equal(p.vector(), x.iloc[i].values)


def test_selection():
    s = info("selection")
    assert len(s["trials"]) == 14
    for k in s["winners"]:
        assert s["winners"][k]["value"] == max(
            t["validation"] for t in s["trials"] if t["family"] == k
        )
    assert s["response"] == "CatBoost" and s["uplift"] == "Forest"


def test_dr_expected_effect():
    # Integrate over a known assignment distribution with deliberately wrong nuisances.
    assert E * dr(1, 1, 0.6, 0.1) + (1 - E) * dr(0, 0, 0.6, 0.1) == pytest.approx(1)
    assert dr(1, 1, 0.1, 1) == pytest.approx(0.9)


def test_contrast():
    d = pd.read_parquet("data/test.parquet")
    a, b = [topweights(d[k].values, 0.1) for k in ["Forest", "CatBoost"]]
    assert a.sum() == b.sum() == 1920
    assert np.minimum(a, b).sum() == 1097
    assert d.outcome[a != b].sum() == 20
    assert np.mean((a - b) * d.dr) * 1000 == pytest.approx(0.10120709, abs=1e-6)
    assert (
        info("effects")["conversion"][-2]["low"]
        < 0
        < info("effects")["conversion"][-2]["high"]
    )


def test_curves():
    g = pd.read_csv(R / "gains.csv")
    assert len(g) == 707 and np.allclose(g[g.share == 0].gain, 0)
    assert np.allclose(
        g[g.share == 100].gain, info("effects")["conversion"][-3]["estimate"]
    )


@settings(max_examples=20, deadline=None)
@given(st.lists(st.integers(-2, 15), min_size=6, max_size=6), st.integers(0, 8))
def test_solver_exact(g, budget):
    v = np.array(g, dtype=float)
    groups = np.arange(6) % 2
    cost = 1 + groups
    a, b = allocate(v, cost, groups, budget, 4, 2, 1)
    best = max(
        np.dot(w, v - cost)
        for w in itertools.product([0, 1], repeat=6)
        if np.dot(w, cost) <= budget and sum(w[::2]) <= 2 and sum(w[1::2]) <= 2
    )
    assert a @ (v - cost) == pytest.approx(best)


def test_scenarios():
    for k in info("scenarios"):
        assert k["cost"] <= k["budget"] + 1e-7 and k["n"] <= k["limit"]


def test_replay():
    f = pd.read_csv(R / "replay.csv")
    assert len(f) == 100 and (f.model_stop <= f.available_stop).all()
    assert ((f.start - f.available_stop) == 1000).all()
    assert (f.action == "promote").sum() == 1
    assert ece(np.array([0, 1]), np.array([0, 1])) == 0
    assert drift(np.arange(100), np.arange(100)) == pytest.approx((0, 0, 0))


client = TestClient(app)
profile = dict(
    recency=4, history=250, mens=1, womens=1, newbie=0, zip_code="Urban", channel="Web"
)


def test_scores():
    x = client.post("/score", json=profile).json()
    assert 0 <= x["response"] <= 1 and np.isfinite(x["estimated_effect"])
    assert client.get("/health").json()["models"] == ["CatBoost", "Forest"]
    assert "banklift_calls" in client.get("/metrics").text


@pytest.mark.parametrize(
    "bad", [dict(conversion=1), dict(recency=0), dict(channel="x"), dict(history=-1)]
)
def test_invalid(bad):
    assert client.post("/score", json={**profile, **bad}).status_code == 422


def test_zero_budget():
    r = client.post(
        "/plan", json=dict(profiles=[profile], budget=0, limit=1, per_group=1, value=50)
    )
    assert r.json()["indices"] == []


def test_repro():
    verify()


def test_dashboard_route():
    response = client.get("/")
    assert response.status_code == 200
    assert response.content == Path("BankLift.html").read_bytes()


def test_download_repairs_corrupt_cache(tmp_path, monkeypatch):
    payload = b"verified fixture"
    key = "test/input.gz"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(trial_module, "assets", {key: hashlib.sha256(payload).hexdigest()})
    cached = Path("data/input.gz")
    cached.parent.mkdir()
    cached.write_bytes(b"partial download")

    def get_bad(_url, destination):
        destination.write_bytes(b"bad response")

    monkeypatch.setattr(trial_module.urllib.request, "urlretrieve", get_bad)
    with pytest.raises(ValueError, match="Checksum mismatch"):
        trial_module.asset(0)
    assert cached.read_bytes() == b"partial download"

    def get_good(_url, destination):
        destination.write_bytes(payload)

    monkeypatch.setattr(trial_module.urllib.request, "urlretrieve", get_good)
    assert trial_module.asset(0).read_bytes() == payload
    monkeypatch.setattr(trial_module.urllib.request, "urlretrieve", get_bad)
    assert trial_module.asset(0).read_bytes() == payload
