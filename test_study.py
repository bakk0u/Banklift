import json

import joblib
import numpy as np
import pandas as pd
import pytest

import study as s


def csv(name):
    return pd.read_csv(s.R / (name + ".csv"), float_precision="round_trip")


def test_contract():
    d = s.read()
    assert len(d) == 41188 and np.array_equal(d.idx, np.arange(len(d)))
    assert d.label.sum() == 4640 and d.label.isin([0, 1]).all()
    assert (d.days_since[d.pdays == 999] == 0).all()


def test_time():
    t = csv("splits")
    assert list(t.start) == [0, s.A, s.B, s.D] and list(t.stop) == [
        s.A,
        s.B,
        s.D,
        41188,
    ]
    assert list(t.positives) == [1188, 794, 282, 2376]
    assert csv("predictions").row_id.tolist() == list(range(s.D, 41188))


def test_no_leakage():
    allowed = {
        "job",
        "marital",
        "education",
        "default",
        "housing",
        "loan",
        "poutcome",
        "age",
        "previous",
        "prior_recent",
        "days_since",
    }
    assert set(s.FEATURES) == allowed
    bundle = joblib.load("data/model.joblib")
    for key in ["Logistic", "CatBoost"]:
        assert (
            set(
                bundle[key].feature_names_in_
                if key == "Logistic"
                else bundle[key].feature_names_
            )
            == allowed
        )


def test_ties():
    np.testing.assert_allclose(
        s.topweights(np.array([1.0, 2.0, 2.0, 3.0]), 0.5), [0, 0.5, 0.5, 1]
    )


@pytest.mark.parametrize("q", [0.05, 0.1, 0.25, 0.5])
def test_random(q):
    y = np.array([0, 1] * 50)
    assert s.targeting(y, np.ones(100), q)["lift"] == pytest.approx(1)


def test_selection():
    trials = json.loads((s.R / "validation.json").read_text())
    assert len(trials) == 16
    f = json.loads((s.R / "frozen.json").read_text())
    assert f["config"] == s.C
    for name, p in f["params"].items():
        assert (
            max([t for t in trials if t["kind"] == name], key=lambda t: t["lift"])[
                "params"
            ]
            == p
        )


def test_calibration():
    t = csv("predictions")
    assert t[s.NAMES].apply(lambda x: x.between(0, 1).all()).all()
    assert t.Calibrated.iloc[np.argsort(t.CatBoost.values)].is_monotonic_increasing


def test_regression():
    t = csv("predictions")
    assert t.nlargest(617, "Logistic").label.sum() == 436
    assert np.isclose(((t.CatBoost - t.label) ** 2).mean(), 0.262150, atol=1e-5)
    assert np.isclose(csv("scores").iloc[1].lift, 1.837396)


def test_outputs():
    assert len(csv("capacity")) == 184
    assert len(csv("shap")) == 11
    assert len(csv("intervals")) == 8
    assert "DATA_HERE" not in (s.R / "BankLift.html").read_text()


def test_app():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file("app.py", default_timeout=30).run()
    assert not app.exception and app.metric[0].value == "617"
    app.slider[0].set_value(50).run()
    assert not app.exception and app.metric[0].value == "3,089"
