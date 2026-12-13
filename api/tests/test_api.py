"""API tests. Bundle-dependent tests skip cleanly when model-bundle/ is missing."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import main
from ml.bundle import BundleError, ModelBundle
from ml.predict import risk_tier, score_orders

BUNDLE_DIR = Path(__file__).resolve().parents[2] / "model-bundle"
HAS_BUNDLE = (BUNDLE_DIR / "metadata.json").exists()

VALID_ORDER = {
    "order_date": "2017-06-14T10:00:00",
    "shipping_mode": "Standard Class",
    "market": "Europe",
    "order_region": "Western Europe",
    "order_country": "Francia",
    "order_state": "Isla de Francia",
    "customer_segment": "Consumer",
    "department_name": "Fan Shop",
    "category_name": "Baseball",
    "payment_type": "DEBIT",
    "product_price": 29.99,
    "order_item_quantity": 2,
    "order_item_discount_rate": 0.1,
    "days_for_shipment_scheduled": None,
}


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient as TC
    from main import app

    with TC(app) as c:
        yield c


# --------------------------------------------------------------------------- no bundle needed
def test_health_reports_state(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["bundle_loaded"] is HAS_BUNDLE
    assert body["status"] == ("ok" if HAS_BUNDLE else "degraded")
    assert isinstance(body["llm_available"], bool)


def test_missing_bundle_returns_503(client, monkeypatch):
    if HAS_BUNDLE:
        pytest.skip("bundle present")
    r = client.post("/predict", json=VALID_ORDER)
    assert r.status_code == 503


def test_invalid_order_rejected(client):
    r = client.post("/predict", json={"shipping_mode": "Standard Class"})
    assert r.status_code == 422


def test_negative_price_rejected(client):
    bad = {**VALID_ORDER, "product_price": -1}
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


@pytest.mark.skipif(not HAS_BUNDLE, reason="model-bundle not exported yet")
def test_model_info_shape(client):
    body = client.get("/model-info").json()
    assert body["thresholds"]["selected_on"] == "validation"
    assert set(body["risk_tiers"]) == {"medium", "high", "critical", "critical_p90_delay_days"}
    assert "shipping_mode" in body["input_schema"]
    assert body["input_schema"]["shipping_mode"]["type"] == "categorical"
    assert "Francia" in body["input_schema"]["order_country"]["values"]
    assert body["hierarchy"]["market_region_country"]["Europe"]["Western Europe"]


@pytest.mark.skipif(not HAS_BUNDLE, reason="model-bundle not exported yet")
def test_predict_deterministic(client):
    r1 = client.post("/predict", json=VALID_ORDER)
    r2 = client.post("/predict", json=VALID_ORDER)
    assert r1.status_code == 200
    p1, p2 = r1.json()["prediction"], r2.json()["prediction"]
    assert p1 == p2
    assert 0.0 <= p1["p_late"] <= 1.0
    assert p1["predicted_late"] == (p1["p_late"] >= p1["threshold"])
    assert p1["delay_p90_days"] >= p1["delay_p50_days"]
    assert p1["risk_tier"] in ("low", "medium", "high", "critical")


@pytest.mark.skipif(not HAS_BUNDLE, reason="model-bundle not exported yet")
def test_same_day_before_cutoff_is_low_risk():
    bundle = ModelBundle(BUNDLE_DIR)
    order = {**VALID_ORDER, "shipping_mode": "Same Day", "days_for_shipment_scheduled": 0}
    order["order_date"] = "2017-06-14T09:00:00"
    early = score_orders(bundle, [order])[0]
    order["order_date"] = "2017-06-14T15:00:00"
    late = score_orders(bundle, [order])[0]
    assert early["p_late"] < late["p_late"]
    assert early["risk_tier"] in ("low", "medium")


@pytest.mark.skipif(not HAS_BUNDLE, reason="model-bundle not exported yet")
def test_standard_class_higher_risk_than_same_day_morning():
    bundle = ModelBundle(BUNDLE_DIR)
    std = score_orders(bundle, [VALID_ORDER])[0]
    sd = score_orders(bundle, [{**VALID_ORDER, "shipping_mode": "Same Day",
                                "days_for_shipment_scheduled": 0,
                                "order_date": "2017-06-14T09:00:00"}])[0]
    assert std["p_late"] > sd["p_late"]


@pytest.mark.skipif(not HAS_BUNDLE, reason="model-bundle not exported yet")
def test_explain_matches_prediction(client):
    r = client.post("/explain", json=VALID_ORDER, params={"top_k": 5})
    assert r.status_code == 200
    body = r.json()
    assert len(body["drivers"]) == 5
    assert all(d["direction"] in ("increases_risk", "decreases_risk") for d in body["drivers"])
    pred = client.post("/predict", json=VALID_ORDER).json()["prediction"]["p_late"]
    assert body["p_late"] == pytest.approx(pred, abs=1e-3)


@pytest.mark.skipif(not HAS_BUNDLE, reason="model-bundle not exported yet")
def test_batch(client):
    req = {"orders": [{"order": VALID_ORDER, "sample_id": "a"},
                      {"order": {**VALID_ORDER, "shipping_mode": "First Class",
                                 "days_for_shipment_scheduled": 1}, "sample_id": "b"}]}
    r = client.post("/predict/batch", json=req)
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 2
    assert 0 <= body["late_predicted"] <= 2


@pytest.mark.skipif(not HAS_BUNDLE, reason="model-bundle not exported yet")
def test_pipeline_fallback_without_llm(client, monkeypatch):
    """Force the LLM off: every step must still return a complete, deterministic result."""
    from agents import llm as llm_module

    class _NoLLM:
        available = False
        model = None

        def ask_json(self, **kwargs):
            return None

    monkeypatch.setattr(llm_module, "get_llm", lambda: _NoLLM())
    r = client.post("/pipeline/run", json={"order": VALID_ORDER})
    assert r.status_code == 200
    body = r.json()
    names = [a["agent"] for a in body["agents"]]
    assert names == ["prediction", "risk", "investigation", "recommendation", "report"]
    assert all(a["status"] == "ok" for a in body["agents"])
    for a in body["agents"]:
        assert a["data"], f"{a['agent']} returned no data"
    assert body["agents"][1]["data"]["source"] == "fallback"
    assert body["agents"][2]["data"]["causes"], "fallback must still produce causes"
    assert body["agents"][3]["data"]["actions"], "fallback must still produce actions"
    assert "Late-delivery risk assessment" in body["agents"][4]["data"]["report_markdown"]


@pytest.mark.skipif(not HAS_BUNDLE, reason="model-bundle not exported yet")
def test_pipeline_stream(client, monkeypatch):
    from agents import llm as llm_module

    class _NoLLM:
        available = False
        model = None

        def ask_json(self, **kwargs):
            return None

    monkeypatch.setattr(llm_module, "get_llm", lambda: _NoLLM())
    with client.stream("POST", "/pipeline/stream", json={"order": VALID_ORDER}) as r:
        assert r.status_code == 200
        events = [line for line in r.iter_lines() if line.startswith("event:")]
    assert len(events) == 6  # 5 agents + done


@pytest.mark.skipif(not HAS_BUNDLE, reason="model-bundle not exported yet")
def test_overview_and_samples(client):
    ov = client.get("/overview").json()
    assert "late_rate_by" in ov and "shipping_mode" in ov["late_rate_by"]
    assert "test_threshold_sweep" in ov and ov["test_threshold_sweep"]
    assert 0 < ov["recommended_threshold"] < 1
    samples = client.get("/samples", params={"limit": 5}).json()
    assert samples["count"] == 5
    assert "order" in samples["samples"][0] and "actual" in samples["samples"][0]


@pytest.mark.skipif(not HAS_BUNDLE, reason="model-bundle not exported yet")
def test_bundle_feature_module_matches_preprocessor():
    bundle = ModelBundle(BUNDLE_DIR)
    order = bundle.to_input_frame([VALID_ORDER])
    engineered = bundle.features.engineer_features(order)
    assert list(engineered.columns) == (bundle.features.CATEGORICAL_FEATURES
                                        + bundle.features.NUMERIC_FEATURES)
    assert bundle.preprocessor.transform(order).shape[1] == len(bundle.feature_names)


def test_risk_tier_rule_is_monotonic():
    tiers = {"medium": 0.25, "high": 0.41, "critical": 0.75, "critical_p90_delay_days": 3.0}
    assert risk_tier(0.10, 0.0, tiers) == "low"
    assert risk_tier(0.30, 1.0, tiers) == "medium"
    assert risk_tier(0.50, 1.0, tiers) == "high"
    assert risk_tier(0.80, 0.0, tiers) == "critical"
    assert risk_tier(0.50, 4.0, tiers) == "critical"
