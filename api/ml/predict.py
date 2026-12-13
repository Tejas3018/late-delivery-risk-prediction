"""Scoring helpers: probabilities, delay quantiles and deterministic risk tiers."""
from __future__ import annotations

from typing import Any

from ml.bundle import ModelBundle

TIER_ORDER = ["low", "medium", "high", "critical"]


def risk_tier(p_late: float, delay_p90: float, tiers: dict[str, float]) -> str:
    """Same rule as the training notebook (section 8)."""
    if p_late >= tiers["critical"] or (p_late >= tiers["high"] and delay_p90 >= tiers["critical_p90_delay_days"]):
        return "critical"
    if p_late >= tiers["high"]:
        return "high"
    if p_late >= tiers["medium"]:
        return "medium"
    return "low"


def score_orders(bundle: ModelBundle, orders: list[dict[str, Any]]) -> list[dict[str, Any]]:
    X = bundle.to_input_frame(orders)
    p, q = bundle.predict(X)
    t = bundle.operating_threshold
    results = []
    for i in range(len(X)):
        p_i, p50, p90 = float(p[i]), float(q[i, 0]), float(q[i, 1])
        results.append({
            "p_late": round(p_i, 4),
            "predicted_late": p_i >= t,
            "threshold": t,
            "delay_p50_days": round(p50, 2),
            "delay_p90_days": round(p90, 2),
            "risk_tier": risk_tier(p_i, p90, bundle.risk_tiers),
            "scheduled_days": float(X["days_for_shipment_scheduled"].iloc[i]),
        })
    return results
