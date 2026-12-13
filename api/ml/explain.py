"""Per-order explanations: TreeSHAP contributions grouped back to human-readable features."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from ml.bundle import ModelBundle


def _display_value(value: Any) -> str | float:
    if isinstance(value, (float, np.floating)):
        return round(float(value), 4)
    if isinstance(value, (int, np.integer)):
        return int(value)
    return str(value)


def explain_order(bundle: ModelBundle, order: dict[str, Any], top_k: int = 5) -> dict[str, Any]:
    X = bundle.to_input_frame([order])
    contrib = bundle.contributions(X)[0]
    bias = float(contrib[-1])
    grouped = pd.Series(contrib[:-1]).groupby(bundle.feature_groups).sum()
    grouped = grouped.reindex(grouped.abs().sort_values(ascending=False).index)
    engineered = bundle.features.engineer_features(X).iloc[0]
    logit = bias + float(grouped.sum())

    drivers = []
    for group, value in grouped.items():
        drivers.append({
            "feature": group,
            "label": bundle.group_labels.get(group, group),
            "value": _display_value(engineered[group]) if group in engineered.index else None,
            "shap_log_odds": round(float(value), 4),
            "direction": "increases_risk" if value > 0 else "decreases_risk",
        })
    top, rest = drivers[:top_k], drivers[top_k:]
    return {
        "p_late": round(1.0 / (1.0 + math.exp(-logit)), 4),
        "base_log_odds": round(bias, 4),
        "base_probability": round(1.0 / (1.0 + math.exp(-bias)), 4),
        "drivers": top,
        "other_features_log_odds": round(sum(d["shap_log_odds"] for d in rest), 4),
        "method": "TreeSHAP (xgboost pred_contribs), one-hot columns summed per feature group",
    }
