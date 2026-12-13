"""Runs the five agents in order, capturing per-agent status and timing.

Agent 1 (Prediction) is the model itself; agents 2-5 live in agents/llm_agents.py.
Each agent is isolated: an unexpected exception marks that step "error" and the pipeline continues.
"""
from __future__ import annotations

import logging
import time
from typing import Any

from agents.context import AgentContext
from agents.llm_agents import assess_risk, investigate, recommend, report
from ml.bundle import ModelBundle
from ml.explain import explain_order
from ml.predict import score_orders

log = logging.getLogger(__name__)


class PipelineContext(AgentContext):
    """AgentContext plus a per-agent payload dict each step writes into."""

    def __init__(self, order: dict[str, Any], prediction: dict[str, Any]):
        super().__init__(order=order, prediction=prediction)
        self.results: dict[str, Any] = {}

    def record(self, name: str, payload: dict[str, Any]) -> None:
        self.results[name] = payload


def run_pipeline(bundle: ModelBundle, order: dict[str, Any]) -> dict[str, Any]:
    """Full pipeline for one order. Returns a dict shaped like PipelineResponse."""
    agents: list[dict[str, Any]] = []
    ctx = PipelineContext(order=order, prediction={})

    def run(name: str, title: str, fn) -> None:
        start = time.perf_counter()
        status = "ok"
        try:
            fn()
        except Exception:
            log.exception("agent %s failed", name)
            status = "error"
        agents.append({
            "agent": name,
            "title": title,
            "status": status,
            "duration_ms": int((time.perf_counter() - start) * 1000),
            "data": ctx.results.get(name, {}),
        })

    # --- Agent 1: Prediction (pure model, never uses an LLM) --------------------------
    def predict_step() -> None:
        pred = score_orders(bundle, [order])[0]
        ctx.prediction = pred
        drivers = explain_order(bundle, order)["drivers"]
        ctx.drivers = drivers
        ctx.record("prediction", {
            "p_late": pred["p_late"],
            "predicted_late": pred["predicted_late"],
            "risk_tier": pred["risk_tier"],
            "delay_p50_days": pred["delay_p50_days"],
            "delay_p90_days": pred["delay_p90_days"],
            "drivers": drivers,
            "source": "model",
        })

    run("prediction", "Model prediction", predict_step)

    if "prediction" not in ctx.results:
        return {"order": order, "prediction": {}, "agents": agents}

    # --- Agents 2-5 ------------------------------------------------------------------
    def risk_step() -> None:
        assess_risk(ctx)
        ctx.record("risk", {
            "risk_tier": ctx.tier,
            "narrative": ctx.notes[-1] if ctx.notes else "",
            "tier_detail": getattr(ctx, "risk_tier_detail", ""),
            "source": getattr(ctx, "risk_narrative_source", "fallback"),
        })

    def investigation_step() -> None:
        investigate(ctx)
        ctx.record("investigation", {
            "causes": [c.model_dump() for c in ctx.causes],
            "source": "llm" if any(c.source == "llm" for c in ctx.causes) else "fallback",
        })

    def recommendation_step() -> None:
        recommend(ctx)
        ctx.record("recommendation", {
            "actions": [a.model_dump() for a in ctx.actions],
            "source": "llm" if any(a.source == "llm" for a in ctx.actions) else "fallback",
        })

    def report_step() -> None:
        report(ctx)
        ctx.record("report", {
            "report_markdown": ctx.report_markdown,
            "source": getattr(ctx, "report_source", "fallback"),
        })

    run("risk", "Risk assessment", risk_step)
    run("investigation", "Root-cause investigation", investigation_step)
    run("recommendation", "Recommended actions", recommendation_step)
    run("report", "Executive report", report_step)

    return {"order": order, "prediction": ctx.prediction, "agents": agents}
