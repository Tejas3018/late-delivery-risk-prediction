"""Agents 2-5: risk assessment, investigation, recommendation, reporting.

Agent 1 (prediction) is the model itself and lives in ml/predict.py.

All agents follow the same contract: deterministic core first, LLM wording second. If the LLM is
unavailable or returns something unusable, `source` is "fallback" and the result is still correct.
"""
from __future__ import annotations

from typing import Any

from agents.context import Action, AgentContext, Cause
from agents.llm import get_llm

TIER_BLURB = {
    "low": "no proactive action recommended beyond normal monitoring",
    "medium": "worth monitoring; consider a low-cost intervention",
    "high": "action recommended: the order is likely to miss its promise date",
    "critical": "urgent: the order is very likely to be significantly late",
}

PRIORITY_BY_TIER = {"low": "low", "medium": "medium", "high": "high", "critical": "high"}

FALLBACK_CAUSE_LABELS = {
    "shipping_mode": "Shipping mode sets a tight or long baseline for this lane",
    "days_for_shipment_scheduled": "Scheduled transit time leaves little buffer",
    "mode_x_region": "This shipping-mode / region lane historically runs late",
    "mode_x_market": "This shipping-mode / market lane historically runs late",
    "order_state": "Destination state has a distinct delay profile",
    "order_country": "Destination country has a distinct delay profile",
    "order_region": "Destination region has a distinct delay profile",
    "order_hour": "Order time of day correlates with how late the order becomes",
    "order_weekday": "Day of week correlates with dispatch congestion",
    "order_month": "Seasonality affects this order's delay risk",
    "order_day": "Day of month correlates with backlog",
    "is_weekend": "Weekend order timing affects dispatch",
    "customer_segment": "Customer segment shows a different delay profile",
    "department_name": "Department mix correlates with delay risk",
    "category_name": "Product category correlates with delay risk",
    "payment_type": "Payment type shows a different delay profile",
    "market": "Market shows a different delay profile",
    "product_price": "Item price correlates with handling time",
    "order_item_quantity": "Larger quantities take longer to pick and pack",
    "order_item_discount_rate": "Discount rate correlates with promotional surges",
    "gross_sales": "Order value correlates with handling time",
}


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


# --------------------------------------------------------------------------- Agent 2: Risk
def assess_risk(ctx: AgentContext) -> None:
    """Deterministic tier already computed by the model; the LLM only writes the narrative."""
    p, tiers = ctx.p_late, ctx.prediction
    llm = get_llm()
    narrative = None
    if llm.available:
        narrative = llm.ask_json(
            system=("You are a logistics risk analyst. Write one short, plain-English sentence "
                    "(max 35 words) explaining why this order's late-delivery risk tier is what it is. "
                    "No lists, no markdown."),
            user=(f"Risk tier: {ctx.tier}; P(late)={p:.2f}; delay p50={tiers['delay_p50_days']}d, "
                  f"p90={tiers['delay_p90_days']}d; shipping mode: {ctx.shipping_mode}; "
                  f"top driver: {ctx.drivers[0]['label'] if ctx.drivers else 'n/a'}."),
            schema={"type": "object", "properties": {"narrative": {"type": "string"}},
                    "required": ["narrative"], "additionalProperties": False},
        )
    text = (narrative or {}).get("narrative") if narrative else None
    ctx.notes.append(text or (
        f"{ctx.tier.upper()} risk: P(late) = {p:.0%} against a {tiers['threshold']:.0%} operating "
        f"threshold; expected delay {tiers['delay_p50_days']:.1f} days (p90 {tiers['delay_p90_days']:.1f})."
    ))
    ctx.risk_narrative_source = "llm" if text else "fallback"  # type: ignore[attr-defined]
    ctx.risk_tier_detail = TIER_BLURB[ctx.tier]  # type: ignore[attr-defined]


# --------------------------------------------------------------------------- Agent 3: Investigation
def investigate(ctx: AgentContext) -> None:
    """Causes: LLM synthesises from features + SHAP; fallback ranks the SHAP drivers."""
    llm = get_llm()
    causes: list[Cause] = []
    if llm.available:
        driver_lines = [f"- {d['label']} = {_fmt(d['value'])} -> {d['shap_log_odds']:+.3f} log-odds "
                        f"({d['direction']})" for d in ctx.drivers]
        raw = llm.ask_json(
            system=("You are a supply-chain root-cause analyst. Given an order's features and its model "
                    "explanation, return 2-4 causes of late-delivery risk. Each cause must cite concrete "
                    "evidence from the given features/explanation. confidence in [0,1]."),
            user=("Order features:\n"
                  + "\n".join(f"- {k}: {v}" for k, v in ctx.order.items())
                  + f"\n\nRisk: P(late)={ctx.p_late:.2f}, tier={ctx.tier}\n\n"
                    "Top model drivers (SHAP, log-odds):\n" + "\n".join(driver_lines)),
            schema={
                "type": "object",
                "properties": {
                    "causes": {
                        "type": "array", "minItems": 1, "maxItems": 4,
                        "items": {
                            "type": "object",
                            "properties": {
                                "cause": {"type": "string"},
                                "evidence": {"type": "string"},
                                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                            },
                            "required": ["cause", "evidence", "confidence"],
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["causes"], "additionalProperties": False,
            },
        )
        if raw:
            causes = [Cause(source="llm", **c) for c in raw["causes"]]
    if not causes:
        causes = [Cause(
            cause=FALLBACK_CAUSE_LABELS.get(d["feature"], d["label"]),
            evidence=f"{d['label']} = {_fmt(d['value'])} contributes {d['shap_log_odds']:+.3f} "
                     f"log-odds to the late prediction.",
            confidence=round(min(0.9, abs(d["shap_log_odds"]) / 2 + 0.3), 2),
            source="fallback",
        ) for d in ctx.drivers[:3]]
    ctx.causes = causes


# --------------------------------------------------------------------------- Agent 4: Recommendation
_UPGRADE_PATH = {
    "Standard Class": ("First Class", "premium same-promise-date shipping"),
    "Second Class": ("First Class", "a faster carrier on the same promise date"),
    "First Class": ("Same Day", "same-day dispatch"),
}


def recommend(ctx: AgentContext) -> None:
    """Actions: deterministic playbook by (tier, shipping mode); LLM may polish wording."""
    tier, mode = ctx.tier, ctx.shipping_mode
    actions: list[Action] = []
    p, p90 = ctx.p_late, ctx.prediction["delay_p90_days"]

    if tier in ("critical", "high") and mode in _UPGRADE_PATH:
        to, label = _UPGRADE_PATH[mode]
        actions.append(Action(
            action=f"Upgrade this order from {mode} to {to} ({label}) before dispatch",
            priority=PRIORITY_BY_TIER[tier],
            expected_impact=f"Removes {p:.0%} late risk; expected delay shrinks from "
                            f"{ctx.prediction['delay_p50_days']:.1f}d to ~0d if capacity allows.",
            cost_note=f"Carrier upgrade cost; compare with the late-delivery cost "
                      f"(${ctx.order.get('_late_cost_usd', 35)} per late order).",
        ))
    if tier in ("critical", "high"):
        actions.append(Action(
            action="Notify the customer proactively with a revised ETA",
            priority="medium",
            expected_impact="Converts a surprise delay into a managed expectation; reduces "
                            "churn and support load.",
            cost_note="No carrier cost; minutes of agent time.",
        ))
    if tier == "critical":
        actions.append(Action(
            action="Flag the order for operations review and consider re-routing or a local "
                   "fulfilment source",
            priority="high",
            expected_impact=f"Addresses the p90 delay of {p90:.1f} days for the worst case.",
            cost_note="Potential re-route cost; weigh against a full late-delivery claim.",
        ))
    if tier in ("medium", "low"):
        actions.append(Action(
            action=f"Keep standard monitoring for {mode}; no upgrade needed",
            priority="low",
            expected_impact=f"Predicted late probability {p:.0%} does not justify intervention "
                            f"at the current threshold.",
            cost_note="Zero incremental cost.",
        ))
    if not actions:
        actions.append(Action(
            action="Monitor normally", priority="low",
            expected_impact="No intervention indicated.", cost_note="No incremental cost.",
        ))

    llm = get_llm()
    if llm.available:
        raw = llm.ask_json(
            system=("You are an operations planner. Rewrite the given actions so each is a concrete, "
                    "imperative step for a logistics coordinator (max 18 words each). Keep priority, "
                    "expected_impact and cost_note meaning intact."),
            user="\n".join(f"- [{a.priority}] {a.action} | impact: {a.expected_impact} | cost: {a.cost_note}"
                           for a in actions),
            schema={"type": "object", "properties": {
                "actions": {"type": "array", "minItems": len(actions), "maxItems": len(actions), "items": {
                    "type": "object", "properties": {
                        "action": {"type": "string"},
                        "expected_impact": {"type": "string"},
                        "cost_note": {"type": "string"}},
                    "required": ["action", "expected_impact", "cost_note"],
                    "additionalProperties": False}}},
                "required": ["actions"], "additionalProperties": False},
        )
        if raw and len(raw["actions"]) == len(actions):
            for a, r in zip(actions, raw["actions"]):
                a.action, a.expected_impact, a.cost_note = r["action"], r["expected_impact"], r["cost_note"]
                a.source = "llm"
    ctx.actions = actions


# --------------------------------------------------------------------------- Agent 5: Reporting
def report(ctx: AgentContext) -> None:
    """Executive report: fixed skeleton, LLM fills the prose when available."""
    p, pred = ctx.p_late, ctx.prediction
    driver_lines = "\n".join(
        f"- **{d['label']}** = {_fmt(d['value'])} → {d['shap_log_odds']:+.2f} log-odds ({d['direction'].replace('_', ' ')})"
        for d in ctx.drivers[:5])
    cause_lines = "\n".join(f"- {c.cause} — *{c.evidence}* (confidence {c.confidence:.0%})"
                            for c in ctx.causes)
    action_lines = "\n".join(f"- **{a.priority.upper()}** — {a.action} _({a.cost_note})_" for a in ctx.actions)
    skeleton = (
        f"## Late-delivery risk assessment\n\n"
        f"**Verdict:** {ctx.tier.upper()} — predicted {p:.0%} chance of arriving late "
        f"(operating threshold {pred['threshold']:.0%}). Expected delay **{pred['delay_p50_days']:.1f} days** "
        f"(p90 {pred['delay_p90_days']:.1f} days) against a {pred['scheduled_days']:.0f}-day promise.\n\n"
        f"### Why (ranked drivers)\n{driver_lines}\n\n"
        f"### Likely causes\n{cause_lines}\n\n"
        f"### Recommended actions\n{action_lines}\n"
    )
    llm = get_llm()
    text = None
    if llm.available:
        raw = llm.ask_json(
            system=("You write short executive briefings for a VP of logistics. Given the skeleton below, "
                    "return a tightened markdown report (<=180 words) with the same four sections. "
                    "Keep all numbers exactly as given. No preamble."),
            user=skeleton,
            schema={"type": "object", "properties": {"report_markdown": {"type": "string"}},
                    "required": ["report_markdown"], "additionalProperties": False},
        )
        text = (raw or {}).get("report_markdown")
    ctx.report_markdown = text or skeleton
    ctx.report_source = "llm" if text else "fallback"  # type: ignore[attr-defined]
