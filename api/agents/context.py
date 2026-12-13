"""Shared context passed between the five pipeline agents (each may enrich it)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field


class Cause(BaseModel):
    cause: str
    evidence: str
    confidence: float = Field(ge=0, le=1)
    source: Literal["llm", "fallback"] = "fallback"


class Action(BaseModel):
    action: str
    priority: Literal["high", "medium", "low"]
    expected_impact: str
    cost_note: str
    source: Literal["llm", "fallback"] = "fallback"


@dataclass
class AgentContext:
    """Mutable state flowing through the pipeline."""

    order: dict[str, Any]
    prediction: dict[str, Any]
    drivers: list[dict[str, Any]] = field(default_factory=list)
    causes: list[Cause] = field(default_factory=list)
    actions: list[Action] = field(default_factory=list)
    report_markdown: str = ""
    notes: list[str] = field(default_factory=list)

    @property
    def tier(self) -> str:
        return self.prediction["risk_tier"]

    @property
    def p_late(self) -> float:
        return float(self.prediction["p_late"])

    @property
    def shipping_mode(self) -> str:
        return str(self.order["shipping_mode"])
