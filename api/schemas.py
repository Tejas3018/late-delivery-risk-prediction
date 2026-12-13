"""Pydantic request/response models for the scoring API."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Tier = Literal["low", "medium", "high", "critical"]


class OrderInput(BaseModel):
    """One order, described with the features available at order time."""

    model_config = ConfigDict(json_schema_extra={
        "examples": [{
            "order_date": "2017-06-14T10:00:00",
            "shipping_mode": "Standard Class",
            "market": "Europe",
            "order_region": "Western Europe",
            "order_country": "France",
            "order_state": "Île-de-France",
            "customer_segment": "Consumer",
            "department_name": "Fan Shop",
            "category_name": "Baseball",
            "payment_type": "DEBIT",
            "product_price": 29.99,
            "order_item_quantity": 2,
            "order_item_discount_rate": 0.1,
            "days_for_shipment_scheduled": 4,
        }]})

    order_date: datetime
    shipping_mode: str
    market: str
    order_region: str
    order_country: str
    order_state: str
    customer_segment: str
    department_name: str
    category_name: str
    payment_type: str
    product_price: float = Field(gt=0, le=1_000_000)
    order_item_quantity: int = Field(ge=1, le=100)
    order_item_discount_rate: float = Field(ge=0, le=1)
    days_for_shipment_scheduled: int | None = Field(
        default=None, ge=0, le=10,
        description="Optional: derived from shipping_mode when omitted.")


class Prediction(BaseModel):
    p_late: float = Field(description="Probability the order arrives late")
    predicted_late: bool
    threshold: float = Field(description="Operating threshold (selected on validation)")
    delay_p50_days: float = Field(description="Expected delay vs. promise (p50)")
    delay_p90_days: float = Field(description="Delay not exceeded with 90% confidence")
    risk_tier: Tier
    scheduled_days: float


class PredictResponse(BaseModel):
    order: OrderInput
    prediction: Prediction


class BatchItem(BaseModel):
    sample_id: str | None = None
    order: OrderInput
    actual_late: bool | None = None


class BatchRequest(BaseModel):
    orders: list[BatchItem] = Field(min_length=1, max_length=5000)


class BatchResult(BaseModel):
    sample_id: str | None
    order: OrderInput
    prediction: Prediction
    actual_late: bool | None = None


class BatchResponse(BaseModel):
    count: int
    late_predicted: int
    results: list[BatchResult]


class Driver(BaseModel):
    feature: str
    label: str
    value: Any = None
    shap_log_odds: float
    direction: Literal["increases_risk", "decreases_risk"]


class ExplainResponse(BaseModel):
    p_late: float
    base_log_odds: float
    base_probability: float
    drivers: list[Driver]
    other_features_log_odds: float
    method: str


class PipelineRequest(BaseModel):
    order: OrderInput


class AgentResult(BaseModel):
    agent: str
    title: str
    status: Literal["ok", "fallback", "error"]
    duration_ms: int
    data: dict[str, Any] = Field(default_factory=dict)


class PipelineResponse(BaseModel):
    order: OrderInput
    prediction: Prediction
    agents: list[AgentResult]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    bundle_loaded: bool
    bundle_version: str | None
    llm_available: bool
    model: str | None
    warnings: list[str]
