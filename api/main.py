"""FastAPI application: scoring, explanations, batch scoring, dashboard aggregates, agent pipeline."""
from __future__ import annotations

import csv
import io
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Iterator

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from agents.llm import get_llm
from agents.pipeline import run_pipeline
from config import get_settings
from ml.bundle import BundleError, ModelBundle
from ml.explain import explain_order
from ml.predict import score_orders
from schemas import (
    BatchItem,
    BatchRequest,
    BatchResponse,
    BatchResult,
    ExplainResponse,
    HealthResponse,
    OrderInput,
    PipelineRequest,
    PipelineResponse,
    PredictResponse,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("api")

state: dict[str, Any] = {"bundle": None, "bundle_error": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    try:
        state["bundle"] = ModelBundle(settings.bundle_dir)
        log.info("loaded model bundle v%s from %s", state["bundle"].version, settings.bundle_dir)
    except BundleError as exc:
        state["bundle_error"] = str(exc)
        log.error("bundle failed to load: %s", exc)
    yield
    state.clear()


app = FastAPI(
    title="Late-Delivery Risk Prediction API",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


def bundle() -> ModelBundle:
    b = state.get("bundle")
    if b is None:
        raise HTTPException(status_code=503, detail=f"model bundle unavailable: {state.get('bundle_error')}")
    return b


def order_dict(order: OrderInput) -> dict[str, Any]:
    return json.loads(order.model_dump_json())


# --------------------------------------------------------------------------- health / info
@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    b = state.get("bundle")
    llm = get_llm()
    return HealthResponse(
        status="ok" if b else "degraded",
        bundle_loaded=b is not None,
        bundle_version=b.version if b else None,
        llm_available=llm.available,
        model=llm.model,
        warnings=(b.warnings if b else []) + ([state["bundle_error"]] if not b else []),
    )


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    b = bundle()
    llm = get_llm()
    return {
        "bundle_version": b.version,
        "library_versions": b.metadata["library_versions"],
        "thresholds": b.metadata["thresholds"],
        "risk_tiers": b.metadata["risk_tiers"],
        "input_schema": b.input_schema,
        "hierarchy": b.metadata["hierarchy"],
        "scheduled_days_by_mode": b.metadata["scheduled_days_by_mode"],
        "metrics": b.metadata["metrics"],
        "global_importance": b.overview.get("global_importance", []),
        "business_assumptions": b.metadata["business_assumptions"],
        "llm": {"available": llm.available, "model": llm.model},
        "group_labels": b.group_labels,
    }


# --------------------------------------------------------------------------- scoring
@app.post("/predict", response_model=PredictResponse)
def predict(order: OrderInput) -> PredictResponse:
    b = bundle()
    pred = score_orders(b, [order_dict(order)])[0]
    return PredictResponse(order=order, prediction=pred)


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest) -> BatchResponse:
    b = bundle()
    if len(req.orders) > get_settings().max_batch_rows:
        raise HTTPException(422, f"batch too large (max {get_settings().max_batch_rows})")
    orders = [item.order for item in req.orders]
    preds = score_orders(b, [order_dict(o) for o in orders])
    results = [
        BatchResult(sample_id=item.sample_id, order=item.order, prediction=pred, actual_late=item.actual_late)
        for item, pred in zip(req.orders, preds)
    ]
    return BatchResponse(count=len(results),
                         late_predicted=sum(1 for r in results if r.prediction.predicted_late),
                         results=results)


@app.post("/predict/csv", response_model=BatchResponse)
async def predict_csv(file: UploadFile = File(...)) -> BatchResponse:
    """Score a CSV whose columns are the raw order-time inputs (order_date, shipping_mode, ...)."""
    b = bundle()
    raw = await file.read()
    try:
        rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    except (UnicodeDecodeError, csv.Error) as exc:
        raise HTTPException(422, f"cannot parse CSV: {exc}") from exc
    if not rows:
        raise HTTPException(422, "CSV has no data rows")
    if len(rows) > get_settings().max_batch_rows:
        raise HTTPException(422, f"batch too large (max {get_settings().max_batch_rows})")

    parsed: list[BatchItem] = []
    for i, row in enumerate(rows):
        row = {k: v for k, v in row.items() if k}
        actual = row.pop("actual_late", None) or row.pop("Late_delivery_risk", None)
        try:
            item = BatchItem(sample_id=row.get("sample_id") or row.get("Order Id") or f"row{i + 1}",
                             order=OrderInput(**row),
                             actual_late=None if actual in (None, "") else bool(int(float(actual))))
        except Exception as exc:
            raise HTTPException(422, f"row {i + 1}: {exc}") from exc
        parsed.append(item)
    return predict_batch(BatchRequest(orders=parsed))


@app.post("/explain", response_model=ExplainResponse)
def explain(order: OrderInput, top_k: int = 5) -> ExplainResponse:
    b = bundle()
    if not 1 <= top_k <= 30:
        raise HTTPException(422, "top_k must be between 1 and 30")
    return ExplainResponse(**explain_order(b, order_dict(order), top_k=top_k))


# --------------------------------------------------------------------------- agents
@app.post("/pipeline/run", response_model=PipelineResponse)
def pipeline_run(req: PipelineRequest) -> PipelineResponse:
    b = bundle()
    return PipelineResponse(**run_pipeline(b, order_dict(req.order)))


@app.post("/pipeline/stream")
def pipeline_stream(req: PipelineRequest) -> StreamingResponse:
    """Server-sent events: one `event: agent` message per finished agent."""
    b = bundle()

    def events() -> Iterator[str]:
        result = run_pipeline(b, order_dict(req.order))
        for agent in result["agents"]:
            yield f"event: agent\ndata: {json.dumps(agent, default=str)}\n\n"
        yield (f"event: done\ndata: {json.dumps({'prediction': result['prediction']}, default=str)}\n\n")

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# --------------------------------------------------------------------------- dashboard data
@app.get("/overview")
def overview() -> dict[str, Any]:
    return bundle().overview


@app.get("/samples")
def samples(limit: int = 200) -> dict[str, Any]:
    b = bundle()
    return {"count": min(limit, len(b.samples)), "samples": b.samples[: max(1, limit)]}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
