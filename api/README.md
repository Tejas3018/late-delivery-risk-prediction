# API — Late-Delivery Risk Prediction

FastAPI service that loads `model-bundle/` once at startup. Interactive docs: `http://127.0.0.1:8000/docs`.

```powershell
# from api/
..\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

## Configuration (`api/.env`)

| variable | default | purpose |
|---|---|---|
| `OPENAI_API_KEY` | – | enables the LLM wording in agents 2–5 (agents 1–4 numbers never depend on it) |
| `OPENAI_MODEL` | `gpt-4o-mini` | chat model |
| `LLM_TEMPERATURE` | `0.2` | low for stable output |
| `LLM_TIMEOUT_SECONDS` | `30` | per-call timeout; on failure the agent falls back |
| `LLM_ENABLED` | `true` | set `false` to force deterministic mode |
| `MODEL_BUNDLE_DIR` | `../model-bundle` | bundle location |
| `CORS_ORIGINS` | `http://localhost:3000,...` | dashboard origin(s) |
| `MAX_BATCH_ROWS` | `5000` | batch/CSV guard |

## Request examples

### POST /predict

```powershell
$body = @'
{
  "order_date": "2017-06-14T15:00:00",
  "shipping_mode": "Second Class",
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
  "days_for_shipment_scheduled": null
}
'@
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict `
  -ContentType application/json -Body $body
```

```json
{
  "prediction": {
    "p_late": 0.8004, "predicted_late": true, "threshold": 0.41,
    "delay_p50_days": 2.0, "delay_p90_days": 4.0,
    "risk_tier": "critical", "scheduled_days": 2.0
  }
}
```

`days_for_shipment_scheduled` may be omitted/null — it is derived from `shipping_mode`
(`Same Day`=0, `First Class`=1, `Second Class`=2, `Standard Class`=4).

### POST /explain

Same body as `/predict`; adds `?top_k=6`. Returns TreeSHAP drivers grouped per feature:

```json
{
  "p_late": 0.8004,
  "drivers": [
    {"feature": "shipping_mode", "label": "Shipping mode", "value": "Second Class",
     "shap_log_odds": 0.53, "direction": "increases_risk"}
  ],
  "method": "TreeSHAP (xgboost pred_contribs), one-hot columns summed per feature group"
}
```

### POST /pipeline/run

```json
{ "order": { …same object as above… } }
```

Returns `prediction` plus five `agents` entries (`prediction`, `risk`, `investigation`,
`recommendation`, `report`), each with `status` (`ok`/`fallback`/`error`), `duration_ms` and `data`.

### POST /pipeline/stream

Identical request body; response is `text/event-stream`:

```
event: agent
data: {"agent":"prediction","title":"Model prediction","status":"ok","duration_ms":670,"data":{…}}

event: done
data: {"prediction":{…}}
```

### POST /predict/batch

```json
{"orders": [{"sample_id": "a", "order": {…}}, {"order": {…, "actual_late": true}}]}
```

### POST /predict/csv

`multipart/form-data` with a file whose columns are the raw inputs
(`order_date,shipping_mode,market,…,days_for_shipment_scheduled`). An optional `actual_late` column
is echoed back for comparison.

### GET /model-info

Schema for the dashboard: `input_schema` (categorical values / numeric ranges / defaults),
`hierarchy` (market → region → country → state, department → category), `thresholds`,
`risk_tiers`, `metrics`, `business_assumptions`.

### GET /overview · GET /samples

`/overview` feeds the charts and the threshold slider (includes `test_threshold_sweep` with
per-shipping-mode flag counts). `/samples?limit=200` returns held-out orders for the demo dropdown.

## Tests

```powershell
# from project root
.\.venv\Scripts\python.exe -m pytest api\tests -q
```

14 tests: validation, determinism, Same-Day cut-off behaviour, explain/predict consistency,
batch, SSE stream, overview/samples shape, and a full pipeline run with the LLM forced off.
