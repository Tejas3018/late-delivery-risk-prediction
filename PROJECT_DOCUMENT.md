# Late-Delivery Risk Prediction for a Global Supply Chain

| | |
|---|---|
| **Domain** | Logistics / Supply Chain |
| **Problem type** | Binary classification (late risk) + regression (delay days) |
| **Level** | Intermediate |
| **Estimated effort** | 12–15 hours |
| **Stakeholder** | VP Logistics, multi-category retailer shipping worldwide |

## 1. Synopsis

A large share of the retailer's orders arrive after the promised delivery date, triggering refunds,
expedited re-shipping, complaints and lost repeat business. Today the logistics team only discovers
delays **after** the promised date has passed — there is no proactive signal at order time.

This project builds an **order-time late-delivery risk scoring platform**:

1. A machine-learning system trained on historical DataCo SMART SUPPLY CHAIN order data that predicts,
   **at dispatch/checkout time**, the probability that an order will be late and the expected delay in
   days — using only information available *before* shipment (leakage-free).
2. A **FastAPI** scoring service exposing the model.
3. A **five-agent LLM pipeline** (powered by OpenAI) that turns a raw prediction into operational
   intelligence: *why* the order is at risk, how severe it is, what corrective action to take, and a
   stakeholder-ready report.
4. A **Next.js dashboard** where logistics staff score individual orders, watch the agent pipeline reason
   step-by-step, and view lane/region-level late-risk trends.

> **Business value:** shifts the team from *reactive* (discover lateness after the fact) to *proactive*
> (upgrade shipping mode, notify the customer, re-route) — measured against the cost of those interventions.

## 2. Objectives

### Primary
- Train a leakage-free XGBoost classifier for `Late_delivery_risk` (ROC-AUC, F1, recall on late orders).
- Train a delay-days regressor (MAE, quantile loss for uncertainty).
- Serve both models through a documented FastAPI service.
- Chain five specialized OpenAI-powered agents into an explain → assess → diagnose → recommend → report pipeline.
- Deliver a Next.js dashboard consuming the API.

### Evaluation (defined before training, not after)
- **ML metrics:** ROC-AUC, F1, recall on late orders, MAE for delay days, threshold analysis.
- **Business metric:** *late deliveries avoided by proactive carrier upgrades vs. upgrade cost*
  (simulated over the test set at varying probability thresholds).

### Stretch goals (roadmap, not in v1)
- Shipping-mode selection optimization under a cost constraint.
- Demand forecasting by region from the same dataset.

## 3. Dataset

| | |
|---|---|
| **Name** | DataCo SMART SUPPLY CHAIN FOR BIG DATA ANALYSIS |
| **Kaggle** | https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis |
| **Mirror (no login)** | https://data.mendeley.com/datasets/8gx2fvg2k6/5 |
| **Main file** | `DataCoSupplyChainDataset.csv` |
| **Schema** | `DescriptionDataCoSupplyChain.csv` |

**Target:** `Late_delivery_risk` (1 = late). Secondary target: delay in days
(`Days for shipping (real)` − `Days for shipment (scheduled)`), computed **only as a training label**, never as an input.

### Real-world messiness to handle
- **Leakage traps (dropped from features):** `Days for shipping (real)`, `Delivery Status`, `Late_delivery_risk`,
  `shipping date (DateOrders)`, `Order Status`, and any derived label.
- **Label leakage subtlety:** `Days for shipment (scheduled)` IS allowed (known at order time).
- **PII-like columns:** customer email/password/name/street fields — dropped.
- **Encoding issues:** latin-1/cp1252 characters — normalized at load time.
- **High-cardinality:** `Product Name`, `Order City`, `Product Image`, `Order Customer Id` — dropped;
  medium-cardinality categoricals use frequency-thresholded one-hot encoding.
- **Fraud-flagged orders:** `Order Status` in {`SUSPECTED_FRAUD`, `CANCELED`} excluded from training.
- **Clickstream log** (`tokenized_access_logs.csv`) — out of scope for v1.

## 4. Technical Approach

| Phase | Work | Hours |
|---|---|---|
| 1 | Dataset fetch + audit | 0.5 |
| 2 | Training notebook (Colab) | 4–5 |
| 3 | FastAPI service (`/predict`, `/explain`, `/pipeline/run`, `/health`, `/model-info`) | 2 |
| 4 | Five OpenAI agents (Prediction → Risk → Investigation → Recommendation → Reporting) | 3–4 |
| 5 | Next.js dashboard (Score, Pipeline, Overview) | 3 |
| 6 | Evaluation + business report | 1–2 |

## 5. System Architecture

```
Colab notebook ──exports──▶ model-bundle/ ──loads──▶ FastAPI (/predict /explain /health /pipeline/run)
                                                        │
                                   ┌── Agent 1 Prediction (XGBoost) ──┐
                                   │── Agent 2 Risk Assessment ───────┤  OpenAI
                                   │── Agent 3 Investigation ─────────┤  (structured
                                   │── Agent 4 Recommendation ────────┤   outputs)
                                   │── Agent 5 Reporting ─────────────┘
                                                        ▼
                                                Next.js Dashboard
```

## 6. Evaluation Strategy

| Type | Metric | Purpose |
|---|---|---|
| Classification | ROC-AUC | Overall ranking quality |
| Classification | F1, precision/recall @ late class | Catching late orders without over-flagging |
| Regression | MAE (delay days) | Operational planning accuracy |
| Regression | Pinball/quantile loss | p90 delay for worst-case promises |
| Business | Late avoided vs. upgrade cost | Decides the operating threshold |

Baselines to beat: majority-class predictor, shipping-mode-only rule, logistic regression, decision tree.

## 7. Risks & Mitigations

| Risk | Mitigation |
|---|---|
| Target leakage inflating metrics | Hard drop-list of post-delivery columns + assertion; time-based split |
| Random split → optimistic scores | Chronological train/val/test only |
| Model/preprocessor mismatch in API | Preprocessor, feature code, models and schema shipped as one bundle |
| OpenAI outage / missing key | Deterministic fallback responses; agents 1–2 core math never depends on LLM |
| High-cardinality blow-up | Frequency-thresholded one-hot encoding fitted inside the bundle |
| Encoding corruption (latin-1) | Normalized at load time in the notebook |
| npm blocked by PowerShell execution policy | Use `npm.cmd` / `npx.cmd` |
