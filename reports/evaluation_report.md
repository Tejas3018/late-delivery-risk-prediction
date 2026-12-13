# Evaluation Report — Late-Delivery Risk Prediction

**Bundle:** `model-bundle/` v1.0.0 · **Data:** DataCo SMART SUPPLY CHAIN (180,519 rows → 172,765 modelled)
**Split:** chronological 70/15/15 (train ≤ 2017-01-07 < val ≤ 2017-06-13 < test ≤ 2018-01-31)
**Generated:** by `notebooks/01_training.ipynb` (figures in `reports/figures/`)

---

## 1. Leakage review (done before trusting any metric)

| Policy | Columns |
|---|---|
| **Dropped — post-shipment leakage** | `Days for shipping (real)`, `Delivery Status`, `Late_delivery_risk`, `shipping date (DateOrders)`, `Order Status` |
| **Dropped — PII-like** | customer email, password, first/last name, street, zipcode |
| **Dropped — ID / high cardinality** | customer/order/item IDs, `Order City`, product name/image, lat/long |
| **Dropped — realized financials** | `Benefit per order`, `Order Profit Per Order`, `Order Item Profit Ratio`, `Sales per customer` |
| **Dropped — redundant/constant** | category/product/department IDs, `Sales`, `Order Item Total`, `Product Status`, … |
| **Kept (order-time)** | shipping mode, **scheduled days**, market/region/country/state, segment, department, category, payment type, price, quantity, discount rate, order date parts |

Checks enforced in the notebook:
- every one of the 53 raw columns is assigned to exactly one bucket (assert, no silent leakage);
- `is_late == (delay_days > 0)` by construction;
- single-feature in-sample AUC screen — no feature above 0.90 (max observed: `mode_x_region` 0.75);
- model never sees a column derived from shipment/delivery outcomes.

**What this means:** the target is driven almost entirely by shipping mode and order hour. Published
"97%+" scores on this dataset come from leakage (`Days for shipping (real)` / `Delivery Status`).

## 2. Baselines vs. model (held-out test)

| model | ROC-AUC | PR-AUC | F1 | precision | recall (late) |
|---|---|---|---|---|---|
| majority class | 0.5000 | 0.5761 | 0.7310 | 0.5761 | 1.0000 |
| shipping-mode rule | 0.7465 | 0.7879 | 0.6704 | 0.8882 | 0.5384 |
| logistic regression | 0.7522 | 0.8400 | 0.6854 | 0.8472 | 0.5755 |
| decision tree (depth 4) | 0.7771 | 0.8095 | 0.7139 | 0.8974 | 0.5927 |
| **XGBoost @ 0.5** | **0.7783** | **0.8577** | 0.7138 | 0.8925 | 0.5946 |
| **XGBoost @ t\* = 0.41** (operating) | 0.7783 | 0.8577 | 0.7190 | 0.8036 | 0.6506 |
| XGBoost @ F1-opt = 0.33 | 0.7783 | 0.8577 | 0.7429 | 0.5916 | 0.9984 |

- Thresholds t\* (business) and F1-opt were selected on **validation**; test was touched once.
- XGBoost beats every baseline on AUC and PR-AUC, and beats the shipping-mode rule on F1 while
  catching 65% of late orders at t\* (rule: 54%).
- The shipping-mode rule is strong (0.75 AUC) because scheduled days are a pure function of mode —
  the model's lift comes from order hour, destination, and lane interactions.

## 3. Delay-days regressor (p50 / p90, label-only)

| model | MAE (p50) | pinball p50 | pinball p90 | p90 coverage |
|---|---|---|---|---|
| global quantiles | 1.1415 | 0.5708 | 0.2612 | 92.1% |
| per-mode quantiles | 0.9848 | 0.4924 | 0.1626 | 100% |
| **XGBoost quantile (α=0.5, 0.9)** | **0.9574** | **0.4787** | 0.1633 | 96.2% |

The model improves on per-mode quantiles on MAE and p50 pinball while keeping p90 calibration near
nominal (96.2% vs. 90% target — conservative, safe for promise-date wording).

## 4. Business metric — late deliveries avoided vs. upgrade cost

**Policy simulated:** orders with P(late) ≥ t are upgraded to the next-faster carrier at order time,
promise date unchanged.
**Assumptions:** late cost $35/order · upgrade cost Standard→First $10, Second→First $6, First→Same Day $15 ·
upgrade efficacy = empirical on-time rate of the faster mode × 0.7 realization factor.

Test-split results at the chosen threshold:

| policy | upgrades | late avoided | spend | value saved | **net value** |
|---|---|---|---|---|---|
| **model (t\* = 0.41)** | 11,277 | 6,232 | $111,702 | $218,124 | **$106,422** |
| upgrade every order | 24,472 | 9,884 | $243,652 | $345,940 | $102,288 |
| oracle (perfect foresight) | 14,120 | 9,884 | $144,180 | $345,940 | $201,760 |

The model captures **53% of the oracle's net value while upgrading only 46% of the orders**, and it
beats the naive "upgrade everything" policy. All cost inputs are editable in the dashboard
(`/overview` → business simulation) and re-evaluated against the stored test sweep.

## 5. Risk tiers (validated on the validation split)

| tier | share of orders | observed late rate |
|---|---|---|
| low (< 0.25) | 3.0% | 3.0% |
| medium (0.25–0.41) | 56.7% | 39.2% |
| high (0.41–0.75) | 3.6% | 47.5% |
| critical (≥ 0.75 or p90 ≥ 3 d) | 36.7% | 88.6% |

Monotonic separation: observed late rate rises with every tier step.

## 6. Known limitations

1. **Modest absolute performance (0.78 AUC)** is a property of the leakage-free problem: within a
   shipping mode, real transit days are near-uniform, so a large share of lateness is not predictable
   from order-time features. Honest ceiling, not a tuning failure.
2. **Dataset quirks:** Same Day orders placed after the 12:00 cut-off are always late (an implicit
   rule the model learns from `order_hour`); order dates are synthetic in places; Spanish text needs
   encoding normalization.
3. **Business costs are assumptions** ($35 late cost, upgrade prices, 0.7 realization) — they are
   parameters in the dashboard, not fitted values.
4. **Single-dataset validation** — no A/B test, no live carrier data, no seasonality beyond what the
   3-year window provides.
5. **LLM agents** word the narrative/actions only; they never alter numbers. Without an API key the
   pipeline still runs end-to-end on deterministic fallbacks (verified by tests).

## 7. Roadmap (stretch goals, not built in v1)

- **Shipping-mode optimizer:** pick the cheapest mode satisfying a target on-time probability under a
  cost constraint (the regressor's p90 already provides the constraint function).
- **Regional demand forecasting:** monthly order volume by region from the same dataset.
- **Live feedback loop:** join promised-vs-actual carrier performance weekly to refresh lane rates.
