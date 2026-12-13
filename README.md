# Late-Delivery Risk Prediction

> **Capstone project** — predict, *before an order ships*, whether it will arrive late, explain why, and recommend the cheapest action that avoids it. An XGBoost model + five OpenAI agents + a FastAPI service + a Next.js dashboard.

| | |
|---|---|
| **Dataset** | DataCo SMART SUPPLY CHAIN — 180,519 order lines (2015–2018) |
| **Model** | XGBoost classifier (late risk) + XGBoost quantile regressor (delay days) |
| **Test ROC-AUC** | **0.778** (PR-AUC 0.858) — beats logistic regression, decision tree and a shipping-mode rule |
| **Business result** | **$106k net value** on the held-out test period by upgrading only 44% of orders |
| **Stack** | Python · scikit-learn · XGBoost · FastAPI · OpenAI agents · Next.js · TypeScript · Tailwind · Recharts |

---

## Table of contents

1. [What it does](#what-it-does)
2. [Architecture](#architecture)
3. [Prerequisites](#prerequisites)
4. [How to run the application](#how-to-run-the-application)
5. [Retraining the model](#retraining-the-model)
6. [API reference](#api-reference)
7. [The five agents](#the-five-agents)
8. [The dashboard](#the-dashboard)
9. [Tests & checks](#tests--checks)
10. [Project structure](#project-structure)
11. [Key results](#key-results)
12. [Documents](#documents)

---

## What it does

Retailers discover delays only **after** the promise date has passed. This system flips that:

1. **Score** an order the moment it is placed → probability of being late + expected delay (p50/p90) + a risk tier.
2. **Explain** the score with TreeSHAP drivers ("Second Class shipping contributes +0.89 to the risk").
3. **Investigate** — five OpenAI agents turn the numbers into causes, concrete actions (upgrade carrier, notify customer) and an executive report.
4. **Decide** with a cost model — a dashboard slider weighs upgrade spend against the value of avoided lateness.

**Leakage-free by design:** columns that only exist after delivery (`Days for shipping (real)`, `Delivery Status`, …) are hard-excluded and asserted against in the notebook. Published "97%+" scores on this dataset come from leakage — an honest ceiling here is ~0.78, because within a shipping mode real transit days are nearly uniform.

## Architecture

```
┌──────────────────────┐   exports    ┌──────────────────────┐
│  Colab / local       │ ───────────▶ │  model-bundle/       │
│  training notebook   │              │  preprocessor +      │
│  (XGBoost x2, SHAP)  │              │  2 boosters + schema │
└──────────────────────┘              └──────────┬───────────┘
                                                 │ loads once
                                                 ▼
     browser  ◀──── Next.js dashboard ────▶ FastAPI :8000
     :3000         /score /pipeline          │  POST /predict, /explain
                          /overview          │  POST /pipeline/run, /pipeline/stream
                                             ▼
                                   ┌─────────────────────────┐
                                   │  Five agents            │
                                   │  1 Prediction  (model)  │
                                   │  2 Risk        (rules+LLM)│
                                   │  3 Investigation (LLM)  │
                                   │  4 Recommendation (LLM) │
                                   │  5 Reporting   (LLM)    │
                                   └─────────────────────────┘
```

The `model-bundle/` carries its own feature-engineering module (`ldr_features.py`), so **training and serving share one code path** — no train/serve skew.

## Prerequisites

- **Python 3.12** (3.11–3.13 also fine; the bundle pins `scikit-learn==1.7.2`, `xgboost==3.1.3`)
- **Node.js 22** + npm
- Optional: an **OpenAI API key** for the LLM agents (without it everything still runs on deterministic fallbacks)

## How to run the application

Open **two terminals** in the project root.

### Terminal 1 — the API (port 8000)

```powershell
# one-time setup
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r api\requirements.txt

# copy the env file and add your key (optional but recommended)
copy api\.env.example api\.env
#   -> edit api\.env and set OPENAI_API_KEY=sk-...

# run
cd api
..\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

✅ Open **http://127.0.0.1:8000/docs** — interactive Swagger UI.
✅ `GET http://127.0.0.1:8000/health` should return `"status":"ok"`, `"bundle_loaded":true`.

### Terminal 2 — the dashboard (port 3000)

```powershell
npm.cmd install --prefix dashboard     # one-time
npm.cmd run dev --prefix dashboard
```

✅ Open **http://localhost:3000**.

### That's it

| URL | What you'll see |
|---|---|
| http://localhost:3000 | landing page |
| http://localhost:3000/score | score a single order, see risk tier + SHAP drivers |
| http://localhost:3000/pipeline | watch the 5 agents reason step-by-step (live stream) |
| http://localhost:3000/overview | charts, test metrics, cost/threshold slider |

> **Port already in use?** (error `WinError 10048`)
> ```powershell
> Get-NetTCPConnection -LocalPort 8000 -State Listen | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force }
> ```

## Retraining the model

**Option A — Google Colab (recommended for the notebook demo)**

1. Upload [`notebooks/01_training.ipynb`](notebooks/01_training.ipynb) to your Colab notebook.
2. *Runtime → Run all.* The first cells install pinned library versions and download the dataset via `kagglehub` (no Kaggle token needed).
3. The last cell downloads **`model-bundle.zip`** — unzip it over the project root to replace `model-bundle/` and `reports/`.

**Option B — locally (~7 minutes)**

```powershell
.\.venv\Scripts\python.exe -m pip install shap ftfy kagglehub matplotlib nbformat nbclient ipykernel
.\.venv\Scripts\python.exe scripts\run_notebook.py
```

## API reference

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | bundle + LLM status |
| GET | `/model-info` | metrics, thresholds, input schema, valid values for the form dropdowns |
| POST | `/predict` | P(late), delay p50/p90, risk tier for one order |
| POST | `/predict/batch` | score a list of orders |
| POST | `/predict/csv` | score an uploaded CSV |
| POST | `/explain` | top-k TreeSHAP drivers |
| POST | `/pipeline/run` | full 5-agent result |
| POST | `/pipeline/stream` | same result, streamed as Server-Sent Events |
| GET | `/overview` | dashboard aggregates + test threshold sweep |
| GET | `/samples` | held-out demo orders |

Example:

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
  "days_for_shipment_scheduled": 2
}
'@
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict `
  -ContentType application/json -Body $body
```

More examples: [`api/README.md`](api/README.md).

## The five agents

| # | Agent | Responsibility | LLM used for |
|---|---|---|---|
| 1 | **Prediction** | P(late), delay p50/p90, top SHAP drivers | — (model only) |
| 2 | **Risk assessment** | tier = low/medium/high/critical (fixed rules) | one-sentence narrative |
| 3 | **Investigation** | 2–4 root causes with evidence + confidence | synthesising causes |
| 4 | **Recommendation** | actions with priority, impact, cost (playbook) | wording |
| 5 | **Reporting** | executive markdown brief | rewrites the skeleton |

**Design rule:** the LLM never changes a number. Probabilities, tiers and costs come from the model and fixed rules, so a missing/failed API key degrades to deterministic fallbacks — the pipeline never breaks (covered by tests).

## The dashboard

- **`/score`** — dropdown-driven form (valid values come from `/model-info`), one-click sample orders, risk card, SHAP driver bars.
- **`/pipeline`** — the same form plus a live agent timeline over SSE; each step shows status (`ok`/`fallback`/`error`), duration and `llm`/`model` source.
- **`/overview`** — late-rate charts by mode/region, monthly actual-vs-predicted trend, global model drivers, and an interactive **business simulator**: drag the threshold, edit the cost assumptions, watch net value update against the stored test-set sweep.

## Tests & checks

```powershell
# API tests (14 tests: validation, determinism, explain consistency, SSE, full pipeline w/o LLM)
.\.venv\Scripts\python.exe -m pytest api\tests -q

# Dashboard
npm.cmd run lint --prefix dashboard
npm.cmd run build --prefix dashboard
```

## Project structure

```
late_delivery_prediction/
├── README.md                      ← you are here
├── PROJECT_DOCUMENT.md            problem statement / objectives / risks
├── notebooks/
│   ├── 01_training.ipynb          training pipeline (exported & executed)
│   └── 01_training.py             its percent-format source (for clean diffs)
├── model-bundle/                  versioned export: preprocessor, boosters, schema, overview
├── api/
│   ├── main.py                    FastAPI routes
│   ├── ml/                        bundle loader, scoring, SHAP explanations
│   ├── agents/                    LLM client + 5-agent pipeline
│   ├── tests/                     pytest suite
│   └── requirements.txt
├── dashboard/                     Next.js (App Router, TypeScript, Tailwind, Recharts)
├── reports/
│   ├── evaluation_report.md       full metrics, leakage review, business analysis
│   ├── metrics.json
│   └── figures/                   7 generated plots
├── scripts/                       notebook build/run helpers
└── data/                          raw CSVs (gitignored, re-downloadable)
```

## Key results

| model (held-out test) | ROC-AUC | PR-AUC | F1 |
|---|---|---|---|
| majority class | 0.500 | 0.576 | 0.731 |
| shipping-mode rule | 0.747 | 0.788 | 0.670 |
| logistic regression | 0.752 | 0.840 | 0.685 |
| decision tree (depth 4) | 0.777 | 0.810 | 0.714 |
| **XGBoost (ours)** | **0.778** | **0.858** | **0.719** @ operating threshold |

| business simulation (test) | upgrades | late avoided | net value |
|---|---|---|---|
| **model @ t\* = 0.41** | 11,277 | 6,232 | **$106,422** |
| upgrade every order | 24,472 | 9,884 | $102,288 |
| oracle (perfect foresight) | 14,120 | 9,884 | $201,760 |

Delay regressor: **MAE 0.96 days** (p50), p90 coverage 96.2%.

Full analysis — assumptions, per-tier validation, limitations, roadmap — in [`reports/evaluation_report.md`](reports/evaluation_report.md).

## Deploy (Render + Vercel)

The repo is deploy-ready: [`render.yaml`](render.yaml) defines the API service, and the dashboard is a standard Next.js app.

### 1. Frontend on Vercel (get the URL first)

1. Go to [vercel.com](https://vercel.com) → **Add New… → Project** → import `Tejas3018/late-delivery-risk-prediction`.
2. Set **Root Directory** to `dashboard` (Settings → General). Vercel auto-detects Next.js.
3. Add an environment variable (Settings → Environment Variables):
   | name | value |
   |---|---|
   | `NEXT_PUBLIC_API_URL` | `https://late-delivery-risk-api.onrender.com` *(fill in after step 2 — Render's URL)* |
4. Deploy. Your site will be at **`https://late-delivery-risk-prediction.vercel.app`** (use this exact project name so the CORS step below matches).

### 2. API on Render

1. Go to [render.com](https://render.com) → **New → Blueprint** → connect the same GitHub repo.
2. Render detects `render.yaml` and creates `late-delivery-risk-api` (free plan) automatically.
3. Under the service's **Environment**, add a secret:
   | key | value |
   |---|---|
   | `OPENAI_API_KEY` | `sk-...` *(optional — omit it and agents run on deterministic fallbacks)* |
4. Create the service. URL will be **`https://late-delivery-api-xxxx.onrender.com`** (set this as `NEXT_PUBLIC_API_URL` in Vercel, then redeploy the frontend).
5. Health check: `https://<your-render-url>/health` → `{"status":"ok", ...}`.

> **CORS:** `render.yaml` already allows `https://late-delivery-risk-prediction.vercel.app`. If you picked a different Vercel project name, edit the `CORS_ORIGINS` env var in Render and it will restart automatically.

### Free-tier notes

- Render free web services **spin down after ~15 min idle** — the first API call after idle takes ~30–50 s (cold start); the dashboard's health pill recovers automatically.
- `NEXT_PUBLIC_API_URL` is baked in at build time: change it → redeploy Vercel.
- The `model-bundle/` (~1.6 MB) is committed to the repo, so no artifact upload is needed.

## Documents

- [`PROJECT_DOCUMENT.md`](PROJECT_DOCUMENT.md) — problem, objectives, dataset, architecture, risks
- [`reports/evaluation_report.md`](reports/evaluation_report.md) — evaluation & business metric
- [`api/README.md`](api/README.md) — endpoint examples and configuration
