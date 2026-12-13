"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import OrderForm from "@/components/OrderForm";
import { getJSON, postJSON } from "@/lib/api";
import {
  TIER_STYLES,
  type ExplainResponse,
  type ModelInfo,
  type OrderInput,
  type Prediction,
  type SampleOrder,
} from "@/lib/types";

async function loadDefaults(): Promise<OrderInput> {
  const info = await getJSON<ModelInfo>("/model-info");
  const order = {} as any;
  for (const [field, schema] of Object.entries(info.input_schema)) {
    order[field] =
      schema.type === "datetime"
        ? "2017-06-14T10:00"
        : (schema.default ?? (schema.type === "number" ? 0 : schema.values?.[0] ?? ""));
  }
  order.days_for_shipment_scheduled =
    info.scheduled_days_by_mode[order.shipping_mode] ?? null;
  return order as OrderInput;
}

function DriverBars({ drivers }: { drivers: ExplainResponse["drivers"] }) {
  const max = Math.max(...drivers.map((d) => Math.abs(d.shap_log_odds)), 0.01);
  return (
    <ul className="space-y-2">
      {drivers.map((d) => {
        const pct = (Math.abs(d.shap_log_odds) / max) * 100;
        const up = d.direction === "increases_risk";
        return (
          <li key={d.feature} className="text-sm">
            <div className="flex justify-between gap-2">
              <span className="font-medium">{d.label}</span>
              <span className="text-slate-500">
                {d.value ?? "—"} · {d.shap_log_odds > 0 ? "+" : ""}
                {d.shap_log_odds.toFixed(3)}
              </span>
            </div>
            <div className="mt-1 h-2 w-full rounded bg-slate-100 dark:bg-slate-800">
              <div
                className={`h-2 rounded ${up ? "bg-red-500" : "bg-emerald-500"}`}
                style={{ width: `${pct}%` }}
              />
            </div>
          </li>
        );
      })}
    </ul>
  );
}

export default function ScorePage() {
  const [info, setInfo] = useState<ModelInfo | null>(null);
  const [samples, setSamples] = useState<SampleOrder[]>([]);
  const [order, setOrder] = useState<OrderInput | null>(null);
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [explain, setExplain] = useState<ExplainResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    Promise.all([
      getJSON<ModelInfo>("/model-info"),
      getJSON<{ samples: SampleOrder[] }>("/samples?limit=100"),
      loadDefaults(),
    ])
      .then(([i, s, o]) => (setInfo(i), setSamples(s.samples), setOrder(o)))
      .catch((e) => setError(String(e)));
  }, []);

  const score = async () => {
    if (!order) return;
    setBusy(true);
    setError(null);
    try {
      const [p, x] = await Promise.all([
        postJSON<{ prediction: Prediction }>("/predict", order),
        postJSON<ExplainResponse>("/explain?top_k=6", order),
      ]);
      setPrediction(p.prediction);
      setExplain(x);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  };

  if (error && !info) return <p className="text-red-600">{error}</p>;
  if (!info || !order) return <p className="text-slate-500">Loading model info…</p>;

  const tier = prediction ? TIER_STYLES[prediction.risk_tier] : null;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold">Score an order</h1>
        <p className="text-sm text-slate-600 dark:text-slate-400">
          Only order-time features are used — no post-shipment columns. Model bundle v
          {info.bundle_version}, operating threshold {info.thresholds.operating} ({" "}
          {info.thresholds.selection_rule}).
        </p>
      </div>

      <section className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
        <OrderForm
          info={info}
          value={order}
          onChange={setOrder}
          samples={samples}
          onLoadSample={(s) => {
            setOrder(s.order);
            setPrediction(null);
            setExplain(null);
          }}
          submitLabel="Predict late risk"
          onSubmit={score}
          busy={busy}
        />
        {error && <p className="mt-3 text-sm text-red-600">{error}</p>}
      </section>

      {prediction && (
        <section className="grid gap-4 lg:grid-cols-3">
          <div className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
            <div className={`inline-block rounded-full px-3 py-1 text-xs font-bold ${tier!.bg} ${tier!.text}`}>
              {tier!.label} RISK
            </div>
            <div className="mt-3 text-4xl font-bold tabular-nums">
              {(prediction.p_late * 100).toFixed(1)}%
            </div>
            <div className="text-sm text-slate-500">probability of arriving late</div>
            <dl className="mt-4 space-y-1 text-sm">
              <div className="flex justify-between">
                <dt className="text-slate-500">Action threshold</dt>
                <dd className="tabular-nums">{(prediction.threshold * 100).toFixed(0)}%</dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-slate-500">Expected delay (p50)</dt>
                <dd className="tabular-nums">{prediction.delay_p50_days.toFixed(1)} d</dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-slate-500">Delay p90</dt>
                <dd className="tabular-nums">{prediction.delay_p90_days.toFixed(1)} d</dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-slate-500">Promise</dt>
                <dd className="tabular-nums">{prediction.scheduled_days} d</dd>
              </div>
              <div className="flex justify-between font-medium">
                <dt>Upgrade recommended</dt>
                <dd>{prediction.predicted_late ? "Yes" : "No"}</dd>
              </div>
            </dl>
          </div>

          <div className="rounded-lg border border-slate-200 bg-white p-5 lg:col-span-2 dark:border-slate-800 dark:bg-slate-900">
            <h2 className="mb-3 text-sm font-semibold uppercase tracking-wide text-slate-500">
              Why — top model drivers (TreeSHAP, log-odds)
            </h2>
            {explain && <DriverBars drivers={explain.drivers} />}
            {explain && (
              <p className="mt-3 text-xs text-slate-500">
                Baseline probability {(explain.base_probability * 100).toFixed(1)}% · {explain.method}
              </p>
            )}
          </div>
        </section>
      )}

      {prediction && (
        <p className="text-sm text-slate-500">
          Want the causes, actions and full report? Run the full five-agent pipeline on the{" "}
          <Link href="/pipeline" className="font-medium underline">
            Agent pipeline
          </Link>{" "}
          page.
        </p>
      )}
    </div>
  );
}
