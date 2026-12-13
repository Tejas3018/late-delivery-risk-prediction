"use client";

import { useEffect, useMemo, useState } from "react";
import {
  Bar, BarChart, CartesianGrid, ComposedChart, Line, ReferenceLine,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { computeNetValue, getJSON } from "@/lib/api";
import type { BusinessAssumptions, Overview } from "@/lib/types";

const fmtMoney = (n: number) =>
  n.toLocaleString(undefined, { style: "currency", currency: "USD", maximumFractionDigits: 0 });

function Card({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="rounded-lg border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
      <h2 className="mb-3 text-sm font-semibold uppercase tracking-wide text-slate-500">{title}</h2>
      {children}
    </section>
  );
}

function Chart({ data, xKey, yKey, color = "#2563eb", height = 220 }: {
  data: any[]; xKey: string; yKey: string; color?: string; height?: number;
}) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={data} margin={{ top: 5, right: 8, left: -18, bottom: 40 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#94a3b8" opacity={0.3} />
        <XAxis dataKey={xKey} angle={-35} textAnchor="end" tick={{ fontSize: 11 }} interval={0} />
        <YAxis tick={{ fontSize: 11 }} />
        <Tooltip formatter={(v: any, name: any) =>
          name === "late_rate" ? `${(v * 100).toFixed(1)}%` : v} />
        <Bar dataKey={yKey} fill={color} radius={[3, 3, 0, 0]} />
      </BarChart>
    </ResponsiveContainer>
  );
}

export default function OverviewPage() {
  const [ov, setOv] = useState<Overview | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [threshold, setThreshold] = useState(0.4);
  const [business, setBusiness] = useState<BusinessAssumptions | null>(null);

  useEffect(() => {
    getJSON<Overview>("/overview")
      .then((o) => {
        setOv(o);
        setThreshold(o.recommended_threshold);
        setBusiness(structuredClone(o.business_defaults));
      })
      .catch((e) => setError(String(e)));
  }, []);

  const sweep = useMemo(() => ov?.test_threshold_sweep ?? [], [ov]);
  const curve = useMemo(
    () => (business ? sweep.map((row) => computeNetValue(row, business)) : []),
    [sweep, business],
  );
  const atT = useMemo(() => {
    const row = sweep.find((r) => Math.abs(r.threshold - threshold) < 0.005);
    if (!row || !business) return null;
    return { row, net: computeNetValue(row, business) };
  }, [sweep, threshold, business]);

  const best = useMemo(() => {
    if (!curve.length) return null;
    return curve.reduce((a, b) => (b.net_value > a.net_value ? b : a));
  }, [curve]);

  if (error) return <p className="text-red-600">{error}</p>;
  if (!ov || !business) return <p className="text-slate-500">Loading overview…</p>;

  const monthly = ov.monthly.map((m) => ({ ...m, month: m.month.slice(2) }));
  const modes = (ov.late_rate_by.shipping_mode ?? []).slice(0, 8);
  const regions = (ov.late_rate_by.order_region ?? []).slice(0, 12);
  const importance = ov.global_importance.slice(0, 12).reverse();
  const cls = ov.test_metrics.classifier ?? {};
  const testRows = Object.entries(cls);
  const mainRow =
    testRows.find(([k]) => k.includes("t*="))?.[1] ??
    testRows.find(([k]) => k.startsWith("xgboost"))?.[1] ??
    ({} as Record<string, number>);
  const f1opt = testRows.find(([k]) => k.includes("f1opt"))?.[0].split("=")[1] ?? "—";

  const setCost = (patch: Partial<BusinessAssumptions>) => setBusiness({ ...business, ...patch });
  const setUpgradeCost = (mode: string, cost: number) =>
    setBusiness({
      ...business,
      upgrade_paths: {
        ...business.upgrade_paths,
        [mode]: { ...business.upgrade_paths[mode], cost_usd: cost },
      },
    });

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold">Overview & business value</h1>
        <p className="text-sm text-slate-600 dark:text-slate-400">
          {ov.data_summary.rows_model.toLocaleString()} order lines ({ov.data_summary.date_min.slice(0, 10)} →{" "}
          {ov.data_summary.date_max.slice(0, 10)}), overall late rate{" "}
          {(ov.data_summary.late_rate * 100).toFixed(1)}%. Threshold chosen on validation by {""}
          {ov.risk_tiers ? "net business value" : ""} and evaluated once on the held-out test split.
        </p>
      </div>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {[
          { label: "Test ROC-AUC", value: (mainRow.roc_auc ?? 0).toFixed(3) },
          { label: "Test PR-AUC", value: (mainRow.pr_auc ?? 0).toFixed(3) },
          { label: "F1 @ operating t", value: (mainRow.f1 ?? 0).toFixed(3) },
          { label: "Recommended threshold", value: ov.recommended_threshold.toFixed(2) },
        ].map((k) => (
          <div key={k.label} className="rounded-lg border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
            <div className="text-xs uppercase tracking-wide text-slate-500">{k.label}</div>
            <div className="mt-1 text-2xl font-bold tabular-nums">{k.value}</div>
          </div>
        ))}
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <Card title="Late rate by shipping mode">
          <Chart data={modes} xKey="key" yKey="late_rate" />
        </Card>
        <Card title="Late rate by market / region">
          <Chart data={regions} xKey="key" yKey="late_rate" color="#7c3aed" />
        </Card>
        <Card title="Monthly late rate (actual vs. predicted on test)">
          <ResponsiveContainer width="100%" height={220}>
            <ComposedChart data={monthly} margin={{ top: 5, right: 8, left: -18, bottom: 30 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#94a3b8" opacity={0.3} />
              <XAxis dataKey="month" tick={{ fontSize: 10 }} interval={2} />
              <YAxis tick={{ fontSize: 11 }} domain={[0, 1]} />
              <Tooltip formatter={(v: any, name: any) =>
                name.includes("late") || name.includes("rate") ? `${(v * 100).toFixed(1)}%` : v} />
              <Line type="monotone" dataKey="late_rate" stroke="#2563eb" dot={false} name="actual late rate" />
              <Line type="monotone" dataKey="predicted_late_rate" stroke="#dc2626" dot={false}
                    strokeDasharray="5 4" name="predicted (test)" />
            </ComposedChart>
          </ResponsiveContainer>
        </Card>
        <Card title="Global model drivers (mean |SHAP|)">
          <Chart data={importance} xKey="label" yKey="mean_abs_shap" color="#0891b2" />
        </Card>
      </div>

      <Card title="Business simulation — pick a threshold, edit the costs">
        <div className="grid gap-6 lg:grid-cols-2">
          <div className="space-y-4">
            <div>
              <label className="flex items-baseline justify-between text-sm">
                <span>Upgrade threshold</span>
                <span className="font-mono font-bold tabular-nums">{threshold.toFixed(2)}</span>
              </label>
              <input
                type="range" min={0.05} max={0.95} step={0.01} value={threshold}
                onChange={(e) => setThreshold(Number(e.target.value))}
                className="mt-2 w-full accent-slate-900 dark:accent-white"
              />
              <div className="flex justify-between text-xs text-slate-500">
                <button className="underline" onClick={() => setThreshold(ov.recommended_threshold)}>
                  model optimum ({ov.recommended_threshold.toFixed(2)})
                </button>
                <span>
                  F1 optimum {f1opt}
                </span>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3 text-sm">
              <label className="block">
                <span className="mb-1 block text-slate-500">Cost of one late order ($)</span>
                <input type="number" min={0} step={1} value={business.late_cost_usd}
                       onChange={(e) => setCost({ late_cost_usd: Number(e.target.value) })}
                       className="w-full rounded-md border border-slate-300 bg-white px-2 py-1.5 dark:border-slate-600 dark:bg-slate-900" />
              </label>
              <label className="block">
                <span className="mb-1 block text-slate-500">Upgrade success rate (%)</span>
                <input type="number" min={0} max={100} step={5}
                       value={Math.round(business.realization_rate * 100)}
                       onChange={(e) => setCost({ realization_rate: Number(e.target.value) / 100 })}
                       className="w-full rounded-md border border-slate-300 bg-white px-2 py-1.5 dark:border-slate-600 dark:bg-slate-900" />
              </label>
              {Object.entries(business.upgrade_paths)
                .filter(([, p]) => p.to)
                .map(([mode, p]) => (
                  <label key={mode} className="block">
                    <span className="mb-1 block text-slate-500">
                      Upgrade {mode} → {p.to} ($)
                    </span>
                    <input type="number" min={0} step={1} value={p.cost_usd}
                           onChange={(e) => setUpgradeCost(mode, Number(e.target.value))}
                           className="w-full rounded-md border border-slate-300 bg-white px-2 py-1.5 dark:border-slate-600 dark:bg-slate-900" />
                  </label>
                ))}
            </div>
          </div>

          <div className="space-y-3">
            {atT && (
              <div className="grid grid-cols-2 gap-2 text-sm sm:grid-cols-3">
                {[
                  ["Orders flagged", atT.net.upgrades.toLocaleString()],
                  ["Late avoided", atT.net.late_avoided.toFixed(0)],
                  ["Upgrade spend", fmtMoney(atT.net.upgrade_spend)],
                  ["Value saved", fmtMoney(atT.net.value_saved)],
                  ["Net value", fmtMoney(atT.net.net_value)],
                  ["Precision / recall", `${(atT.row.precision * 100).toFixed(0)}% / ${(atT.row.recall * 100).toFixed(0)}%`],
                ].map(([k, v]) => (
                  <div key={k} className="rounded-md bg-slate-50 p-2 dark:bg-slate-800/60">
                    <div className="text-[11px] uppercase tracking-wide text-slate-500">{k}</div>
                    <div className={`font-semibold tabular-nums ${k === "Net value" ? (atT.net.net_value >= 0 ? "text-emerald-600" : "text-red-600") : ""}`}>
                      {v}
                    </div>
                  </div>
                ))}
              </div>
            )}

            <ResponsiveContainer width="100%" height={220}>
              <ComposedChart data={curve} margin={{ top: 5, right: 8, left: 0, bottom: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#94a3b8" opacity={0.3} />
                <XAxis dataKey="threshold" tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} tickFormatter={(v) => `${Math.round(v / 1000)}k`} />
                <Tooltip formatter={(v: any) => fmtMoney(v)} />
                <ReferenceLine x={ov.recommended_threshold} stroke="#dc2626" strokeDasharray="4 3" />
                <Line type="monotone" dataKey="value_saved" stroke="#16a34a" dot={false} name="value saved" />
                <Line type="monotone" dataKey="upgrade_spend" stroke="#ea580c" dot={false} name="upgrade spend" />
                <Line type="monotone" dataKey="net_value" stroke="#0f172a" strokeWidth={2.5} dot={false}
                      name="net value" />
              </ComposedChart>
            </ResponsiveContainer>
            <p className="text-xs text-slate-500">
              Test-split simulation. Best net value on this cost setting:{" "}
              <b>{best ? fmtMoney(best.net_value) : "—"} at t = {best ? best.threshold.toFixed(2) : "—"}</b>.
              Red line = the model&apos;s chosen operating threshold (validation).
            </p>
          </div>
        </div>
      </Card>

      <Card title="Held-out test metrics (thresholds chosen on validation)">
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-slate-200 text-left text-xs uppercase tracking-wide text-slate-500 dark:border-slate-800">
                {["model", "roc_auc", "pr_auc", "f1", "precision", "recall_late", "brier"].map((h) => (
                  <th key={h} className="py-2 pr-4 font-medium">{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {Object.entries(cls).map(([name, m]) => (
                <tr key={name} className="border-b border-slate-100 dark:border-slate-800/60">
                  <td className="py-2 pr-4 font-medium">{name}</td>
                  {["roc_auc", "pr_auc", "f1", "precision", "recall_late", "brier"].map((k) => (
                    <td key={k} className="py-2 pr-4 tabular-nums">
                      {typeof m[k] === "number" ? (m[k] as number).toFixed(4) : "—"}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}
