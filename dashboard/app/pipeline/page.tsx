"use client";

import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import OrderForm from "@/components/OrderForm";
import { API_BASE, getJSON } from "@/lib/api";
import {
  TIER_STYLES,
  type AgentResult,
  type ModelInfo,
  type OrderInput,
  type Prediction,
  type SampleOrder,
} from "@/lib/types";

const AGENT_ICONS: Record<string, string> = {
  prediction: "1",
  risk: "2",
  investigation: "3",
  recommendation: "4",
  report: "5",
};

function StatusBadge({ status }: { status: AgentResult["status"] }) {
  const style =
    status === "ok"
      ? "bg-emerald-500/15 text-emerald-600"
      : status === "fallback"
        ? "bg-sky-500/15 text-sky-600"
        : "bg-red-500/15 text-red-600";
  return <span className={`rounded-full px-2 py-0.5 text-[11px] font-semibold ${style}`}>{status}</span>;
}

function AgentCard({ agent }: { agent: AgentResult }) {
  const d = agent.data ?? {};
  return (
    <div className="rounded-lg border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
      <div className="flex items-center gap-3">
        <span className="flex h-7 w-7 items-center justify-center rounded-full bg-slate-900 text-xs font-bold text-white dark:bg-white dark:text-slate-900">
          {AGENT_ICONS[agent.agent] ?? "·"}
        </span>
        <h3 className="flex-1 font-semibold">{agent.title}</h3>
        <StatusBadge status={agent.status} />
        <span className="w-16 text-right text-xs tabular-nums text-slate-500">
          {agent.duration_ms} ms
        </span>
      </div>

      <div className="mt-3 space-y-2 text-sm">
        {agent.agent === "prediction" && (
          <>
            <p>
              <b>P(late) = {(d.p_late * 100).toFixed(1)}%</b> ·{" "}
              <span className={TIER_STYLES[d.risk_tier as keyof typeof TIER_STYLES]?.text}>
                {TIER_STYLES[d.risk_tier as keyof typeof TIER_STYLES]?.label}
              </span>{" "}
              · delay p50 {d.delay_p50_days} d / p90 {d.delay_p90_days} d
            </p>
            <ul className="space-y-1">
              {(d.drivers ?? []).map((x: any) => (
                <li key={x.feature} className="flex justify-between gap-2 text-slate-600 dark:text-slate-400">
                  <span>
                    {x.label} = {String(x.value)}
                  </span>
                  <span className={x.shap_log_odds >= 0 ? "text-red-500" : "text-emerald-500"}>
                    {x.shap_log_odds > 0 ? "+" : ""}
                    {x.shap_log_odds.toFixed(3)}
                  </span>
                </li>
              ))}
            </ul>
          </>
        )}

        {agent.agent === "risk" && (
          <>
            <p>{d.narrative}</p>
            <p className="text-xs text-slate-500">{d.tier_detail}</p>
          </>
        )}

        {agent.agent === "investigation" && (
          <ul className="space-y-2">
            {(d.causes ?? []).map((c: any, i: number) => (
              <li key={i} className="rounded-md bg-slate-50 p-2 dark:bg-slate-800/60">
                <div className="flex items-baseline justify-between gap-2">
                  <span className="font-medium">{c.cause}</span>
                  <span className="text-xs tabular-nums text-slate-500">
                    {(c.confidence * 100).toFixed(0)}%
                  </span>
                </div>
                <p className="text-xs text-slate-600 dark:text-slate-400">{c.evidence}</p>
              </li>
            ))}
          </ul>
        )}

        {agent.agent === "recommendation" && (
          <ul className="space-y-2">
            {(d.actions ?? []).map((a: any, i: number) => (
              <li key={i} className="rounded-md bg-slate-50 p-2 dark:bg-slate-800/60">
                <div className="flex items-baseline gap-2">
                  <span
                    className={`rounded px-1.5 py-0.5 text-[10px] font-bold uppercase ${
                      a.priority === "high"
                        ? "bg-red-500/15 text-red-600"
                        : a.priority === "medium"
                          ? "bg-amber-500/15 text-amber-600"
                          : "bg-slate-500/15 text-slate-600"
                    }`}
                  >
                    {a.priority}
                  </span>
                  <span className="font-medium">{a.action}</span>
                </div>
                <p className="mt-1 text-xs text-slate-600 dark:text-slate-400">
                  {a.expected_impact} <i>({a.cost_note})</i>
                </p>
              </li>
            ))}
          </ul>
        )}

        {agent.agent === "report" && (
          <article className="prose prose-sm dark:prose-invert max-w-none">
            <ReactMarkdown>{d.report_markdown ?? ""}</ReactMarkdown>
          </article>
        )}
      </div>

      <p className="mt-2 text-[11px] uppercase tracking-wide text-slate-400">
        source: {d.source ?? "model"}
      </p>
    </div>
  );
}

async function loadDefaults(): Promise<OrderInput> {
  const info = await getJSON<ModelInfo>("/model-info");
  const order = {} as any;
  for (const [field, schema] of Object.entries(info.input_schema)) {
    order[field] =
      schema.type === "datetime"
        ? "2017-06-14T15:00"
        : (schema.default ?? (schema.type === "number" ? 0 : schema.values?.[0] ?? ""));
  }
  order.shipping_mode = "Second Class";
  order.days_for_shipment_scheduled =
    info.scheduled_days_by_mode[order.shipping_mode] ?? null;
  return order as OrderInput;
}

export default function PipelinePage() {
  const [info, setInfo] = useState<ModelInfo | null>(null);
  const [samples, setSamples] = useState<SampleOrder[]>([]);
  const [order, setOrder] = useState<OrderInput | null>(null);
  const [agents, setAgents] = useState<AgentResult[]>([]);
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    Promise.all([
      getJSON<ModelInfo>("/model-info"),
      getJSON<{ samples: SampleOrder[] }>("/samples?limit=100"),
      loadDefaults(),
    ])
      .then(([i, s, o]) => (setInfo(i), setSamples(s.samples), setOrder(o)))
      .catch((e) => setError(String(e)));
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, [agents.length]);

  const run = async () => {
    if (!order) return;
    setRunning(true);
    setError(null);
    setAgents([]);
    setPrediction(null);
    try {
      const res = await fetch(`${API_BASE}/pipeline/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ order }),
      });
      if (!res.ok || !res.body) throw new Error(`stream failed: ${res.status}`);
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const chunks = buffer.split("\n\n");
        buffer = chunks.pop() ?? "";
        for (const chunk of chunks) {
          const event = /^event: (.+)$/m.exec(chunk)?.[1];
          const data = /^data: (.+)$/m.exec(chunk)?.[1];
          if (!event || !data) continue;
          const payload = JSON.parse(data);
          if (event === "agent") setAgents((prev) => [...prev, payload as AgentResult]);
          if (event === "done") setPrediction(payload.prediction as Prediction);
        }
      }
    } catch (e) {
      setError(String(e));
    } finally {
      setRunning(false);
    }
  };

  if (error && !info) return <p className="text-red-600">{error}</p>;
  if (!info || !order) return <p className="text-slate-500">Loading model info…</p>;

  const tier = prediction ? TIER_STYLES[prediction.risk_tier] : null;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold">Five-agent pipeline</h1>
        <p className="text-sm text-slate-600 dark:text-slate-400">
          Model prediction → risk assessment → root-cause investigation → recommendations → executive
          report. Steps stream in as they finish. LLM {info.llm.available ? `on (${info.llm.model})` : "off — deterministic fallbacks in use"}.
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
            setAgents([]);
            setPrediction(null);
          }}
          submitLabel="Run pipeline"
          onSubmit={run}
          busy={running}
        />
        {error && <p className="mt-3 text-sm text-red-600">{error}</p>}
      </section>

      {prediction && (
        <div className="flex items-center gap-4 rounded-lg border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
          <span className={`rounded-full px-3 py-1 text-xs font-bold ${tier!.bg} ${tier!.text}`}>
            {tier!.label}
          </span>
          <span className="text-2xl font-bold tabular-nums">
            {(prediction.p_late * 100).toFixed(1)}%
          </span>
          <span className="text-sm text-slate-500">
            P(late) · threshold {(prediction.threshold * 100).toFixed(0)}% ·{" "}
            {prediction.delay_p50_days.toFixed(1)} d expected delay
          </span>
        </div>
      )}

      <div className="space-y-3">
        {agents.map((a, i) => (
          <AgentCard key={`${a.agent}-${i}`} agent={a} />
        ))}
        {running && agents.length < 5 && (
          <p className="text-sm text-slate-500">Agent {agents.length + 1} is thinking…</p>
        )}
      </div>
      <div ref={bottomRef} />
    </div>
  );
}
