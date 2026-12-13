"use client";

import { useMemo } from "react";
import type { FieldSchema, ModelInfo, OrderInput, SampleOrder } from "@/lib/types";

type Props = {
  info: ModelInfo;
  value: OrderInput;
  onChange: (next: OrderInput) => void;
  samples?: SampleOrder[];
  onLoadSample?: (sample: SampleOrder) => void;
  submitLabel: string;
  onSubmit: () => void;
  busy?: boolean;
};

function inputProps(schema: FieldSchema) {
  if (schema.type === "number") {
    return { type: "number" as const, step: schema.max && schema.max <= 1 ? 0.01 : 1,
             min: schema.min, max: schema.max };
  }
  if (schema.type === "datetime") return { type: "datetime-local" as const };
  return { type: "text" as const };
}

export default function OrderForm({
  info, value, onChange, samples, onLoadSample, submitLabel, onSubmit, busy,
}: Props) {
  const schema = info.input_schema;
  const hierarchy = info.hierarchy;

  const regions = useMemo(
    () => Object.keys(hierarchy.market_region_country[value.market] ?? {}),
    [hierarchy, value.market],
  );
  const countries = useMemo(
    () => hierarchy.market_region_country[value.market]?.[value.order_region] ?? [],
    [hierarchy, value.market, value.order_region],
  );
  const states = useMemo(
    () => hierarchy.country_states[value.order_country] ?? [],
    [hierarchy, value.order_country],
  );
  const categories = useMemo(
    () => hierarchy.department_categories[value.department_name] ?? [],
    [hierarchy, value.department_name],
  );

  const set = (k: string, v: any) => {
    const next: any = { ...value, [k]: v };
    if (k === "market") {
      const regs = Object.keys(hierarchy.market_region_country[v] ?? {});
      next.order_region = regs[0] ?? "";
      const cs = hierarchy.market_region_country[v]?.[next.order_region] ?? [];
      next.order_country = cs[0] ?? "";
      next.order_state = hierarchy.country_states[next.order_country]?.[0] ?? "";
    }
    if (k === "order_region") {
      const cs = hierarchy.market_region_country[value.market]?.[v] ?? [];
      next.order_country = cs[0] ?? "";
      next.order_state = hierarchy.country_states[next.order_country]?.[0] ?? "";
    }
    if (k === "order_country") next.order_state = hierarchy.country_states[v]?.[0] ?? "";
    if (k === "department_name") {
      next.category_name = hierarchy.department_categories[v]?.[0] ?? "";
    }
    if (k === "shipping_mode") {
      next.days_for_shipment_scheduled = info.scheduled_days_by_mode[v] ?? null;
    }
    onChange(next as OrderInput);
  };

  const optionsFor = (field: string): string[] => {
    if (field === "order_region") return regions;
    if (field === "order_country") return countries;
    if (field === "order_state") return states;
    if (field === "category_name") return categories;
    return schema[field]?.values ?? [];
  };

  const fields = Object.keys(schema);
  const selectFields = fields.filter((f) => schema[f].type === "categorical");
  const numberFields = fields.filter((f) => schema[f].type === "number");
  const dateField = fields.find((f) => schema[f].type === "datetime");

  return (
    <div className="space-y-4">
      {samples && samples.length > 0 && (
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs uppercase tracking-wide text-slate-500">Load test order</span>
          <select
            className="rounded-md border border-slate-300 bg-white px-2 py-1.5 text-sm dark:border-slate-600 dark:bg-slate-900"
            defaultValue=""
            onChange={(e) => {
              const s = samples.find((x) => x.sample_id === e.target.value);
              if (s && onLoadSample) onLoadSample(s);
              e.target.value = "";
            }}
          >
            <option value="">Choose a sample…</option>
            {samples.map((s) => (
              <option key={s.sample_id} value={s.sample_id}>
                {s.sample_id} · {s.order.shipping_mode} · {s.order.order_region} ·{" "}
                {s.actual.is_late ? "actually late" : "on time"}
              </option>
            ))}
          </select>
        </div>
      )}

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
        {dateField && (
          <label className="block text-sm">
            <span className="mb-1 block text-slate-500">{dateField}</span>
            <input
              className="w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-600 dark:bg-slate-900"
              type="datetime-local"
              value={(value as any)[dateField]?.slice(0, 16) ?? ""}
              onChange={(e) => set(dateField, e.target.value)}
            />
          </label>
        )}

        {selectFields.map((f) => {
          const opts = optionsFor(f);
          const current = (value as any)[f] as string;
          const known = opts.includes(current) ? current : opts[0];
          return (
            <label key={f} className="block text-sm">
              <span className="mb-1 block text-slate-500">{f}</span>
              <select
                className="w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-600 dark:bg-slate-900"
                value={known}
                onChange={(e) => set(f, e.target.value)}
              >
                {(known === current ? opts : [current, ...opts]).map((o) => (
                  <option key={o} value={o}>{o}</option>
                ))}
              </select>
            </label>
          );
        })}

        {numberFields.map((f) => {
          const s = schema[f];
          return (
            <label key={f} className="block text-sm">
              <span className="mb-1 block text-slate-500">
                {f}
                {f === "days_for_shipment_scheduled" && (
                  <span className="ml-1 text-slate-400">(from shipping mode)</span>
                )}
              </span>
              <input
                className="w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-600 dark:bg-slate-900"
                {...inputProps(s)}
                value={(value as any)[f] ?? ""}
                onChange={(e) => set(f, e.target.value === "" ? null : Number(e.target.value))}
              />
            </label>
          );
        })}
      </div>

      <button
        onClick={onSubmit}
        disabled={busy}
        className="rounded-md bg-slate-900 px-5 py-2.5 text-sm font-semibold text-white hover:bg-slate-700 disabled:opacity-50 dark:bg-white dark:text-slate-900 dark:hover:bg-slate-200"
      >
        {busy ? "Working…" : submitLabel}
      </button>
    </div>
  );
}
