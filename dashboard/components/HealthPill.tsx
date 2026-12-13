"use client";

import { useEffect, useState } from "react";
import { getJSON } from "@/lib/api";
import type { Health } from "@/lib/types";

export default function HealthPill() {
  const [health, setHealth] = useState<Health | null>(null);
  const [error, setError] = useState(false);

  useEffect(() => {
    let alive = true;
    const load = () =>
      getJSON<Health>("/health")
        .then((h) => alive && (setHealth(h), setError(false)))
        .catch(() => alive && setError(true));
    load();
    const id = setInterval(load, 15000);
    return () => {
      alive = false;
      clearInterval(id);
    };
  }, []);

  if (error || !health) {
    return (
      <span className="rounded-full bg-red-500/15 px-3 py-1 text-xs font-medium text-red-600">
        API offline
      </span>
    );
  }
  const ok = health.status === "ok";
  return (
    <span
      className={`rounded-full px-3 py-1 text-xs font-medium ${
        ok ? "bg-emerald-500/15 text-emerald-600" : "bg-amber-500/15 text-amber-600"
      }`}
      title={`bundle v${health.bundle_version ?? "?"} · LLM ${health.llm_available ? health.model : "off (fallback mode)"}`}
    >
      {ok ? "API ok" : "degraded"}
      {health.bundle_version ? ` · v${health.bundle_version}` : ""}
      {health.llm_available ? " · LLM on" : " · LLM off"}
    </span>
  );
}
