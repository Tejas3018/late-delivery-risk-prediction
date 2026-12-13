import type { BusinessAssumptions, SweepRow } from "./types";

export const API_BASE =
  process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000";

export async function getJSON<T>(path: string, signal?: AbortSignal): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, { cache: "no-store", signal });
  if (!res.ok) throw new Error(`${path} -> ${res.status}: ${await res.text()}`);
  return res.json() as Promise<T>;
}

export async function postJSON<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`${path} -> ${res.status}: ${await res.text()}`);
  return res.json() as Promise<T>;
}

export type NetValue = {
  threshold: number;
  upgrades: number;
  late_avoided: number;
  upgrade_spend: number;
  value_saved: number;
  net_value: number;
};

/**
 * Business simulation for one threshold. Same formula as the training notebook (section 8):
 * for each shipping mode with a faster alternative, flagged orders get upgraded; TP flagged late
 * orders avoid lateness at (empirical_on_time_rate x realization_rate); spend = flagged x cost.
 */
export function computeNetValue(
  row: SweepRow,
  business: BusinessAssumptions,
): NetValue {
  let upgrades = 0;
  let late_avoided = 0;
  let upgrade_spend = 0;
  for (const [mode, stats] of Object.entries(row.per_mode)) {
    const path = business.upgrade_paths[mode];
    if (!path || !path.to) continue;
    const efficacy = path.empirical_on_time_rate * business.realization_rate;
    upgrades += stats.flagged;
    upgrade_spend += stats.flagged * path.cost_usd;
    late_avoided += stats.flagged_late * efficacy;
  }
  const value_saved = late_avoided * business.late_cost_usd;
  return {
    threshold: row.threshold,
    upgrades,
    late_avoided,
    upgrade_spend,
    value_saved,
    net_value: value_saved - upgrade_spend,
  };
}
