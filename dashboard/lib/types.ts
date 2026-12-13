// Types mirroring the FastAPI schemas (api/schemas.py).

export type Tier = "low" | "medium" | "high" | "critical";

export type OrderInput = {
  order_date: string;
  shipping_mode: string;
  market: string;
  order_region: string;
  order_country: string;
  order_state: string;
  customer_segment: string;
  department_name: string;
  category_name: string;
  payment_type: string;
  product_price: number;
  order_item_quantity: number;
  order_item_discount_rate: number;
  days_for_shipment_scheduled?: number | null;
};

export type Prediction = {
  p_late: number;
  predicted_late: boolean;
  threshold: number;
  delay_p50_days: number;
  delay_p90_days: number;
  risk_tier: Tier;
  scheduled_days: number;
};

export type Driver = {
  feature: string;
  label: string;
  value: string | number | null;
  shap_log_odds: number;
  direction: "increases_risk" | "decreases_risk";
};

export type ExplainResponse = {
  p_late: number;
  base_probability: number;
  drivers: Driver[];
  method: string;
};

export type AgentResult = {
  agent: string;
  title: string;
  status: "ok" | "fallback" | "error";
  duration_ms: number;
  data: Record<string, any>;
};

export type PipelineResponse = {
  order: OrderInput;
  prediction: Prediction;
  agents: AgentResult[];
};

export type Health = {
  status: "ok" | "degraded";
  bundle_loaded: boolean;
  bundle_version: string | null;
  llm_available: boolean;
  model: string | null;
  warnings: string[];
};

export type FieldSchema = {
  type: "categorical" | "number" | "datetime";
  values?: string[];
  min?: number;
  max?: number;
  default?: string | number;
};

export type ModelInfo = {
  bundle_version: string;
  thresholds: { operating: number; f1_optimal: number; selected_on: string; selection_rule: string };
  risk_tiers: Record<string, number>;
  input_schema: Record<string, FieldSchema>;
  hierarchy: {
    market_region_country: Record<string, Record<string, string[]>>;
    country_states: Record<string, string[]>;
    department_categories: Record<string, string[]>;
  };
  scheduled_days_by_mode: Record<string, number>;
  metrics: Record<string, Record<string, Record<string, number | string | null>>>;
  business_assumptions: BusinessAssumptions;
  llm: { available: boolean; model: string | null };
  global_importance: { group: string; label: string; mean_abs_shap: number }[];
};

export type BusinessAssumptions = {
  late_cost_usd: number;
  realization_rate: number;
  upgrade_paths: Record<string, { to: string | null; cost_usd: number; empirical_on_time_rate: number }>;
};

export type SweepRow = {
  threshold: number;
  tp: number;
  fp: number;
  fn: number;
  tn: number;
  precision: number;
  recall: number;
  f1: number;
  per_mode: Record<string, { flagged: number; flagged_late: number; orders: number; late: number }>;
};

export type Overview = {
  data_summary: {
    rows_raw: number; rows_excluded: number; rows_model: number;
    late_rate: number; date_min: string; date_max: string;
  };
  split: Record<string, Record<string, string | number>>;
  late_rate_by: Record<string, { key: string; orders: number; late_rate: number; avg_delay: number }[]>;
  lanes: { shipping_mode: string; market: string; orders: number; late_rate: number; predicted_risk_test: number | null }[];
  monthly: { month: string; orders: number; late_rate: number; predicted_late_rate: number | null }[];
  test_threshold_sweep: SweepRow[];
  business_defaults: BusinessAssumptions;
  recommended_threshold: number;
  risk_tiers: Record<string, number>;
  global_importance: { group: string; label: string; mean_abs_shap: number }[];
  test_metrics: Record<string, Record<string, Record<string, number>>>;
};

export type SampleOrder = {
  sample_id: string;
  order: OrderInput;
  actual: { is_late: number; delay_days: number };
  model: { p_late: number; delay_p50: number; delay_p90: number };
};

export const TIER_STYLES: Record<Tier, { bg: string; text: string; label: string }> = {
  low: { bg: "bg-emerald-500/15", text: "text-emerald-600", label: "LOW" },
  medium: { bg: "bg-amber-500/15", text: "text-amber-600", label: "MEDIUM" },
  high: { bg: "bg-orange-500/15", text: "text-orange-600", label: "HIGH" },
  critical: { bg: "bg-red-500/15", text: "text-red-600", label: "CRITICAL" },
};
