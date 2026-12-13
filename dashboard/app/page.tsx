import Link from "next/link";

const CARDS = [
  {
    href: "/score",
    title: "Score an order",
    body: "Enter order-time features, get P(late), expected delay (p50/p90), a risk tier and the top SHAP drivers.",
  },
  {
    href: "/pipeline",
    title: "Run the agent pipeline",
    body: "Prediction → risk assessment → root-cause investigation → recommendations → executive report, streamed live.",
  },
  {
    href: "/overview",
    title: "Overview & business value",
    body: "Late-rate trends by mode and region, test metrics, and a threshold slider with the cost/benefit simulation.",
  },
];

export default function Home() {
  return (
    <div className="space-y-8">
      <section>
        <h1 className="text-2xl font-bold tracking-tight">Late-Delivery Risk Prediction</h1>
        <p className="mt-2 max-w-2xl text-slate-600 dark:text-slate-400">
          An order-time risk platform: an XGBoost model trained on 172k DataCo orders (leakage-free,
          chronological split) plus five OpenAI agents that turn a probability into an operational
          recommendation.
        </p>
      </section>
      <section className="grid gap-4 sm:grid-cols-3">
        {CARDS.map((c) => (
          <Link
            key={c.href}
            href={c.href}
            className="rounded-lg border border-slate-200 bg-white p-5 shadow-sm transition hover:border-slate-400 dark:border-slate-800 dark:bg-slate-900 dark:hover:border-slate-600"
          >
            <h2 className="font-semibold">{c.title}</h2>
            <p className="mt-2 text-sm text-slate-600 dark:text-slate-400">{c.body}</p>
          </Link>
        ))}
      </section>
    </div>
  );
}
