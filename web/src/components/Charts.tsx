import { rupees, type FrontierPoint, type Waiting } from "../api";

/** Benefit against budget (median and 10th to 90th percentile band) with the chosen budget marked. */
export function FrontierChart({ points, budget }: { points: FrontierPoint[]; budget: number }) {
  if (!points.length) return null;
  const W = 560, H = 210, L = 74, R = 14, T = 12, B = 30;
  const maxX = Math.max(...points.map((p) => p.budget_inr), 1);
  const maxY = Math.max(...points.map((p) => p.benefit_hi), 1);
  const x = (v: number) => L + (v / maxX) * (W - L - R);
  const y = (v: number) => T + (1 - v / maxY) * (H - T - B);
  const band = points.map((p) => `${x(p.budget_inr)},${y(p.benefit_hi)}`).join(" ") + " " +
    [...points].reverse().map((p) => `${x(p.budget_inr)},${y(p.benefit_lo)}`).join(" ");
  const line = points.map((p) => `${x(p.budget_inr)},${y(p.benefit_p50)}`).join(" ");
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="chart" role="img" aria-label="Benefit bought for each budget, with its likely range">
      <polygon points={band} className="chart-band" />
      <polyline points={line} className="chart-line" />
      <line x1={x(Math.min(budget, maxX))} x2={x(Math.min(budget, maxX))} y1={T} y2={H - B} className="chart-marker" />
      <line x1={L} x2={W - R} y1={H - B} y2={H - B} className="chart-axis" />
      <text x={L} y={H - 10} className="axis">₹0</text>
      <text x={W - R} y={H - 10} textAnchor="end" className="axis">{rupees(maxX)} budget</text>
      <text x={L - 8} y={y(maxY) + 4} textAnchor="end" className="axis num">{rupees(maxY)}</text>
      <text x={L - 8} y={H - B} textAnchor="end" className="axis num">0</text>
      <text x={L - 8} y={y(maxY) + 18} textAnchor="end" className="axis">saving</text>
    </svg>
  );
}

/** What deferring the unfunded works is expected to cost after 3, 6 and 12 months (with range). */
export function WaitingChart({ waiting }: { waiting: Record<"3m" | "6m" | "12m", Waiting> }) {
  const keys = ["3m", "6m", "12m"] as const;
  const max = Math.max(...keys.map((k) => waiting[k].hi), 1);
  const W = 360, H = 160, B = 28, T = 22;
  const bw = 52;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="chart" role="img" aria-label="Expected extra cost of waiting for the works not funded">
      {keys.map((k, i) => {
        const cx = 60 + i * 110;
        const h = (v: number) => ((H - T - B) * v) / max;
        return (
          <g key={k}>
            <rect x={cx - bw / 2} y={H - B - h(waiting[k].mean)} width={bw} height={h(waiting[k].mean)} className="chart-bar" rx={3} />
            <line x1={cx} x2={cx} y1={H - B - h(waiting[k].hi)} y2={H - B - h(waiting[k].lo)} className="chart-axis" />
            <text x={cx} y={H - 9} textAnchor="middle" className="axis">wait {k.replace("m", " months")}</text>
            <text x={cx} y={H - B - h(waiting[k].hi) - 6} textAnchor="middle" className="axis num">{rupees(waiting[k].mean)}</text>
          </g>
        );
      })}
    </svg>
  );
}
