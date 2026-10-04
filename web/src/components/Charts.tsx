import { rupees, type FrontierPoint, type Waiting } from "../api";

/** Benefit against budget (median and p10-p90 band) with the chosen budget marked. */
export function FrontierChart({ points, budget }: { points: FrontierPoint[]; budget: number }) {
  if (!points.length) return null;
  const W = 520, H = 200, L = 70, R = 12, T = 10, B = 30;
  const maxX = Math.max(...points.map((p) => p.budget_inr), 1);
  const maxY = Math.max(...points.map((p) => p.benefit_hi), 1);
  const x = (v: number) => L + (v / maxX) * (W - L - R);
  const y = (v: number) => T + (1 - v / maxY) * (H - T - B);
  const band = points.map((p) => `${x(p.budget_inr)},${y(p.benefit_hi)}`).join(" ") + " " +
    [...points].reverse().map((p) => `${x(p.budget_inr)},${y(p.benefit_lo)}`).join(" ");
  const line = points.map((p) => `${x(p.budget_inr)},${y(p.benefit_p50)}`).join(" ");
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="chart" role="img" aria-label="Benefit bought for each budget, with its uncertainty band">
      <polygon points={band} fill="#a5d6a7" opacity={0.6} />
      <polyline points={line} fill="none" stroke="#2e7d32" strokeWidth={2} />
      <line x1={x(Math.min(budget, maxX))} x2={x(Math.min(budget, maxX))} y1={T} y2={H - B} stroke="#212121" strokeDasharray="4 3" />
      <line x1={L} x2={W - R} y1={H - B} y2={H - B} stroke="#9e9e9e" />
      <text x={L} y={H - 10} className="axis">₹0</text>
      <text x={W - R} y={H - 10} textAnchor="end" className="axis">{rupees(maxX)} budget</text>
      <text x={L - 6} y={y(maxY) + 4} textAnchor="end" className="axis">{rupees(maxY)}</text>
      <text x={L - 6} y={H - B} textAnchor="end" className="axis">benefit 0</text>
    </svg>
  );
}

/** What deferring the unfunded works is expected to cost after 3, 6 and 12 months (with range). */
export function WaitingChart({ waiting }: { waiting: Record<"3m" | "6m" | "12m", Waiting> }) {
  const keys = ["3m", "6m", "12m"] as const;
  const max = Math.max(...keys.map((k) => waiting[k].hi), 1);
  const W = 360, H = 150, L = 70, B = 26, T = 10;
  const bw = 50;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="chart" role="img" aria-label="Cost of waiting for the deferred works">
      {keys.map((k, i) => {
        const cx = L + 30 + i * 95;
        const h = (v: number) => ((H - T - B) * v) / max;
        return (
          <g key={k}>
            <rect x={cx - bw / 2} y={H - B - h(waiting[k].mean)} width={bw} height={h(waiting[k].mean)} fill="#ef6c00" />
            <line x1={cx} x2={cx} y1={H - B - h(waiting[k].hi)} y2={H - B - h(waiting[k].lo)} stroke="#212121" />
            <text x={cx} y={H - 8} textAnchor="middle" className="axis">wait {k.replace("m", " months")}</text>
            <text x={cx} y={Math.max(H - B - h(waiting[k].hi) - 4, 10)} textAnchor="middle" className="axis">{rupees(waiting[k].mean)}</text>
          </g>
        );
      })}
    </svg>
  );
}
