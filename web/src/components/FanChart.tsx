import type { ForecastRow } from "../api";

/** Rating forecast: the 10th to 90th percentile band and the median by month ahead, with the 2.0 trigger and the Poor limit. */
export default function FanChart({ rows, now }: { rows: ForecastRow[]; now: number | null }) {
  const pts = [...rows].sort((a, b) => a.horizon_m - b.horizon_m);
  if (!pts.length) return <p className="muted small">No forecast: the stretch is not rated.</p>;
  const W = 340, H = 168, L = 34, R = 14, T = 14, B = 26;
  const maxM = Math.max(...pts.map((p) => p.horizon_m), 12);
  const x = (m: number) => L + (m / maxM) * (W - L - R);
  const y = (r: number) => T + ((3 - r) / 2) * (H - T - B); // rating 3 at the top, 1 at the bottom
  const start = now !== null ? [{ horizon_m: 0, rating_p10: now, rating_p50: now, rating_p90: now }] : [];
  const series = [...start, ...pts];
  const band = series.map((p) => `${x(p.horizon_m)},${y(p.rating_p90)}`).join(" ") + " " +
    [...series].reverse().map((p) => `${x(p.horizon_m)},${y(p.rating_p10)}`).join(" ");
  const median = series.map((p) => `${x(p.horizon_m)},${y(p.rating_p50)}`).join(" ");
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="chart" role="img"
      aria-label="Rating forecast. The shaded band is the 10th to 90th percentile; the line is the median.">
      <rect x={L} y={y(2)} width={W - L - R} height={y(1) - y(2)} className="chart-zone-fair" />
      <line x1={L} x2={W - R} y1={y(2)} y2={y(2)} className="chart-trigger" />
      <line x1={L} x2={W - R} y1={y(1)} y2={y(1)} className="chart-poor" />
      {[1, 2, 3].map((r) => (
        <text key={r} x={L - 6} y={y(r) + 4} textAnchor="end" className="axis num">{r.toFixed(1)}</text>
      ))}
      <text x={W - R} y={y(2) - 5} textAnchor="end" className="axis trigger-label">2.0 · preventive works due</text>
      <polygon points={band} className="chart-band" />
      <polyline points={median} className="chart-line" />
      {pts.map((p) => (
        <text key={p.horizon_label} x={x(p.horizon_m)} y={H - 8} textAnchor="middle" className="axis num">
          +{p.horizon_m} mo
        </text>
      ))}
    </svg>
  );
}
