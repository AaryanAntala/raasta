import type { ForecastRow } from "../api";

/** Forecast of the IRC:82 rating: p10-p90 band and median against months ahead, with the 2.0 and Poor lines. */
export default function FanChart({ rows, now }: { rows: ForecastRow[]; now: number | null }) {
  const pts = [...rows].sort((a, b) => a.horizon_m - b.horizon_m);
  if (!pts.length) return <p className="muted">No forecast: the segment is not assessable.</p>;
  const W = 320, H = 150, L = 34, R = 10, T = 10, B = 26;
  const maxM = Math.max(...pts.map((p) => p.horizon_m), 12);
  const x = (m: number) => L + (m / maxM) * (W - L - R);
  const y = (r: number) => T + ((3 - r) / 2) * (H - T - B); // rating 3 (top) to 1 (bottom)
  const start = now !== null ? [{ horizon_m: 0, rating_p10: now, rating_p50: now, rating_p90: now }] : [];
  const series = [...start, ...pts];
  const band = series.map((p) => `${x(p.horizon_m)},${y(p.rating_p90)}`).join(" ") + " " +
    [...series].reverse().map((p) => `${x(p.horizon_m)},${y(p.rating_p10)}`).join(" ");
  const median = series.map((p) => `${x(p.horizon_m)},${y(p.rating_p50)}`).join(" ");
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="chart" role="img"
      aria-label="Rating forecast: shaded band is the 10th to 90th percentile, the line the median">
      {[1, 2, 3].map((r) => (
        <g key={r}>
          <line x1={L} x2={W - R} y1={y(r)} y2={y(r)} stroke={r === 2 ? "#ef6c00" : "#e0e0e0"} strokeDasharray={r === 2 ? "4 3" : undefined} />
          <text x={L - 6} y={y(r) + 4} textAnchor="end" className="axis">{r.toFixed(1)}</text>
        </g>
      ))}
      <text x={W - R} y={y(2) - 4} textAnchor="end" className="axis warn">2.0: preventive works due</text>
      <polygon points={band} fill="#90caf9" opacity={0.6} />
      <polyline points={median} fill="none" stroke="#0d47a1" strokeWidth={2} />
      {pts.map((p) => (
        <text key={p.horizon_label} x={x(p.horizon_m)} y={H - 8} textAnchor="middle" className="axis">{p.horizon_m}m</text>
      ))}
    </svg>
  );
}
