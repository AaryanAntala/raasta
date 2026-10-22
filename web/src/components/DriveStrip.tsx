/** One drive through a tunnel, drawn along its length: lit lamps placed by the photos, the stretch measured precisely
 *  enough to call a lamp out, lamps out (red crosses), single-photo calls set aside (grey), the frame on show, and
 *  optional test markers. Clicking the strip picks the place (to jump to the nearest frame). */
export interface StripMarker {
  at_m: number;
  ok: boolean;
  title: string;
}

export default function DriveStrip({ lengthM, lampsAt, spans, outAt = [], suspectsAt = [], currentAt, markers, markersLabel, onPick }: {
  lengthM: number;
  lampsAt: number[];
  spans: [number, number][];
  outAt?: number[];
  suspectsAt?: number[];
  currentAt?: number;
  markers?: StripMarker[];
  markersLabel?: string;
  onPick?: (atM: number) => void;
}) {
  const W = 900, L = 10, R = 10;
  const H = markers?.length ? 124 : 84;
  const len = Math.max(lengthM, ...lampsAt, ...outAt, 1);
  const x = (m: number) => L + (Math.max(0, Math.min(m, len)) / len) * (W - L - R);
  const step = len > 2000 ? 500 : len > 800 ? 200 : 100;
  const ticks = Array.from({ length: Math.floor(len / step) + 1 }, (_, i) => i * step);
  const pick = (e: React.MouseEvent<SVGSVGElement>) => {
    if (!onPick) return;
    const box = e.currentTarget.getBoundingClientRect();
    const px = ((e.clientX - box.left) / box.width) * W;
    onPick(Math.max(0, Math.min(len, ((px - L) / (W - L - R)) * len)));
  };
  return (
    <div className="table-scroll">
      <svg viewBox={`0 0 ${W} ${H}`} className="chart" role="img" aria-label={`Lamps placed along ${Math.round(len)} m of tunnel`}
        style={{ minWidth: 640, cursor: onPick ? "pointer" : undefined }} onClick={pick}>
        {spans.map(([a, b]) => <rect key={a} x={x(a)} y={14} width={Math.max(1, x(b) - x(a))} height={34} className="chart-band" />)}
        {lampsAt.map((m) => <line key={m} x1={x(m)} x2={x(m)} y1={20} y2={42} stroke="#d7a04a" strokeWidth={2}><title>{`lit lamp at ${m.toFixed(1)} m`}</title></line>)}
        {suspectsAt.map((m) => <circle key={`s${m}`} cx={x(m)} cy={8} r={4} fill="var(--mut)"><title>{`called missing in one photo only, at ${m} m: set aside`}</title></circle>)}
        {outAt.map((m) => <text key={`o${m}`} x={x(m)} y={12} textAnchor="middle" fill="var(--poor)" fontSize={15} fontWeight={700}>✕<title>{`lamp out at ${m} m`}</title></text>)}
        {currentAt !== undefined && <line x1={x(currentAt)} x2={x(currentAt)} y1={4} y2={54} stroke="var(--ink)" strokeWidth={2} strokeDasharray="3 2" />}
        {ticks.map((m) => <text key={m} x={x(m)} y={66} textAnchor="middle" className="axis num">{m} m</text>)}
        {markers?.length ? (
          <>
            <text x={L} y={86} className="axis">{markersLabel}</text>
            {markers.map((t) => (
              <g key={t.at_m}>
                <circle cx={x(t.at_m)} cy={106} r={7} fill="none" stroke={t.ok ? "var(--good-ink)" : "var(--poor)"} strokeWidth={2.4} />
                <title>{t.title}</title>
              </g>
            ))}
          </>
        ) : null}
      </svg>
      <p className="muted small" style={{ margin: "4px 0 0" }}>
        <span style={{ color: "#d7a04a" }}>|</span> lit lamp · <span className="chart-band" style={{ background: "rgba(43, 74, 203, 0.14)", padding: "0 6px" }}>&nbsp;</span> measured
        precisely enough to call a lamp out · <span style={{ color: "var(--poor)" }}>✕</span> lamp out
        {suspectsAt.length ? " · grey dot: called in one photo only, set aside" : ""}{onPick ? " · click to see the nearest frame" : ""}
      </p>
    </div>
  );
}
