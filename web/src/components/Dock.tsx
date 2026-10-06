import type { Finding, SegmentCollection } from "../api";

/**
 * The strip along the road: condition, repair risk and findings on one kilometre axis.
 * Each 100 m cell is a button; the selected stretch is outlined.
 */
export default function Dock({ segments, findings, selectedStart, onSegment }: {
  segments: SegmentCollection;
  findings: Finding[];
  selectedStart: number | null;
  onSegment: (id: string) => void;
}) {
  const feats = [...segments.features].sort((a, b) => a.properties.ch_start_m - b.properties.ch_start_m);
  const end = Math.max(...feats.map((f) => f.properties.ch_end_m), 1);
  const at = (m: number) => `${(m / end) * 100}%`;
  const ticks = Array.from({ length: Math.floor(end / 1000) + 1 }, (_, k) => k);
  const open = findings.filter((f) => ["missing", "damaged", "faded", "obscured"].includes(f.finding_type));

  return (
    <section className="dock" aria-label="Along the road">
      <div className="dock-row">
        <span className="dock-label">Condition</span>
        <div className="dock-track">
          {feats.map((f) => {
            const p = f.properties;
            const label = `Stretch from ${(p.ch_start_m / 1000).toFixed(1)} km: ${p.band ?? "not rated"}`;
            return (
              <button key={p.segment_id} type="button" aria-label={label} title={label}
                className={`cell ${p.band ? `fill-${p.band.toLowerCase()}` : "hatch"}${selectedStart === p.ch_start_m ? " selected" : ""}`}
                onClick={() => onSegment(p.segment_id)} />
            );
          })}
        </div>
      </div>
      <div className="dock-row">
        <span className="dock-label">Repair risk</span>
        <div className="dock-track">
          {feats.map((f) => {
            const v = f.properties.p_below_2_12m;
            return <span key={f.properties.segment_id} className="cell" style={{ background: v === null ? "transparent" : `rgba(180, 35, 24, ${(0.06 + 0.84 * v).toFixed(2)})` }} />;
          })}
        </div>
      </div>
      <div className="dock-row">
        <span className="dock-label">Findings</span>
        <div className="dock-track findings-track">
          {open.map((f) => (
            <span key={f.finding_id} title={`${f.criticality ?? ""} ${f.asset_type ?? ""} at ${(f.chainage_m / 1000).toFixed(2)} km`}
              className={`tick ${f.criticality === "critical" ? "tick-critical" : f.criticality === "major" ? "tick-major" : "tick-advisory"}`}
              style={{ left: at(f.chainage_m) }} />
          ))}
        </div>
      </div>
      <div className="dock-row">
        <span className="dock-label" aria-hidden="true" />
        <div className="dock-track axis" aria-hidden="true">
          {ticks.map((k) => (
            <span key={k} className="axis-tick" style={{ left: at(k * 1000) }}>{k % 5 === 0 || k === ticks.length - 1 ? `${k} km` : ""}</span>
          ))}
        </div>
      </div>
    </section>
  );
}
