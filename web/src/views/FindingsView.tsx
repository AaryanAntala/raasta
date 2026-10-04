import { useMemo, useState } from "react";
import { api, km, label, type Corridor, type Finding } from "../api";
import { EvidenceStrip } from "../components/Evidence";
import Review from "../components/Review";
import { ErrorNote, Loading, useLoad } from "../components/Status";

const TYPES = ["missing", "damaged", "faded", "obscured", "not_assessable", "present_ok"] as const;
const WHAT: Record<string, string> = {
  missing: "Required but not found",
  damaged: "Damaged",
  faded: "Faded",
  obscured: "Obscured",
  not_assessable: "Cannot be checked from this imagery",
  present_ok: "Present and in order",
};

export default function FindingsView({ corridor, onSegment }: { corridor: Corridor; onSegment: (id: string) => void }) {
  const [findings, error] = useLoad(() => api.findings(corridor.id), [corridor.id]);
  const [risk] = useLoad(() => api.atRisk(corridor.id), [corridor.id]);
  const [type, setType] = useState<string>("missing");
  const [crit, setCrit] = useState<string>("");
  const [open, setOpen] = useState<string | null>(null);
  const shown = useMemo(
    () => (findings ?? []).filter((f) => (!type || f.finding_type === type) && (!crit || f.criticality === crit)),
    [findings, type, crit],
  );
  if (error) return <ErrorNote error={error} />;
  if (!findings) return <Loading what="findings" />;
  return (
    <div className="two-col">
      <section>
        <h2>Compliance findings</h2>
        <p className="muted small">
          What the IRC rules require at each curve, junction, school and bridge, compared with what the imagery shows.
          A requirement the imagery cannot check is listed as such, never as missing.
        </p>
        <div className="filters">
          <label>Type{" "}
            <select value={type} onChange={(e) => setType(e.target.value)}>
              <option value="">all</option>
              {TYPES.map((t) => <option key={t} value={t}>{WHAT[t]} ({findings.filter((f) => f.finding_type === t).length})</option>)}
            </select>
          </label>
          <label>Criticality{" "}
            <select value={crit} onChange={(e) => setCrit(e.target.value)}>
              <option value="">all</option>
              <option value="critical">critical</option>
              <option value="major">major</option>
              <option value="advisory">advisory</option>
            </select>
          </label>
          <a className="button" href={api.exportUrl(corridor.id, "findings")}>Download CSV</a>
        </div>
        {!shown.length ? <p className="muted">Nothing matches these filters.</p> : (
          <ul className="list">
            {shown.map((f) => <FindingItem key={f.finding_id} corridorId={corridor.id} f={f} open={open === f.finding_id}
              onToggle={() => setOpen(open === f.finding_id ? null : f.finding_id)} onSegment={onSegment} />)}
          </ul>
        )}
      </section>
      <section>
        <h2>At risk within 12 months</h2>
        <p className="muted small">Chance that the rating falls to 2.0 (preventive works due) within a year.</p>
        {!risk ? <Loading what="risk list" /> : (
          <table className="data">
            <thead><tr><th>Chainage</th><th>Now</th><th>In 12 months (p10–p90)</th><th>Chance</th></tr></thead>
            <tbody>
              {risk.slice(0, 15).map((r) => (
                <tr key={r.segment_id}>
                  <td><button className="link" onClick={() => onSegment(r.segment_id)}>{km(r.ch_start_m)}</button></td>
                  <td>{r.rating_now?.toFixed(1) ?? "–"}</td>
                  <td>{r.rating_12m_p50.toFixed(1)} ({r.rating_12m_p10.toFixed(1)}–{r.rating_12m_p90.toFixed(1)})</td>
                  <td>{Math.round(r.p_below_2_12m * 100)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>
    </div>
  );
}

function FindingItem({ corridorId, f, open, onToggle, onSegment }: {
  corridorId: string; f: Finding; open: boolean; onToggle: () => void; onSegment: (id: string) => void;
}) {
  return (
    <li className={`item crit-${f.criticality ?? "none"}`}>
      <button className="item-head" aria-expanded={open} onClick={onToggle}>
        <span className="tag">{f.criticality ?? "condition"}</span>
        <strong>{WHAT[f.finding_type]}</strong>: {label(f.asset_type ?? "asset")} at {km(f.chainage_m)}
      </button>
      {open && (
        <div className="item-body">
          {f.citation && <p className="small">Rule: {f.citation}</p>}
          {f.segment_id && <p className="small"><button className="link" onClick={() => onSegment(f.segment_id!)}>Show on map</button></p>}
          <EvidenceStrip corridorId={corridorId} imageIds={f.evidence_image_ids}
            highlight={f.asset_type === "traffic_sign" ? ["traffic_sign"] : undefined} />
          <Review corridorId={corridorId} itemType="finding" itemId={f.finding_id} />
        </div>
      )}
    </li>
  );
}
