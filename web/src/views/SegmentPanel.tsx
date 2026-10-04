import { api, km, label, pct, type Corridor } from "../api";
import FanChart from "../components/FanChart";
import { EvidenceStrip } from "../components/Evidence";
import { ErrorNote, Loading, useLoad } from "../components/Status";

const DRAIN: Record<string, string> = {
  drain_clear: "clear", drain_blocked: "blocked", no_drain_visible: "no drain seen", not_visible: "not visible",
};

export default function SegmentPanel({ corridor, segmentId }: { corridor: Corridor; segmentId: string | null }) {
  const [seg, error] = useLoad(() => (segmentId ? api.segment(corridor.id, segmentId) : Promise.resolve(null)), [corridor.id, segmentId]);
  if (!segmentId) return <aside className="panel"><p className="muted">Click a road segment on the map to see its rating, evidence and forecast.</p></aside>;
  if (error) return <aside className="panel"><ErrorNote error={error} /></aside>;
  if (!seg) return <aside className="panel"><Loading what="segment" /></aside>;
  const r = seg.rating;
  const distress = seg.observations.filter((o) => o.kind === "distress");
  const assets = seg.observations.filter((o) => o.kind === "asset");
  return (
    <aside className="panel" aria-label={`Segment ${seg.segment_id}`}>
      <h2>Chainage {km(seg.ch_start_m)} to {km(seg.ch_end_m)}</h2>
      {!seg.assessable ? (
        <p className="note">Not assessable: only {pct(seg.coverage_frac)} of this 100 m was imaged (at least 60% is needed). It is on the re-survey list.</p>
      ) : (
        <>
          <p className={`band band-${(r.band ?? "none").toLowerCase()}`}>
            IRC:82 rating <strong>{r.value?.toFixed(2)}</strong> ({r.band}) · range {r.lo?.toFixed(1)}–{r.hi?.toFixed(1)}
          </p>
          {r.parameters_assessed < 4 && (
            <p className="muted small">
              Rated on {r.parameters_assessed} of the four IRC:82 parameters visible in imagery; the others are shown as
              “not assessed” because the detector cannot see them yet.
            </p>
          )}
          <table className="kv">
            <tbody>
              {Object.entries(seg.quantities_pct).map(([k, q]) => (
                <tr key={k}>
                  <th>{label(k)}</th>
                  <td>{q.value === null ? <span className="muted">not assessed</span> : `${q.value.toFixed(2)}% (${q.lo?.toFixed(2)}–${q.hi?.toFixed(2)})`}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <h3>Forecast</h3>
          <FanChart rows={seg.forecast.filter((f) => /^\d+$/.test(f.horizon_label))} now={r.value} />
          <p className="muted small">Deterioration from HDM-4 relationships with assumed inputs; the band shows the uncertainty, not a guarantee.</p>
        </>
      )}
      <h3>Drainage</h3>
      <p>Left: {DRAIN[seg.drainage.L] ?? "–"} · Right: {DRAIN[seg.drainage.R] ?? "–"}</p>
      <h3>Seen here</h3>
      <p>
        {distress.length} distress {distress.length === 1 ? "item" : "items"} · {assets.length}{" "}
        {assets.length === 1 ? "asset" : "assets"}
        {assets.some((a) => a.sign_type) && <> ({assets.filter((a) => a.sign_type).map((a) => label(a.sign_type!)).join(", ")})</>}
      </p>
      <h3>Evidence</h3>
      <EvidenceStrip corridorId={corridor.id} imageIds={seg.evidence_image_ids} />
    </aside>
  );
}
