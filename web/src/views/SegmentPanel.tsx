import { api, label, pct, rupees, type Corridor, type Work } from "../api";
import FanChart from "../components/FanChart";
import Icon from "../components/Icon";
import { EvidenceStrip } from "../components/Evidence";
import { ErrorNote, Loading, useLoad } from "../components/Status";

const DRAIN: Record<string, string> = {
  drain_clear: "clear", drain_blocked: "blocked", no_drain_visible: "no drain seen", not_visible: "not visible",
};
const TRIGGER = 2.0; // IRC:82-2015 §5.3: preventive maintenance before the rating drops to 2
const POOR_MAX = 1.0; // IRC:82-2015 Table 5.1: rating 1 = Poor

/** The selected stretch: rating with its range, measured quantities, forecast, evidence and the works proposed for it. */
export default function SegmentPanel({ corridor, segmentId, onClose }: {
  corridor: Corridor; segmentId: string; onClose: () => void;
}) {
  const [seg, error] = useLoad(() => api.segment(corridor.id, segmentId), [corridor.id, segmentId]);
  const [works] = useLoad<Work[]>(() => api.works(corridor.id, "standard"), [corridor.id]);
  const header = (
    <div className="inspector-head">
      <h2 className="num">{seg ? `km ${(seg.ch_start_m / 1000).toFixed(2)} – ${(seg.ch_end_m / 1000).toFixed(2)}` : "Stretch"}</h2>
      <button className="btn btn-ghost btn-icon" onClick={onClose} aria-label="Close stretch details"><Icon name="x" /></button>
    </div>
  );
  if (error) return <aside className="inspector" aria-label="Stretch details">{header}<ErrorNote error={error} /></aside>;
  if (!seg) return <aside className="inspector" aria-label="Stretch details">{header}<Loading what="stretch" /></aside>;

  const r = seg.rating;
  const distress = seg.observations.filter((o) => o.kind === "distress");
  const assets = seg.observations.filter((o) => o.kind === "asset");
  const mine = (works ?? []).filter((w) => w.target_type === "segment" && w.target_id === seg.segment_id);
  const value = r.value;
  return (
    <aside className="inspector" aria-label="Stretch details">
      {header}
      <p className="muted small">{corridor.name} · southbound · 100 m</p>
      {!seg.assessable ? (
        <p className="note">
          Not rated: only {pct(seg.coverage_frac)} of this stretch was photographed (at least 60% is needed). It is on the
          re-survey list.
        </p>
      ) : (
        <>
          <section className="block">
            <div className="rating-line">
              <span className={`badge band-${(r.band ?? "none").toLowerCase()}`}>{r.band}</span>
              <span className="rating num">{value?.toFixed(2)}</span>
              <span className="muted small">likely {r.lo?.toFixed(1)} to {r.hi?.toFixed(1)}</span>
            </div>
            {value !== null && <RatingScale value={value} lo={r.lo} hi={r.hi} />}
            <p className="small">
              {value !== null && value < TRIGGER
                ? `Below the ${TRIGGER.toFixed(1)} trigger for preventive works.`
                : `Above the ${TRIGGER.toFixed(1)} trigger for preventive works.`}{" "}
              {r.parameters_assessed < 4 && <>Rated on {r.parameters_assessed} of the four IRC:82 measures the photos can show; the rest are marked as not assessed.</>}
            </p>
          </section>

          <section className="block">
            <h3>Measured from photos</h3>
            <table className="kv">
              <tbody>
                {Object.entries(seg.quantities_pct).map(([k, q]) => (
                  <tr key={k}>
                    <th scope="row">{label(k)}</th>
                    <td className="num">
                      {q.value === null ? <span className="muted">not assessed</span> : (
                        <>{q.value.toFixed(2)}% <span className="muted">({q.lo?.toFixed(2)}–{q.hi?.toFixed(2)})</span></>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>

          <section className="block">
            <h3>If nothing is done</h3>
            <FanChart rows={seg.forecast.filter((f) => /^\d+$/.test(f.horizon_label))} now={value} />
            <p className="small">
              Forecast from HDM-4 relationships with stated assumptions. The band is the uncertainty, not a guarantee.
              Chance of falling to Poor (≤ {POOR_MAX.toFixed(1)}) within 12 months:{" "}
              <span className="num">{pct(seg.forecast.find((f) => f.horizon_label === "12")?.p_below_1_1 ?? null)}</span>.
            </p>
          </section>
        </>
      )}

      <section className="block">
        <h3>Suggested works</h3>
        {!mine.length ? <p className="muted small">No work is proposed for this stretch at the current budget.</p> : (
          <ul className="works">
            {mine.map((w) => (
              <li key={w.iv_id}>
                <span>{w.treatment_description}{w.must_do && <span className="tag">must do</span>}</span>
                <span className="num">{rupees(w.cost_inr)}</span>
              </li>
            ))}
          </ul>
        )}
        <a className="btn btn-secondary" href="#/plan">Open the works plan</a>
      </section>

      <section className="block">
        <h3>Drainage</h3>
        <p className="small">Left: {DRAIN[seg.drainage.L] ?? "–"} · Right: {DRAIN[seg.drainage.R] ?? "–"}</p>
        <h3>Seen in this stretch</h3>
        <p className="small">
          {distress.length} distress {distress.length === 1 ? "item" : "items"} · {assets.length}{" "}
          {assets.length === 1 ? "asset" : "assets"}
          {assets.some((a) => a.sign_type) && <> ({assets.filter((a) => a.sign_type).map((a) => label(a.sign_type!)).join(", ")})</>}
        </p>
        <h3>Photos</h3>
        <EvidenceStrip corridorId={corridor.id} imageIds={seg.evidence_image_ids} />
      </section>
    </aside>
  );
}

/** The rating on a scale from 0.8 to 3.0, with the Poor, Fair and Good bands drawn to their true widths and the likely range marked. */
const SCALE_LO = 0.8, SCALE_HI = 3.0;
function RatingScale({ value, lo, hi }: { value: number; lo: number | null; hi: number | null }) {
  const at = (v: number) => `${((Math.min(Math.max(v, SCALE_LO), SCALE_HI) - SCALE_LO) / (SCALE_HI - SCALE_LO)) * 100}%`;
  const zone = (from: number, to: number) => ({ left: at(from), width: `calc(${at(to)} - ${at(from)})` });
  return (
    <div className="scale" role="img" aria-label={`Rating ${value.toFixed(2)} on a scale from 1 (worst) to 3 (best)`}>
      <span className="scale-zone fill-poor" style={zone(SCALE_LO, 1.0)} />
      <span className="scale-zone fill-fair" style={zone(1.0, 2.0)} />
      <span className="scale-zone fill-good" style={zone(2.0, SCALE_HI)} />
      {lo !== null && hi !== null && <span className="scale-range" style={{ left: at(lo), width: `calc(${at(hi)} - ${at(lo)})` }} />}
      <span className="scale-mark" style={{ left: at(value) }} />
      <span className="scale-labels num">
        <span style={{ left: at(0.9) }}>Poor</span>
        <span style={{ left: at(1.5) }}>Fair</span>
        <span style={{ left: at(2.5) }}>Good</span>
      </span>
    </div>
  );
}

