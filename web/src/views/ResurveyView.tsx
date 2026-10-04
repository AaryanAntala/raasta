import { api, km, label, rupees, type Corridor } from "../api";
import { ErrorNote, Loading, useLoad } from "../components/Status";

export default function ResurveyView({ corridor, onSegment }: { corridor: Corridor; onSegment: (id: string) => void }) {
  const [monsoon, mErr] = useLoad(() => api.monsoon(corridor.id), [corridor.id]);
  const [stretches, rErr] = useLoad(() => api.resurvey(corridor.id), [corridor.id]);
  return (
    <div className="two-col">
      <section>
        <h2>Monsoon readiness</h2>
        {mErr ? <ErrorNote error={mErr} /> : !monsoon ? <Loading what="monsoon readiness" /> : (
          <>
            <p>The next monsoon starts in <strong>{monsoon.timing.months_to_onset} months</strong>; drainage works should be
              complete within {monsoon.timing.works_complete_by_month} months.</p>
            <div className="totals">
              <div><span>Road with drains assessed</span><strong>{monsoon.summary.assessed_km.toFixed(1)} km</strong></div>
              <div><span>Blocked or missing drains</span><strong>{monsoon.summary.km_with_blocked_or_missing_drains.toFixed(1)} km</strong></div>
              <div><span>Hotspots</span><strong>{monsoon.summary.n_hotspots}</strong></div>
              <div><span>Cost to clear blocked drains</span><strong>{rupees(monsoon.summary.cost_to_clear_blocked_drains_inr)}</strong></div>
            </div>
            {monsoon.summary.assessed_km === 0 && (
              <p className="note">Drainage cannot be assessed on this corridor yet (the drainage classifier is not trained), so it
                is shown as not visible everywhere rather than as clear.</p>
            )}
            {monsoon.hotspots.length > 0 && (
              <ul className="list">
                {monsoon.hotspots.map((h) => (
                  <li key={h.segment_id}><button className="link" onClick={() => onSegment(h.segment_id)}>{h.segment_id}</button>{" "}
                    drains {label(h.drain_state_left)} / {label(h.drain_state_right)}</li>
                ))}
              </ul>
            )}
          </>
        )}
      </section>
      <section>
        <h2>Where to survey next</h2>
        <p className="muted small">Stretches the system cannot see well enough, most safety-critical first.</p>
        {rErr ? <ErrorNote error={rErr} /> : !stretches ? <Loading what="re-survey list" /> : !stretches.length ? (
          <p className="muted">Nothing to re-survey.</p>
        ) : (
          <table className="data">
            <thead><tr><th>Stretch</th><th>Why</th><th>Action</th><th>Critical checks blocked</th></tr></thead>
            <tbody>
              {stretches.map((s) => (
                <tr key={s.stretch_id}>
                  <td>{s.segment_id ? <button className="link" onClick={() => onSegment(s.segment_id!)}>{km(s.ch_start_m)}</button> : km(s.ch_start_m)}
                    {" "}to {km(s.ch_end_m)}</td>
                  <td>{s.reasons.map(label).join(", ")}</td>
                  <td>{s.recommended_action}</td>
                  <td>{s.n_critical_requirements_blocked}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>
    </div>
  );
}
