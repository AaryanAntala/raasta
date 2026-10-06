import { useState } from "react";
import { api, km, label, rupees, type Corridor } from "../api";
import { ErrorNote, Loading, useLoad } from "../components/Status";

export default function ResurveyView({ corridor, onSegment }: { corridor: Corridor; onSegment: (id: string) => void }) {
  const [monsoon, mErr] = useLoad(() => api.monsoon(corridor.id), [corridor.id]);
  const [stretches, rErr] = useLoad(() => api.resurvey(corridor.id), [corridor.id]);
  const [all, setAll] = useState(false);
  const FIRST = 10; // the list is ordered most safety-critical first; the rest is one click away
  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>Survey & monsoon</h1>
          <p className="muted">Where drains need clearing before the rains, and which stretches need new photos before they can be judged.</p>
        </div>
      </header>
      <div className="two-col">
      <section className="panel">
        <h2>Monsoon readiness</h2>
        {mErr ? <ErrorNote error={mErr} /> : !monsoon ? <Loading what="monsoon readiness" /> : (
          <>
            <p>The next monsoon starts in <strong>{monsoon.timing.months_to_onset} months</strong>; drainage works should be
              complete within {monsoon.timing.works_complete_by_month} months.</p>
            <dl className="totals">
              <div><dt>Road with drains assessed</dt><dd className="num">{monsoon.summary.assessed_km.toFixed(1)} km</dd></div>
              <div><dt>Blocked or missing drains</dt><dd className="num">{monsoon.summary.km_with_blocked_or_missing_drains.toFixed(1)} km</dd></div>
              <div><dt>Hotspots</dt><dd className="num">{monsoon.summary.n_hotspots}</dd></div>
              <div><dt>Cost to clear blocked drains</dt><dd className="num">{rupees(monsoon.summary.cost_to_clear_blocked_drains_inr)}</dd></div>
            </dl>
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
      <section className="panel">
        <h2>Where to survey next</h2>
        <p className="muted small">Stretches the system cannot see well enough, most safety-critical first.</p>
        {rErr ? <ErrorNote error={rErr} /> : !stretches ? <Loading what="re-survey list" /> : !stretches.length ? (
          <p className="muted">Nothing to re-survey.</p>
        ) : (
          <div className="table-scroll">
          <table className="data stack">
            <thead><tr><th>Stretch</th><th>Why</th><th>What to do</th><th className="r">Critical checks it blocks</th></tr></thead>
            <tbody>
              {(all ? stretches : stretches.slice(0, FIRST)).map((s) => (
                <tr key={s.stretch_id}>
                  <td data-label="Stretch">{s.segment_id ? <button className="link" onClick={() => onSegment(s.segment_id!)}>{km(s.ch_start_m)}</button> : km(s.ch_start_m)}
                    {" "}to {km(s.ch_end_m)}</td>
                  <td data-label="Why">{s.reasons.map(label).join(", ")}</td>
                  <td data-label="What to do">{s.recommended_action}</td>
                  <td data-label="Critical checks it blocks" className="r num">{s.n_critical_requirements_blocked}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {stretches.length > FIRST && (
            <button className="btn btn-secondary btn-sm show-all" onClick={() => setAll(!all)}>
              {all ? `Show the first ${FIRST}` : `Show all ${stretches.length} stretches`}
            </button>
          )}
          </div>
        )}
      </section>
      </div>
    </div>
  );
}
