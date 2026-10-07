import { useState } from "react";
import { api, km, type ChangeLabel, type Corridor } from "../api";
import { ErrorNote, Loading, useLoad } from "../components/Status";

const LABEL: Record<ChangeLabel, string> = {
  worse: "Worse", better: "Better", no_clear_change: "No clear change", not_comparable: "Not compared",
};

/** Two surveys of the same road side by side: where the picture changed, and which signs are still missing. */
export default function ChangesView({ corridor }: { corridor: Corridor }) {
  const [all] = useLoad(api.corridors, []);
  const [other, setOther] = useState("");
  const [res, err] = useLoad(() => (other ? api.changes(corridor.id, other) : Promise.resolve(null)), [corridor.id, other]);
  const choices = (all ?? []).filter((c) => c.id !== corridor.id && c.id !== "synthetic");
  const row = (name: string, counts: Record<string, number>) => (
    <tr><td>{name}</td>{(["worse", "no_clear_change", "better", "not_comparable"] as ChangeLabel[]).map((k) =>
      <td key={k} className="r num">{counts[k] ?? 0}</td>)}</tr>
  );
  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>Changes between surveys</h1>
          <p className="muted">
            Compare this corridor with another survey of the same road, in the same direction of travel. A stretch counts as
            changed only when the two surveys&apos; ranges do not overlap.
          </p>
        </div>
      </header>
      <section className="panel">
        <label className="field"><span>Compare {corridor.name} with</span>
          <select value={other} onChange={(e) => setOther(e.target.value)} aria-label="Other survey">
            <option value="">Choose a survey…</option>
            {choices.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
          </select>
        </label>
      </section>
      {other && err ? <ErrorNote error={err} /> : null}
      {other && !res && !err ? <Loading what="the comparison" /> : null}
      {res && (
        <>
          <section className="panel" aria-label="Summary">
            <div className="panel-head"><h2>{res.summary.segments_compared} stretches compared</h2>
              <span className="muted small">earlier {res.earlier.captured?.slice(0, 10)} → later {res.later.captured?.slice(0, 10)}</span></div>
            {res.summary.warning && <p className="notice warn">{res.summary.warning}</p>}
            <div className="table-scroll"><table className="data">
              <thead><tr><th>Measure</th><th className="r">Worse</th><th className="r">No clear change</th><th className="r">Better</th><th className="r">Not compared</th></tr></thead>
              <tbody>
                {row("Rating", res.summary.rating_change)}
                {row("Cracking", res.summary.cracking_change)}
                {row("Potholes", res.summary.potholes_change)}
              </tbody>
            </table></div>
            <p className="small muted">{res.note} Different cameras can shift every figure together, so read a change as a prompt to look, not as a measurement.</p>
          </section>
          <section className="panel" aria-label="Signs and other assets">
            <div className="panel-head"><h2>Signs and other assets</h2></div>
            <dl className="counts">
              <div><dt>Still missing in the later survey</dt><dd className="num">{res.assets.counts.persisting}</dd></div>
              <div><dt>New in the later survey</dt><dd className="num">{res.assets.counts.new}</dd></div>
              <div><dt>Not seen again</dt><dd className="num">{res.assets.counts.not_seen_again}</dd></div>
              <div><dt>Not re-surveyed</dt><dd className="num">{res.assets.counts.not_resurveyed}</dd></div>
            </dl>
          </section>
          <section className="panel" aria-label="Stretches">
            <div className="panel-head"><h2>Stretches</h2></div>
            <div className="table-scroll"><table className="data stack">
              <thead><tr><th>Where</th><th>Rating</th><th>Cracking %</th><th>Potholes %</th></tr></thead>
              <tbody>
                {res.segments.filter((s) => s.rating_change !== "not_comparable").map((s) => (
                  <tr key={s.later_segment}>
                    <td data-label="Where" className="num"><a href={`#/corridor/${s.later_segment}`}>{km(s.later_ch_start_m)}</a></td>
                    <td data-label="Rating" className="num">{s.rating_earlier ?? "–"} → {s.rating_later ?? "–"} · {LABEL[s.rating_change]}</td>
                    <td data-label="Cracking" className="num">{s.cracking_earlier ?? "–"} → {s.cracking_later ?? "–"} · {LABEL[s.cracking_change]}</td>
                    <td data-label="Potholes" className="num">{s.potholes_earlier ?? "–"} → {s.potholes_later ?? "–"} · {LABEL[s.potholes_change]}</td>
                  </tr>
                ))}
              </tbody>
            </table></div>
          </section>
        </>
      )}
    </div>
  );
}
