import { api, type Corridor } from "../api";
import { useLoad } from "../components/Status";

interface ClassMetric { precision: number; recall: number; ap50: number }
/** Metrics are missing for some classes in some runs; show a dash rather than crash. */
const fmt = (x: number | null | undefined) => (typeof x === "number" ? x.toFixed(2) : "–");
interface Split { overall: ClassMetric; per_class: Record<string, ClassMetric | null> }

export default function AboutView({ corridor }: { corridor?: Corridor }) {
  const [ev] = useLoad(api.evalSummary, []);
  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>About & method</h1>
          <p className="muted">How Raasta reaches its results, what it cannot do yet, and how well its detectors perform.</p>
        </div>
      </header>
      <div className="about">
      {corridor && <section>
        <h2>{corridor.name}</h2>
        <p>
          {corridor.length_km.toFixed(1)} km · {corridor.segments.assessable} of {corridor.segments.total} segments of 100 m
          could be rated · {corridor.imagery.frames} street-level frames in {corridor.imagery.sequences} drives
          {corridor.imagery.first_capture && <> captured {corridor.imagery.first_capture.slice(0, 10)}</>}.
        </p>
      </section>}
      <section>
        <h2>How it works</h2>
        <ol>
          <li>Street-level frames along the road are selected (one per 5 m), checked for sharpness and blurred for privacy.</li>
          <li>Detectors find cracks, potholes, signs and faded markings; each detection is placed on the road by chainage.</li>
          <li>Each 100 m segment gets an IRC:82-2015 condition rating from the areas of distress seen; segments seen too little are
            marked not assessable instead of guessed.</li>
          <li>IRC:67 and IRC:119 rules say which signs and barriers each curve, junction, school and bridge needs; the system
            compares this with what it saw.</li>
          <li>Deterioration over 3, 6 and 12 months follows HDM-4 relationships with stated assumptions and an uncertainty band.</li>
          <li>Costed works are chosen for a budget by an exact optimiser; an engineer accepts or rejects every item.</li>
        </ol>
      </section>
      <section>
        <h2>What it cannot do yet</h2>
        <ul>
          <li>Ravelling, patching, edge breaks, crash barriers, delineators and drains are not detected yet (no training labels);
            they are shown as not assessed, never as fine or missing.</li>
          <li>Detector precision on our corridors was checked on a random sample of boxes, judged by eye with AI assistance, which is not an independent check. Recall (what the detectors miss) has not been measured on our corridors.</li>
          <li>The imagery covers one direction of travel, so the opposite approach cannot be checked.</li>
          <li>Unit costs come from published Schedules of Rates of other states (Tamil Nadu Highways 2024-25, Mumbai MCGM 2023) until the Bihar RCD schedule is available; a few rates and several engineering thresholds still await confirmation.</li>
        </ul>
      </section>
      {ev?.field && (
        <section>
          <h2>Detector precision on our corridors</h2>
          <p className="muted small">
            Up to 16 random boxes per class from each corridor's latest run, each judged right, wrong or unclear. Precision
            counts right ÷ (right + wrong); the range is the 95% interval, wide because the samples are small. NH-352 was
            not used to set any threshold, so it is the fair test.
          </p>
          {Object.entries(ev.field).map(([cid, a]) => (
            <div key={cid} className="table-scroll"><table className="data">
              <caption>{cid.replace(/_/g, " ")}</caption>
              <thead><tr><th>Class</th><th>Judged</th><th>Right</th><th>Wrong</th><th>Unclear</th><th>Precision</th><th>95% range</th></tr></thead>
              <tbody>
                {Object.entries(a.per_class).map(([cls, v]) => (
                  <tr key={cls}><td>{cls.replace(/_/g, " ")}</td><td className="num">{v.n}</td><td className="num">{v.tp}</td>
                    <td className="num">{v.fp}</td><td className="num">{v.unsure}</td><td className="num">{fmt(v.precision)}</td>
                    <td className="num">{v.ci95 ? `${fmt(v.ci95[0])} to ${fmt(v.ci95[1])}` : "–"}</td></tr>
                ))}
              </tbody>
            </table></div>
          ))}
        </section>
      )}
      {ev?.night && Object.entries(ev.night).map(([cid, n]) => (
        <section key={cid}>
          <h2>Night pass: {cid.replace(/_/g, " ")}</h2>
          <p className="small">
            {n.night_frames} night frames, {n.sign_boxes} sign boxes, {n.measured} large enough to measure. The face of a sign
            is typically {n.contrast_ratio_p10_p25_p50_p75_p90[2]} times as bright as the scene around it (middle half of signs:{" "}
            {n.contrast_ratio_p10_p25_p50_p75_p90[1]} to {n.contrast_ratio_p10_p25_p50_p75_p90[3]}).
          </p>
          <p className="muted small">{n.note}</p>
        </section>
      ))}
      <section>
        <h2>Detector evaluation (public datasets)</h2>
        {!ev ? <p className="muted">No evaluation summary.</p> : (
          <>
            <p className="muted small">{ev.note}</p>
            {Object.entries(ev.models).map(([model, m]) => (
              <div key={model}>
                <h3>Model {model}</h3>
                {m.note && <p className="small muted">{m.note}</p>}
                {Object.entries(m.runs).map(([run, r]) => {
                  const test = (r as { test?: Split }).test;
                  if (!test) return null;
                  return (
                    <div key={run} className="table-scroll"><table className="data">
                      <caption>{run.replace(/_/g, " ")}: test split</caption>
                      <thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>AP50</th></tr></thead>
                      <tbody>
                        {Object.entries(test.per_class).filter(([, v]) => v).map(([cls, v]) => (
                          <tr key={cls}><td>{cls.replace(/_/g, " ")}</td><td className="num">{fmt(v!.precision)}</td><td className="num">{fmt(v!.recall)}</td><td className="num">{fmt(v!.ap50)}</td></tr>
                        ))}
                      </tbody>
                    </table></div>
                  );
                })}
              </div>
            ))}
          </>
        )}
      </section>
      <section>
        <h2>Data and privacy</h2>
        <p>Imagery © Mapillary contributors (CC BY-SA 4.0); faces and number plates are blurred before any image is shown, and only
          blurred copies are ever served. Road geometry © OpenStreetMap contributors (ODbL). No personal data is collected; the
          reviewer name you type is kept only in your browser session.</p>
      </section>
      </div>
    </div>
  );
}
