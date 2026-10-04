import { api, type Corridor } from "../api";
import { useLoad } from "../components/Status";

interface ClassMetric { precision: number; recall: number; ap50: number }
interface Split { overall: ClassMetric; per_class: Record<string, ClassMetric | null> }

export default function AboutView({ corridor }: { corridor: Corridor }) {
  const [ev] = useLoad(api.evalSummary, []);
  return (
    <div className="about">
      <section>
        <h2>{corridor.name}</h2>
        <p>
          {corridor.length_km.toFixed(1)} km · {corridor.segments.assessable} of {corridor.segments.total} segments of 100 m
          could be rated · {corridor.imagery.frames} street-level frames in {corridor.imagery.sequences} drives
          {corridor.imagery.first_capture && <> captured {corridor.imagery.first_capture.slice(0, 10)}</>}.
        </p>
      </section>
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
          <li>Detector accuracy on this corridor has not been measured: the numbers below are from public datasets taken with other cameras.</li>
          <li>The imagery covers one direction of travel, so the opposite approach cannot be checked.</li>
          <li>Costs and several engineering thresholds are placeholders awaiting confirmation against the Schedule of Rates and IRC codes.</li>
        </ul>
      </section>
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
                    <table key={run} className="data">
                      <caption>{run.replace(/_/g, " ")}: test split</caption>
                      <thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>AP50</th></tr></thead>
                      <tbody>
                        {Object.entries(test.per_class).filter(([, v]) => v).map(([cls, v]) => (
                          <tr key={cls}><td>{cls.replace(/_/g, " ")}</td><td>{v!.precision.toFixed(2)}</td><td>{v!.recall.toFixed(2)}</td><td>{v!.ap50.toFixed(2)}</td></tr>
                        ))}
                      </tbody>
                    </table>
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
  );
}
