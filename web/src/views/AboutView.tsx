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
          <li>Cracking and potholes become findings you can review, with photos: a 100 m stretch in the Poor band of IRC:82
            Table 5.1 is critical, Fair is major, and lesser cracking (from 1% of the surface) and every pothole are listed as
            advisory and major so that nothing the photos show is hidden. Most stretches rate Good, so most distress findings
            are advisory.</li>
          <li>IRC:67 and IRC:119 rules say which signs and barriers each curve, junction, school and bridge needs; the system
            compares this with what it saw.</li>
          <li>Deterioration over 3, 6 and 12 months follows HDM-4 relationships with stated assumptions and an uncertainty band.</li>
          <li>Costed works are chosen for a budget by an exact optimiser; an engineer accepts or rejects every item.</li>
        </ol>
      </section>
      <section>
        <h2>What it cannot do yet</h2>
        <ul>
          <li>Ravelling, patching, edge breaks, drainage state, road studs and whether a sign or barrier is damaged or obscured are not
            assessed (no usable training data, or they failed the field check); they are shown as not assessed, never as fine or
            missing. Crash barriers are detected, so their presence or absence is judged (16 of 16 boxes right on NH-352, 15 of 16
            on NH-48, by a person), but not their condition. Delineators are not used on dashcam footage.</li>
          <li>Detector precision was checked on random samples by a person, and the missing-asset findings were checked on one
            corridor (below). Recall, what the detectors miss, is not measured.</li>
          <li>The imagery covers one direction of travel, so the opposite approach cannot be checked.</li>
          <li>Most unit costs come from the Bihar Road Construction Department Schedule of Rates (2021 and 2023 editions, so older than today's prices); a few items the Bihar schedule does not list (microsurfacing, edge repair, investigation, sign face) are still placeholders, one comes from the Tamil Nadu 2024-25 schedule, and several engineering thresholds await confirmation.</li>
        </ul>
      </section>
      {ev?.field_human && (
        <section>
          <h2>Detector precision on our corridors, checked by a person</h2>
          <p className="muted small">
            Random boxes per class (up to 16) from each corridor's run, each judged right, wrong or unclear by a member of the
            team looking at the photo. Precision counts right ÷ (right + wrong); the range is the 95% interval and is wide
            because the samples are small. These numbers are lower than the earlier AI-assisted checks below, and they are
            the ones to trust. Recall (what the detectors miss) is not measured.
          </p>
          {Object.entries(ev.field_human).map(([cid, a]) => (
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
      {ev?.findings_human && Object.entries(ev.findings_human).map(([cid, f]) => (
        <section key={cid}>
          <h2>Missing-asset findings, checked by a person: {cid.replace(/_/g, " ")}</h2>
          <p className="small">
            Of {f.gap_findings.judged} findings that an asset is missing or faded, {f.gap_findings.counts.absent ?? 0} were right (the
            asset really is not there), {f.gap_findings.counts.there ?? 0} were wrong because the asset is there and the
            detector missed it, and {f.gap_findings.counts.not_required ?? 0} were wrong because the rule should not have applied
            there{f.gap_findings.unsure ? `; ${f.gap_findings.unsure} could not be told` : ""}. Share right{" "}
            {fmt(f.gap_findings.share_right)}{f.gap_findings.ci95 ? ` (range ${fmt(f.gap_findings.ci95[0])} to ${fmt(f.gap_findings.ci95[1])})` : ""}.
            {f.present_results && <> Of {f.present_results.judged} results saying an asset is present, {f.present_results.counts.there ?? 0} were right.</>}
          </p>
          <div className="table-scroll"><table className="data">
            <thead><tr><th>Rule</th><th>Judged</th><th>Right</th><th>Asset was there</th><th>Not needed</th><th>Unclear</th></tr></thead>
            <tbody>
              {Object.entries(f.by_rule).map(([r, b]) => (
                <tr key={r}><td>{r.replace(/_/g, " ").toLowerCase()}</td><td className="num">{b.judged}</td><td className="num">{b.counts.absent ?? 0}</td>
                  <td className="num">{b.counts.there ?? 0}</td><td className="num">{b.counts.not_required ?? 0}</td><td className="num">{b.unsure}</td></tr>
              ))}
            </tbody>
          </table></div>
          <p className="muted small">{f.note} For "faded" markings the question "is the asset there" fits less well, so read those rows with care.</p>
        </section>
      ))}
      {ev?.field && (
        <section>
          <h2>Earlier AI-assisted checks (not independent)</h2>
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
        <h2>Team</h2>
        <p>Built by the Vorpix Technologies team: Aaryan Antalam, Unnath, Ramya and Krishna.</p>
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
