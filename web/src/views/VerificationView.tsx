import { useMemo, useState } from "react";
import { ErrorNote, Loading, useLoad } from "../components/Status";
import { loadFeature, VERDICT_LABEL, type Verdict, type VerificationData, type Work } from "../features";
import VerifyTry from "./VerifyTry";

const VERDICT_CLASS: Record<Verdict, string> = {
  done: "ok",
  partly_done: "warn",
  not_done: "warn",
  already_present: "muted",
  not_assessable: "muted",
};

const km = (m: number | null) => (m == null ? "–" : `${(m / 1000).toFixed(2)} km`);
const qty = (w: Work, v: number | null) => (v == null ? "–" : `${Math.round(v * 10) / 10} ${w.unit ?? ""}`.trim());
const label = (code: string) => code.replace(/_/g, " ").toLowerCase().replace(/^\w/, (c) => c.toUpperCase());

/** Was the work on a plan or a contractor's bill actually done? Results of the verifier on real NH-48 surveys. */
export default function VerificationView() {
  const [data, error] = useLoad(() => loadFeature<VerificationData>("verification"), []);
  if (error) return <div className="page"><VerifyTry /><ErrorNote error={error} /></div>;
  if (!data) return <Loading what="the verification results" />;
  const sim = data.simulated.draws;
  const right = sim.reduce((n, d) => n + d.right, 0);
  const total = sim.reduce((n, d) => n + d.claims, 0);
  const real = data.real_pair.by_verdict;

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>Works verification</h1>
          <p className="muted">
            Was the work on a plan or a contractor's bill actually done? Raasta compares the survey before the works with a
            re-survey after, at each work's place, and gives every work a verdict with what it measured.
          </p>
        </div>
      </header>

      <VerifyTry />

      <h2 style={{ margin: "8px 0" }}>How well it works: our tests</h2>
      <section className="home-grid" style={{ marginBottom: 16 }} aria-label="Results in short">
        <div className="panel">
          <span className="eyebrow">Simulated works on a real survey</span>
          <p className="big ok">{right} of {total}</p>
          <p className="muted small">verdicts right, over {sim.length} random sets of claims on the 24.9 km NH-48 survey</p>
        </div>
        <div className="panel">
          <span className="eyebrow">Nothing was done</span>
          <p className="big ok">{data.nothing_done.done} "done"</p>
          <p className="muted small">when the survey is compared with itself, out of {Object.values(data.nothing_done).reduce((a, b) => a + b, 0)} planned works</p>
        </div>
        <div className="panel">
          <span className="eyebrow">Real re-survey, Aug 2025 to Mar 2026</span>
          <p className="big">{real.done} done · {real.not_assessable} can't tell</p>
          <p className="muted small">the March drive mostly followed another stretch, with another camera; the verifier says so instead of guessing</p>
        </div>
      </section>

      <section className="panel" style={{ marginBottom: 16 }} aria-labelledby="how-heading">
        <h2 id="how-heading">How it decides, in plain words</h2>
        <ul className="list">
          <li><strong>Signs, chevrons:</strong> are signs of the right type, on the right side, within 15 m of the place?</li>
          <li><strong>Crash barrier:</strong> how many metres of barrier does the later survey see along the stretch?</li>
          <li><strong>Potholes, faded markings:</strong> how much of the defect is left?</li>
          <li><strong>Resurfacing:</strong> how much cracking is there now, against before?</li>
          <li>
            It says <em>can't tell</em> rather than <em>not done</em> when the place was not photographed, the camera
            changed, or the detectors cannot see that kind of work. The engineer decides; the verdict is a proposal.
          </li>
        </ul>
      </section>

      <SimulatedTable works={data.simulated.works} />
      <RealTable data={data} />
    </div>
  );
}

function SimulatedTable({ works }: { works: Work[] }) {
  const [type, setType] = useState<string>("all");
  const types = useMemo(() => ["all", ...new Set(works.map((w) => w.treatment_code))], [works]);
  const shown = works.filter((w) => type === "all" || w.treatment_code === type);
  const right = works.filter((w) => w.verdict === w.answer).length;
  return (
    <section className="panel" style={{ marginBottom: 16 }} aria-labelledby="sim-heading">
      <div className="panel-head">
        <div>
          <h2 id="sim-heading">Test with known answers: {right} of {works.length} right</h2>
          <p className="muted small">
            The real August survey is the re-survey. The earlier survey is the same one with real signs and 50 m of barrier
            removed and potholes added, so those works were "done". The other claims are at places where nothing changed.
          </p>
        </div>
        <div className="filters" role="group" aria-label="Work type">
          {types.map((t) => (
            <button key={t} className={t === type ? "chip on" : "chip"} aria-pressed={t === type} onClick={() => setType(t)}>
              {t === "all" ? "All" : label(t)}
            </button>
          ))}
        </div>
      </div>
      <div className="table-scroll">
        <table className="data">
          <caption className="sr-only">Claimed works, the right answer and the verifier's verdict</caption>
          <thead>
            <tr>
              <th scope="col">Work</th><th scope="col">Place</th><th scope="col">Claimed</th>
              <th scope="col">Right answer</th><th scope="col">Verdict</th><th scope="col">What it measured</th>
            </tr>
          </thead>
          <tbody>
            {shown.map((w) => (
              <tr key={w.work_id}>
                <th scope="row">{label(w.treatment_code)}{w.sign_type ? ` (${w.sign_type.replace(/_/g, " ")})` : ""}</th>
                <td className="num">{km(w.ch_from_m)}{w.side ? ` ${w.side}` : ""}</td>
                <td className="num">{qty(w, w.claimed_qty)}</td>
                <td>{w.answer ? VERDICT_LABEL[w.answer] : "–"}</td>
                <td className={VERDICT_CLASS[w.verdict]}>
                  {w.verdict === w.answer ? "✓ " : "✗ "}{VERDICT_LABEL[w.verdict]}
                </td>
                <td className="small">{w.reason}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function RealTable({ data }: { data: VerificationData }) {
  const [all, setAll] = useState(false);
  const works = data.real_pair.works;
  const judged = works.filter((w) => w.verdict !== "not_assessable");
  const shown = all ? works : judged;
  return (
    <section className="panel" aria-labelledby="real-heading">
      <div className="panel-head">
        <div>
          <h2 id="real-heading">The real re-survey</h2>
          <p className="muted small">{data.real_pair.before} → {data.real_pair.after}. Every planned work of the August survey.</p>
        </div>
        <label className="field inline row-field">
          <input type="checkbox" checked={all} onChange={(e) => setAll(e.target.checked)} /> show the {works.length - judged.length} it can't tell
        </label>
      </div>
      {data.real_pair.warnings.map((w) => (
        <p key={w} className="notice warn">{w}</p>
      ))}
      <div className="table-scroll">
        <table className="data">
          <caption className="sr-only">Planned works and their verdicts</caption>
          <thead>
            <tr><th scope="col">Work</th><th scope="col">Place</th><th scope="col">Planned</th><th scope="col">Verdict</th><th scope="col">Why</th></tr>
          </thead>
          <tbody>
            {shown.map((w) => (
              <tr key={w.work_id}>
                <th scope="row">{label(w.treatment_code)}</th>
                <td className="num">{km(w.ch_from_m)}{w.side ? ` ${w.side}` : ""}</td>
                <td className="num">{qty(w, w.claimed_qty)}</td>
                <td className={VERDICT_CLASS[w.verdict]}>{VERDICT_LABEL[w.verdict]}</td>
                <td className="small">{w.reason}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
