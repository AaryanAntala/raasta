import { api, type Corridor, type Finding } from "../api";
import { ErrorNote, Loading, useLoad } from "../components/Status";
import { useDecisions } from "../decisions";
import AuditView from "./AuditView";
import { REVIEWABLE } from "../components/Shell";
import Icon from "../components/Icon";
import { SignOff, WorksReport } from "./SignOff";

/** What is decided so far, what can be exported, and the review log. Sign-off itself happens outside this tool. */
export default function ReportsView({ corridor }: { corridor: Corridor }) {
  const [findings, error] = useLoad<Finding[]>(() => api.findings(corridor.id), [corridor.id]);
  const decisions = useDecisions();
  const [log] = useLoad(api.auditLog, [decisions]);
  if (error) return <ErrorNote error={error} />;
  if (!findings) return <Loading what="findings" />;

  const review = findings.filter((f) => REVIEWABLE.includes(f.finding_type));
  const rows = (crit: string) => {
    const set = review.filter((f) => f.criticality === crit);
    return { total: set.length, done: set.filter((f) => decisions.has(f.finding_id)).length };
  };
  const crit = rows("critical");
  const major = rows("major");
  const advisory = rows("advisory");
  const ready = crit.done === crit.total;

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>Reports & sign-off</h1>
          <p className="muted">Sign the plan once the critical findings are decided; the signed works report prints or saves as PDF. Every decision is kept in the review log.</p>
        </div>
      </header>

      <div className="split-wide">
        <section className="panel" aria-label="Sign-off readiness">
          <div className="panel-head"><h2>Sign-off readiness</h2></div>
          <ul className="checks">
            <li className={ready ? "check ok" : "check todo"}>
              <Icon name={ready ? "check" : "alert"} />
              <div>
                <strong>Critical findings reviewed: <span className="num">{crit.done} of {crit.total}</span></strong>
                <span className="muted small">{ready ? "All critical findings have a decision." : <>Needed before sign-off. <a href="#/review">Review them</a></>}</span>
              </div>
            </li>
            <li className="check">
              <Icon name="circle" />
              <div>
                <strong>Major findings reviewed: <span className="num">{major.done} of {major.total}</span></strong>
                <span className="muted small">Recommended.</span>
              </div>
            </li>
            <li className="check">
              <Icon name="circle" />
              <div>
                <strong>Advisory findings reviewed: <span className="num">{advisory.done} of {advisory.total}</span></strong>
                <span className="muted small">Optional. Undecided advisory items are left out of the works plan.</span>
              </div>
            </li>
          </ul>
          <h3>Sign off the works plan</h3>
          <SignOff corridor={corridor} ready={ready} />
        </section>

        <section className="panel" aria-label="Exports">
          <div className="panel-head"><h2>Exports</h2></div>
          <ul className="exports">
            <li>
              <div><strong>Findings</strong><span className="muted small">Every finding with its chainage, rule and evidence photo IDs · CSV</span></div>
              <a className="btn btn-secondary" href={api.exportUrl(corridor.id, "findings")}><Icon name="download" /> Download</a>
            </li>
            <li>
              <div><strong>Stretch ratings</strong><span className="muted small">Each 100 m with its rating, range and risk · CSV</span></div>
              <a className="btn btn-secondary" href={api.exportUrl(corridor.id, "segments")}><Icon name="download" /> Download</a>
            </li>
            <li>
              <div><strong>Re-survey list</strong><span className="muted small">Stretches that need new photos, and why</span></div>
              <a className="btn btn-secondary" href="#/survey">Open list</a>
            </li>
          </ul>
        </section>
      </div>

      <WorksReport corridor={corridor} findings={review} entries={log?.entries ?? []} />

      <section className="panel" aria-label="Review log">
        <AuditView />
      </section>
    </div>
  );
}
