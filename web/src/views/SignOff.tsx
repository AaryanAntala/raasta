import { useState, type FormEvent } from "react";
import { api, km, rupees, type AuditEntry, type Corridor, type Finding } from "../api";
import { announceDecision, chosenPlan, useReviewer } from "../decisions";
import { useLoad } from "../components/Status";
import Icon from "../components/Icon";
import { titleOf } from "./ReviewView";

const SCENARIO = { standard: "next 12 months", pre_monsoon: "before the monsoon" } as const;

/** Sign the plan chosen on the plan page. The server re-solves it, checks the critical findings are decided, and
 *  writes the signed plan and its hash into the review log. The signed works report then prints or saves as PDF. */
export function SignOff({ corridor, ready }: { corridor: Corridor; ready: boolean }) {
  const choice = chosenPlan(corridor.id);
  const [reviewer, setReviewer] = useReviewer();
  const [designation, setDesignation] = useState("");
  const [note, setNote] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  if (!choice) {
    return <p className="notice small">Choose a budget on the <a href="#/plan">Plan works</a> page and press “Sign off this plan”.</p>;
  }
  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    setBusy(true);
    try {
      await api.signoff(corridor.id, { ...choice, must_do_policy: true, engineer_name: reviewer.trim(), designation: designation.trim(), note });
      announceDecision();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };
  return (
    <form className="signoff" onSubmit={submit} aria-label="Sign off the plan">
      <p className="small">
        Plan to sign: budget <strong className="num">{rupees(choice.budget_inr)}</strong>, works {SCENARIO[choice.scenario]}.{" "}
        <a href="#/plan">Change</a>
      </p>
      <label className="field"><span>Your name</span>
        <input type="text" required maxLength={80} value={reviewer} onChange={(e) => setReviewer(e.target.value)} />
      </label>
      <label className="field"><span>Designation</span>
        <input type="text" required maxLength={80} value={designation} placeholder="e.g. Executive Engineer, Road Division"
          onChange={(e) => setDesignation(e.target.value)} />
      </label>
      <label className="field"><span>Note (optional)</span>
        <textarea maxLength={2000} rows={2} value={note} onChange={(e) => setNote(e.target.value)} />
      </label>
      {error && <p className="error small" role="alert">{error}</p>}
      <button className="btn btn-primary" type="submit" disabled={!ready || busy}>
        {busy ? "Signing…" : "Sign off the plan"}
      </button>
      {!ready && <p className="muted small">Available once every critical finding has a decision.</p>}
    </form>
  );
}

/** The latest signed plan of this corridor as a printable works report. */
export function WorksReport({ corridor, findings, entries }: { corridor: Corridor; findings: Finding[]; entries: AuditEntry[] }) {
  const signed = [...entries].reverse().find((e) => e.action === "plan.signoff" && e.payload.corridor === corridor.id);
  const scenario = (signed?.payload.scenario as "standard" | "pre_monsoon" | undefined) ?? "standard";
  const [works] = useLoad(() => api.works(corridor.id, scenario), [corridor.id, scenario]);
  if (!signed) return null;
  const p = signed.payload;
  const ids = new Set(p.selected_iv_ids as string[]);
  const rows = (works ?? []).filter((w) => ids.has(w.iv_id)).sort((a, b) => a.ch_from_m - b.ch_from_m);
  const reviews = new Map<string, AuditEntry>();
  for (const e of entries) if (e.action.startsWith("review.")) reviews.set(String(e.payload.item_id), e);
  const critical = findings.filter((f) => f.criticality === "critical" && reviews.has(f.finding_id));

  return (
    <section className="panel works-report" aria-label="Signed works report">
      <div className="panel-head">
        <h2>Signed works report</h2>
        <button className="btn btn-secondary no-print" onClick={() => window.print()}><Icon name="download" /> Print or save as PDF</button>
      </div>
      <h3>{corridor.name}</h3>
      <p className="small">
        {corridor.length_km.toFixed(1)} km · imagery of {corridor.imagery.first_capture?.slice(0, 10) ?? "unknown date"} · works{" "}
        {SCENARIO[scenario]} · budget <span className="num">{rupees(p.budget_inr as number)}</span> · plan cost{" "}
        <span className="num">{rupees(p.cost_inr as number)}</span> · expected saving over 5 years{" "}
        <span className="num">{rupees(p.benefit_inr as number)}</span>
      </p>
      <table className="data">
        <thead><tr><th>#</th><th>Where</th><th>Work</th><th className="r">Quantity</th><th className="r">Cost</th><th>Why</th></tr></thead>
        <tbody>
          {rows.map((w, i) => (
            <tr key={w.iv_id}>
              <td className="num">{i + 1}</td>
              <td className="num">{km(w.ch_from_m)}{w.ch_to_m > w.ch_from_m + 1 ? ` to ${km(w.ch_to_m)}` : ""}{w.side ? ` · ${w.side === "L" ? "left" : "right"}` : ""}</td>
              <td>{w.treatment_description}{w.must_do ? " (must do)" : ""}</td>
              <td className="r num">{Math.round(w.qty).toLocaleString("en-IN")} {w.unit}</td>
              <td className="r num">{rupees(w.cost_inr)}</td>
              <td className="small">{w.rationale}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <h3>Critical findings decided</h3>
      <ul className="small">
        {critical.map((f) => {
          const r = reviews.get(f.finding_id)!;
          return <li key={f.finding_id}>{titleOf(f)} at {km(f.chainage_m)}: {r.action.slice(7)} by {r.actor}</li>;
        })}
      </ul>
      <div className="signature">
        <p>Signed by <strong>{signed.actor}</strong>, {String(p.designation)}, on {new Date(signed.ts).toLocaleString("en-IN")}.</p>
        {p.note ? <p className="small">Note: {String(p.note)}</p> : null}
        <p className="small muted">
          Plan fingerprint <code>{String(p.plan_sha256).slice(0, 16)}</code> · review-log entry {signed.seq}, hash{" "}
          <code>{signed.hash.slice(0, 16)}</code>. Every finding and work carries photo evidence in Raasta; the
          engineer's decision is final.
        </p>
      </div>
    </section>
  );
}
