import { useEffect, useMemo, useState } from "react";
import { api, km, label, rupees, type Corridor, type Plan } from "../api";
import { FrontierChart, WaitingChart } from "../components/Charts";
import { ErrorNote, Loading, useLoad } from "../components/Status";
import { rememberPlan, sendDecision, useDecisions, useReviewer } from "../decisions";
import type { Decision } from "../api";

const OUTCOME: Record<string, string> = {
  optimal: "This is the best programme for this budget.",
  feasible: "A good programme was found within the time limit; it is not proven to be the best.",
  must_do_exceeds_budget: "The budget does not cover the works that must be done. The shortfall is shown below.",
  infeasible: "No programme satisfies the constraints.",
};
const ASSUMPTION: Record<string, string> = {
  vsl_low: "value of life ×60", vsl_high: "value of life ×80", benefit_p10: "pessimistic benefits",
  benefit_p90: "optimistic benefits", cost_plus_20: "costs +20%", cost_minus_20: "costs −20%",
};
const DECIDED: Record<Decision, string> = { accept: "Accepted", correct: "Corrected", reject: "Rejected" };

/** Choose a budget; the optimiser picks the works. Must-do safety works are always kept. */
export default function PlanView({ corridor }: { corridor: Corridor }) {
  const [scenario, setScenario] = useState<"standard" | "pre_monsoon">("standard");
  const [lam, setLam] = useState(1);
  const [frontier, fErr] = useLoad(() => api.frontier(corridor.id, scenario), [corridor.id, scenario]);
  const [works] = useLoad(() => api.works(corridor.id, scenario), [corridor.id, scenario]);
  const [sens] = useLoad(() => api.sensitivity(corridor.id, scenario), [corridor.id, scenario]);
  const decisions = useDecisions();
  const [reviewer] = useReviewer();
  const [sendError, setSendError] = useState<string | null>(null);
  const top = frontier ? Math.max(...frontier.map((p) => p.budget_inr)) : 0;
  const [budget, setBudget] = useState<number | null>(null);
  const [plan, setPlan] = useState<Plan | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [pending, setPending] = useState(false);

  useEffect(() => {
    if (frontier && budget === null) setBudget(Math.round(top * 0.25));
  }, [frontier, budget, top]);
  useEffect(() => {
    if (budget === null) return;
    let live = true;
    setPending(true);
    const t = setTimeout(() => {
      api.plan(corridor.id, { budget_inr: budget, lambda_safety: lam, scenario, must_do_policy: true })
        .then((p) => live && (setPlan(p), setError(null), setPending(false)), (e) => live && (setError(e), setPending(false)));
    }, 300);
    return () => {
      live = false;
      clearTimeout(t);
    };
  }, [corridor.id, budget, lam, scenario]);

  const byId = useMemo(() => new Map((works ?? []).map((w) => [w.iv_id, w])), [works]);
  if (fErr) return <ErrorNote error={fErr} />;
  if (!frontier || budget === null) return <Loading what="budget curve" />;
  const selected = plan ? plan.selected_iv_ids.map((id) => byId.get(id)).filter((w) => w !== undefined) : [];
  const robust = sens && sens.length ? Math.min(...sens.map((s) => s.jaccard)) : null;
  const decide = async (id: string, d: Decision) => {
    setSendError(null);
    if (!reviewer.trim()) {
      setSendError("Enter your name above first: every decision is signed.");
      return;
    }
    try {
      await sendDecision(corridor.id, "plan_item", id, d, reviewer);
    } catch (e) {
      setSendError(e instanceof Error ? e.message : String(e));
    }
  };

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>Plan works</h1>
          <p className="muted">
            Set what you can spend. Raasta picks the works that save the most over five years, with accepted safety works first.
          </p>
        </div>
        <div className="seg" role="group" aria-label="Scenario">
          <button aria-pressed={scenario === "standard"} className={scenario === "standard" ? "on" : ""}
            onClick={() => { setScenario("standard"); setBudget(null); }}>Next 12 months</button>
          <button aria-pressed={scenario === "pre_monsoon"} className={scenario === "pre_monsoon" ? "on" : ""}
            onClick={() => { setScenario("pre_monsoon"); setBudget(null); }}>Before the monsoon</button>
        </div>
      </header>

      <div className="plan-grid">
        <section className="panel budget" aria-label="Budget">
          <label htmlFor="budget" className="eyebrow">Budget</label>
          <div className="big num">{rupees(budget)}</div>
          <input id="budget" type="range" min={0} max={top} step={Math.max(1000, Math.round(top / 200))} value={budget}
            onChange={(e) => setBudget(Number(e.target.value))} />
          <div className="range-ends muted small"><span>₹0</span><span>{rupees(top)} (everything worthwhile)</span></div>

          {plan && (
            <>
              {plan.params.shortfall_inr > 0 && (
                <p className="notice warn">{OUTCOME[plan.params.outcome] ?? plan.params.outcome} Shortfall: <strong className="num">{rupees(plan.params.shortfall_inr)}</strong>.</p>
              )}
              {plan.params.shortfall_inr <= 0 && <p className="small">{OUTCOME[plan.params.outcome] ?? plan.params.outcome}</p>}
              <dl className="totals">
                <div><dt>Plan cost</dt><dd className="num">{rupees(plan.totals.cost_inr)}</dd></div>
                <div><dt>Works</dt><dd className="num">{plan.totals.n_selected}</dd></div>
                <div><dt>Road treated</dt><dd className="num">{plan.totals.km_treated.toFixed(1)} km</dd></div>
                <div><dt>Signs fixed</dt><dd className="num">{plan.totals.assets_fixed}</dd></div>
                <div><dt>Potholes patched</dt><dd className="num">{plan.totals.potholes_patched}</dd></div>
              </dl>
              <div className="saving">
                <span className="eyebrow">Expected saving over 5 years</span>
                <strong className="num">{rupees(plan.totals.benefit_inr)}</strong>
                <span className="muted small">likely <span className="num">{rupees(plan.totals.benefit_lo_inr)}</span> to <span className="num">{rupees(plan.totals.benefit_hi_inr)}</span></span>
              </div>
              <a className="btn btn-primary" href="#/reports"
                onClick={() => rememberPlan(corridor.id, { budget_inr: budget, lambda_safety: lam, scenario })}>
                Sign off this plan
              </a>
            </>
          )}
          {pending && <p className="muted small" role="status">Working out the best works for this budget. This takes a few seconds.</p>}
          {error ? <ErrorNote error={error} /> : !plan && !pending && <Loading what="plan" />}

          {robust !== null && (
            <p className={robust >= 0.7 ? "notice small" : "notice warn small"}>
              <strong>{robust >= 0.7 ? "This plan is stable." : "Treat this plan with care."}</strong>{" "}
              When the assumptions are changed ({sens!.map((s) => ASSUMPTION[s.assumption] ?? s.assumption).join(", ")}), at least{" "}
              <span className="num">{Math.round(robust * 100)}%</span> of the works stay the same.
            </p>
          )}
          <details>
            <summary>Advanced: how much to favour safety works (<span className="num">{lam.toFixed(1)}</span>)</summary>
            <input type="range" min={0} max={3} step={0.1} value={lam} onChange={(e) => setLam(Number(e.target.value))}
              aria-label="How much to favour safety works" />
            <p className="muted small">At 1.0 (the default) a rupee of safety benefit counts the same as a rupee of pavement saving. Higher values favour signs and barriers over resurfacing.</p>
          </details>
        </section>

        <section className="panel" aria-label="Benefit for each budget">
          <div className="panel-head">
            <h2>Saving for each budget</h2>
            <span className="muted small">line: expected saving · shaded: likely range · dashed: your budget</span>
          </div>
          <FrontierChart points={frontier} budget={budget} />
        </section>
      </div>

      {plan && (
        <div className="split-wide">
          <section className="panel" aria-label="Works in this plan">
            <div className="panel-head">
              <h2>Works in this plan</h2>
              <span className="muted small">must-do first, then by saving</span>
            </div>
            {sendError && <p className="error small" role="alert">{sendError}</p>}
            {!reviewer.trim() && <p className="notice small">Enter your name in the Review findings page first; every decision here is signed with it.</p>}
            <div className="table-scroll">
              <table className="data stack">
                <thead>
                  <tr><th>Where</th><th>Work</th><th className="r">Cost</th><th className="r">Saving</th><th>Decision</th></tr>
                </thead>
                <tbody>
                  {selected.map((w) => {
                    const d = decisions.get(w.iv_id);
                    return (
                      <tr key={w.iv_id}>
                        <td data-label="Where" className="num">{km(w.ch_from_m)}{w.side ? ` · ${w.side === "L" ? "left" : "right"}` : ""}</td>
                        <td data-label="Work">{w.treatment_description}{w.must_do && <span className="tag">must do</span>}</td>
                        <td data-label="Cost" className="r num">{rupees(w.cost_inr)}</td>
                        <td data-label="Saving" className="r num">{rupees(w.benefit_pav_inr + lam * w.benefit_safety_inr)}</td>
                        <td data-label="Decision">
                          <div className="decision-buttons compact" role="group" aria-label={`Decision for ${w.treatment_description} at ${km(w.ch_from_m)}`}>
                            {(["accept", "reject"] as const).map((k) => (
                              <button key={k} className={d === k ? "btn btn-primary btn-sm" : "btn btn-secondary btn-sm"} aria-pressed={d === k}
                                onClick={() => decide(w.iv_id, k)}>{k === "accept" ? "Accept" : "Reject"}</button>
                            ))}
                          </div>
                          {d && <span className="muted small">{DECIDED[d]}</span>}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>

          <section className="panel" aria-label="Cost of waiting">
            <div className="panel-head">
              <h2>If the rest waits</h2>
            </div>
            <WaitingChart waiting={plan.deferred_cost_of_waiting} />
            <p className="small muted">
              Expected extra cost of the {plan.deferred.length} works not funded: repairs grow and crash risk builds while they wait.
            </p>
            <details>
              <summary>Works not funded ({plan.deferred.length})</summary>
              <div className="table-scroll">
                <table className="data stack">
                  <thead><tr><th>Where</th><th>Work</th><th className="r">Cost</th><th className="r">Extra cost if it waits 12 months</th></tr></thead>
                  <tbody>
                    {plan.deferred.map((d) => {
                      const w = byId.get(d.iv_id);
                      return (
                        <tr key={d.iv_id}>
                          <td data-label="Where" className="num">{w ? km(w.ch_from_m) : d.target_id}</td>
                          <td data-label="Work">{w?.treatment_description ?? label(d.treatment_code)}</td>
                          <td data-label="Cost" className="r num">{rupees(d.cost_inr)}</td>
                          <td data-label="If it waits 12 months" className="r num">{rupees(d.delay_cost_12m)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </details>
          </section>
        </div>
      )}
    </div>
  );
}
