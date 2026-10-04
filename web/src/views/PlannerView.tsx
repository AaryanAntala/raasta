import { useEffect, useMemo, useState } from "react";
import { api, km, label, rupees, type Corridor, type Plan } from "../api";
import { FrontierChart, WaitingChart } from "../components/Charts";
import Review from "../components/Review";
import { ErrorNote, Loading, useLoad } from "../components/Status";

const OUTCOME: Record<string, string> = {
  optimal: "Best possible programme for this budget.",
  feasible: "Good programme found within the time limit (not proven best).",
  must_do_exceeds_budget: "The budget does not cover the works that must be done; the shortfall is shown.",
  infeasible: "No programme satisfies the constraints.",
};
const ASSUMPTION: Record<string, string> = {
  vsl_low: "value of life ×60", vsl_high: "value of life ×80", benefit_p10: "pessimistic benefits",
  benefit_p90: "optimistic benefits", cost_plus_20: "costs +20%", cost_minus_20: "costs −20%",
};

export default function PlannerView({ corridor }: { corridor: Corridor }) {
  const [scenario, setScenario] = useState<"standard" | "pre_monsoon">("standard");
  const [lam, setLam] = useState(1);
  const [frontier, fErr] = useLoad(() => api.frontier(corridor.id, scenario), [corridor.id, scenario]);
  const [works] = useLoad(() => api.works(corridor.id, scenario), [corridor.id, scenario]);
  const [sens] = useLoad(() => api.sensitivity(corridor.id, scenario), [corridor.id, scenario]);
  const top = frontier ? Math.max(...frontier.map((p) => p.budget_inr)) : 0;
  const [budget, setBudget] = useState<number | null>(null);
  const [plan, setPlan] = useState<Plan | null>(null);
  const [error, setError] = useState<unknown>(null);

  useEffect(() => {
    if (frontier && budget === null) setBudget(Math.round(top * 0.25));
  }, [frontier, budget, top]);
  useEffect(() => {
    if (budget === null) return;
    let live = true;
    const t = setTimeout(() => {
      api.plan(corridor.id, { budget_inr: budget, lambda_safety: lam, scenario, must_do_policy: true })
        .then((p) => live && (setPlan(p), setError(null)), (e) => live && setError(e));
    }, 350);
    return () => {
      live = false;
      clearTimeout(t);
    };
  }, [corridor.id, budget, lam, scenario]);

  const byId = useMemo(() => new Map((works ?? []).map((w) => [w.iv_id, w])), [works]);
  if (fErr) return <ErrorNote error={fErr} />;
  if (!frontier || budget === null) return <Loading what="budget curve" />;
  const selected = plan ? plan.selected_iv_ids.map((id) => byId.get(id)).filter((w) => w !== undefined) : [];
  const robust = sens ? Math.min(...sens.map((s) => s.jaccard)) : null;

  return (
    <div className="planner">
      <section className="controls">
        <h2>Budget planner</h2>
        <fieldset className="row">
          <legend>Scenario</legend>
          <label><input type="radio" checked={scenario === "standard"} onChange={() => setScenario("standard")} /> Next 12 months</label>
          <label><input type="radio" checked={scenario === "pre_monsoon"} onChange={() => setScenario("pre_monsoon")} /> Pre-monsoon plan</label>
        </fieldset>
        <label className="slider">
          Budget: <strong>{rupees(budget)}</strong>
          <input type="range" min={0} max={top} step={Math.max(1000, Math.round(top / 200))} value={budget}
            onChange={(e) => setBudget(Number(e.target.value))} aria-label="Budget in rupees" />
        </label>
        <label className="slider">
          Weight on safety benefit: <strong>{lam.toFixed(1)}</strong>
          <input type="range" min={0} max={3} step={0.1} value={lam} onChange={(e) => setLam(Number(e.target.value))} aria-label="Weight on safety benefit" />
        </label>
        <FrontierChart points={frontier} budget={budget} />
        <p className="muted small">Each point is the best programme for that budget; the band shows the benefit's uncertainty.</p>
        {robust !== null && (
          <p className={robust >= 0.7 ? "badge ok" : "badge warn"}>
            {robust >= 0.7 ? "Robust plan" : "Plan sensitive to assumptions"}: the programme overlaps by at least{" "}
            {Math.round(robust * 100)}% under {sens!.map((s) => ASSUMPTION[s.assumption] ?? s.assumption).join(", ")}.
          </p>
        )}
      </section>
      <section className="results">
        {error ? <ErrorNote error={error} /> : !plan ? <Loading what="plan" /> : (
          <>
            <p className="note">{OUTCOME[plan.params.outcome] ?? plan.params.outcome}
              {plan.params.shortfall_inr > 0 && <> Shortfall: <strong>{rupees(plan.params.shortfall_inr)}</strong>.</>}
              {plan.params.works_complete_by_month !== undefined && (
                <> Works must be complete within {plan.params.works_complete_by_month} months, before the monsoon.</>
              )}
            </p>
            <div className="totals">
              <div><span>Cost</span><strong>{rupees(plan.totals.cost_inr)}</strong></div>
              <div><span>Benefit</span><strong>{rupees(plan.totals.benefit_inr)}</strong>
                <small>{rupees(plan.totals.benefit_lo_inr)}–{rupees(plan.totals.benefit_hi_inr)}</small></div>
              <div><span>Works</span><strong>{plan.totals.n_selected}</strong></div>
              <div><span>Road treated</span><strong>{plan.totals.km_treated.toFixed(1)} km</strong></div>
              <div><span>Assets fixed</span><strong>{plan.totals.assets_fixed}</strong></div>
            </div>
            <h3>Selected works</h3>
            <table className="data">
              <thead><tr><th>Where</th><th>Work</th><th>Cost</th><th>Benefit</th><th>Review</th></tr></thead>
              <tbody>
                {selected.map((w) => (
                  <tr key={w.iv_id}>
                    <td>{km(w.ch_from_m)}{w.side ? ` (${w.side === "L" ? "left" : "right"})` : ""}</td>
                    <td>{w.treatment_description}{w.must_do && <span className="tag">must do</span>}</td>
                    <td>{rupees(w.cost_inr)}</td>
                    <td>{rupees(w.benefit_pav_inr + lam * w.benefit_safety_inr)}</td>
                    <td><Review corridorId={corridor.id} itemType="plan_item" itemId={w.iv_id} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
            <h3>If the rest waits</h3>
            <WaitingChart waiting={plan.deferred_cost_of_waiting} />
            <p className="muted small">Expected extra cost of the {plan.deferred.length} deferred works: repairs grow and crash risk accrues while they wait.</p>
            <details>
              <summary>Deferred works ({plan.deferred.length})</summary>
              <table className="data">
                <thead><tr><th>Where</th><th>Work</th><th>Cost</th><th>Waiting 12 months adds</th></tr></thead>
                <tbody>
                  {plan.deferred.map((d) => {
                    const w = byId.get(d.iv_id);
                    return (
                      <tr key={d.iv_id}>
                        <td>{w ? km(w.ch_from_m) : d.target_id}</td>
                        <td>{w?.treatment_description ?? label(d.treatment_code)}</td>
                        <td>{rupees(d.cost_inr)}</td>
                        <td>{rupees(d.delay_cost_12m)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </details>
          </>
        )}
      </section>
    </div>
  );
}
