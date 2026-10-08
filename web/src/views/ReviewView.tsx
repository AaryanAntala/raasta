import { useEffect, useMemo, useRef, useState } from "react";
import { api, kmNum, label, REVIEWABLE, type Corridor, type Decision, type Finding } from "../api";
import { EvidenceStrip } from "../components/Evidence";
import { ErrorNote, Loading, useLoad } from "../components/Status";
import { sendDecision, useDecisions, useReviewer } from "../decisions";
import { isNarrow } from "../ui";

type Req = { sign_type?: string; side?: string; window_start_m?: number; window_end_m?: number };

const SIGN: Record<string, string> = {
  curve_left: "Left curve warning sign",
  curve_right: "Right curve warning sign",
  chevron: "Chevron markers",
  side_road: "Side-road junction warning sign",
  t_junction: "T-junction warning sign",
};
const WHAT: Record<string, string> = { missing: "not found", damaged: "damaged", faded: "faded", obscured: "obscured" };
const DISTRESS_TITLE: Record<string, string> = {
  CRACKING_POOR: "Cracking, Poor band", CRACKING_FAIR: "Cracking, Fair band", CRACKING_GOOD: "Cracking, below the Fair band",
  POTHOLE_POOR: "Pothole, Poor band", POTHOLE_SEEN: "Pothole",
};
const CRACKS = ["alligator_crack", "longitudinal_crack", "transverse_crack"];
const RULE: Record<string, string> = {
  CURVE_WARNING_SIGN: "A curve warning sign is needed before this curve, because approach speed is more than 15 km/h above the safe speed on the curve.",
  CHEVRONS: "Chevron markers are needed along the outside of this curve.",
  JUNCTION_SIGN: "A warning sign is needed on the approach to this junction.",
};
const RANK: Record<string, number> = { critical: 0, major: 1, advisory: 2 };
const CRIT_STYLE: Record<string, string> = { critical: "crit-critical", major: "crit-major", advisory: "crit-advisory" };
const DECISION_LABEL: Record<Decision, string> = { accept: "Accepted", correct: "Corrected", reject: "Rejected" };

const RULE_SIGN: Record<string, string> = { CURVE_WARNING_SIGN: "Curve warning sign", CHEVRONS: "Chevron markers", JUNCTION_SIGN: "Junction warning sign" };
const reqOf = (f: Finding, full?: Finding | null) => ((full?.requirement ?? f.requirement) ?? {}) as Req;
/** Short title for the list; the detail view uses the exact sign type once the full record has loaded. */
export const titleOf = (f: Finding, full?: Finding | null) => {
  if (f.finding_type === "distress") return DISTRESS_TITLE[f.rule_id ?? ""] ?? "Pavement distress";
  const sign = reqOf(f, full).sign_type;
  const what = sign ? SIGN[sign] ?? `${label(sign)} sign` : RULE_SIGN[f.rule_id ?? ""] ?? label(f.asset_type ?? "asset");
  return `${what} ${WHAT[f.finding_type] ?? f.finding_type}`;
};

/** Findings to review, one at a time, with the photo evidence and the rule beside each. Keys: J/K move, A accept, C correct, R reject. */
export default function ReviewView({ corridor }: { corridor: Corridor }) {
  const [findings, error] = useLoad(() => api.findings(corridor.id), [corridor.id]);
  const decisions = useDecisions();
  const [reviewer, setReviewer] = useReviewer();
  const [openOnly, setOpenOnly] = useState(true);
  const [crit, setCrit] = useState("");
  const [selected, setSelected] = useState<string | null>(null);
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);
  const [sendError, setSendError] = useState<string | null>(null);
  const detail = useRef<HTMLElement>(null);

  const all = useMemo(() => (findings ?? []).filter((f) => REVIEWABLE.includes(f.finding_type))
    .sort((a, b) => (RANK[a.criticality ?? "advisory"] ?? 3) - (RANK[b.criticality ?? "advisory"] ?? 3) || a.chainage_m - b.chainage_m), [findings]);
  const queue = all.filter((f) => (!openOnly || !decisions.has(f.finding_id)) && (!crit || f.criticality === crit));
  const current = queue.find((f) => f.finding_id === selected) ?? queue[0] ?? null;
  const [full] = useLoad<Finding | null>(
    () => (current ? api.finding(corridor.id, current.finding_id) : Promise.resolve(null)),
    [corridor.id, current?.finding_id],
  );
  const shown = full && current && full.finding_id === current.finding_id ? full : null;
  const count = (c: string) => all.filter((f) => !c || f.criticality === c).length;
  const reviewed = all.filter((f) => decisions.has(f.finding_id)).length;

  const decide = async (f: Finding, d: Decision) => {
    setSendError(null);
    if (!reviewer.trim()) {
      setSendError("Enter your name above first: every decision is signed.");
      return;
    }
    setBusy(true);
    try {
      await sendDecision(corridor.id, "finding", f.finding_id, d, reviewer, note.trim() || undefined);
      const i = queue.findIndex((q) => q.finding_id === f.finding_id);
      setSelected((queue[i + 1] ?? queue[i - 1])?.finding_id ?? null);
      setNote("");
    } catch (e) {
      setSendError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement;
      if (target.closest("input, textarea, select") || e.metaKey || e.ctrlKey || e.altKey) return;
      const i = current ? queue.findIndex((q) => q.finding_id === current.finding_id) : -1;
      if (e.key === "j" && queue[i + 1]) setSelected(queue[i + 1].finding_id);
      else if (e.key === "k" && i > 0) setSelected(queue[i - 1].finding_id);
      else if (current && !busy && e.key === "a") void decide(current, "accept");
      else if (current && !busy && e.key === "c") void decide(current, "correct");
      else if (current && !busy && e.key === "r") void decide(current, "reject");
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
    // decide reads the current queue and reviewer; re-subscribing on each change keeps the keys in step with the screen
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [queue, current, reviewer, note, busy]);

  if (error) return <ErrorNote error={error} />;
  if (!findings) return <Loading what="findings" />;
  const cur = current;
  const decidedHere = cur ? decisions.get(cur.finding_id) : undefined;

  return (
    <div className="page review-page">
      <header className="page-head">
        <div>
          <h1>Review findings</h1>
          <p className="muted">
            Signs that the IRC rules require here but the photos do not show. Check the evidence, then accept, correct or reject
            each one. Raasta proposes; you decide.
          </p>
        </div>
        <div className="page-head-side">
          <label className="field">
            <span>Your name (signs every decision)</span>
            <input type="text" value={reviewer} maxLength={80} onChange={(e) => setReviewer(e.target.value)} placeholder="e.g. R. Sharma" />
          </label>
          <div className="progress" aria-label={`${reviewed} of ${all.length} findings reviewed`}>
            <div className="progress-text"><strong className="num">{reviewed}</strong> of <span className="num">{all.length}</span> reviewed</div>
            <div className="progress-track"><span style={{ transform: `scaleX(${all.length ? reviewed / all.length : 0})` }} /></div>
          </div>
        </div>
      </header>

      <div className="split">
        <section className="queue" aria-label="Findings to review">
          <div className="queue-head">
            <div className="seg" role="group" aria-label="Priority">
              {[["", "All"], ["critical", "Critical"], ["major", "Major"], ["advisory", "Advisory"]].map(([k, name]) => (
                <button key={k} aria-pressed={crit === k} className={crit === k ? "on" : ""} onClick={() => setCrit(k)}>
                  {name} <span className="num mut2">{count(k)}</span>
                </button>
              ))}
            </div>
            <label className="toggle">
              <input type="checkbox" checked={openOnly} onChange={(e) => setOpenOnly(e.target.checked)} /> Only undecided
            </label>
          </div>
          {!queue.length ? (
            <p className="empty">Nothing left to review{openOnly ? " here. Switch off “Only undecided” to see decided items." : " in this view."}</p>
          ) : (
            <ul className="queue-list">
              {queue.map((f) => {
                const d = decisions.get(f.finding_id);
                const on = cur?.finding_id === f.finding_id;
                return (
                  <li key={f.finding_id}>
                    <button className={on ? "queue-row on" : "queue-row"} aria-current={on ? "true" : undefined}
                      onClick={() => {
                        setSelected(f.finding_id);
                        // on a phone the evidence sits below the list: show it
                        if (isNarrow()) detail.current?.scrollIntoView({ behavior: "smooth", block: "start" });
                      }}>
                      <span className={`dot ${f.criticality ? CRIT_STYLE[f.criticality] : ""}`} aria-hidden="true" />
                      <span className="queue-text">
                        <span className="queue-title">{titleOf(f, selected === f.finding_id ? shown : null)}</span>
                        <span className="muted small num">km {kmNum(f.chainage_m)}{d ? ` · ${DECISION_LABEL[d]}` : ""}</span>
                      </span>
                      <span className={`badge ${f.criticality ? CRIT_STYLE[f.criticality] : ""}`}>{f.criticality}</span>
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
          <p className="keys muted small"><kbd>J</kbd> next <kbd>K</kbd> previous <kbd>A</kbd> accept <kbd>C</kbd> correct <kbd>R</kbd> reject</p>
        </section>

        <section className="detail" aria-label="Finding" ref={detail}>
          {!cur ? (
            <p className="empty">Select a finding to see its evidence.</p>
          ) : (
            <>
              <div className="detail-head">
                <div className="detail-meta">
                  <span className={`badge ${CRIT_STYLE[cur.criticality ?? "advisory"]}`}>{cur.criticality ?? "advisory"}</span>
                  {decidedHere && <span className="badge decided">{DECISION_LABEL[decidedHere]} by you earlier</span>}
                </div>
                <h2>{titleOf(cur, shown)}</h2>
                <p className="muted">
                  <span className="num">km {kmNum(cur.chainage_m)}</span>
                  {reqOf(cur, shown).side && <> · {reqOf(cur, shown).side === "L" ? "left" : "right"} side</>}
                  {cur.segment_id && <> · <a href={`#/corridor/${cur.segment_id}`}>show on map</a></>}
                </p>
              </div>

              <EvidenceStrip corridorId={corridor.id} imageIds={cur.evidence_image_ids}
                highlight={cur.asset_type === "traffic_sign" ? ["traffic_sign"] : cur.finding_type === "distress" ? (cur.rule_id?.startsWith("POTHOLE") ? ["pothole"] : CRACKS) : undefined} />

              <div className="decide">
                <div className="decision-buttons" role="group" aria-label="Your decision">
                  <button className="btn btn-primary" disabled={busy} onClick={() => decide(cur, "accept")}>Accept<span className="key-hint"> · A</span></button>
                  <button className="btn btn-secondary" disabled={busy} onClick={() => decide(cur, "correct")}>Correct<span className="key-hint"> · C</span></button>
                  <button className="btn btn-secondary" disabled={busy} onClick={() => decide(cur, "reject")}>Reject<span className="key-hint"> · R</span></button>
                </div>
                <label className="field">
                  <span>Note (optional). For “Correct”, say what is different.</span>
                  <input type="text" value={note} maxLength={300} onChange={(e) => setNote(e.target.value)}
                    placeholder="e.g. sign is hidden behind a tree; needs a site visit" />
                </label>
                {sendError && <p className="error small" role="alert">{sendError}</p>}
                <p className="muted small">Every decision is saved with your name and the time. Changing it later adds a new entry; nothing is overwritten.</p>
              </div>
            </>
          )}
        </section>

        {cur && (
          <aside className="rule-panel" aria-label="Rule and source">
            <h3>{cur.finding_type === "distress" ? "What was seen" : "What the rule requires"}</h3>
            <p>{cur.finding_type === "distress" ? (cur.detail ?? "Road-surface distress was detected here.") : (RULE[cur.rule_id ?? ""] ?? "The rule text is in the source below.")}</p>
            {reqOf(cur, shown).window_start_m !== undefined && reqOf(cur, shown).window_end_m !== undefined && (
              <>
                <h3>Where Raasta looked</h3>
                <p>
                  Photos from <span className="num">{reqOf(cur, shown).window_start_m} m</span> to{" "}
                  <span className="num">{reqOf(cur, shown).window_end_m} m</span> along the road, measured from the point the rule applies to.
                </p>
              </>
            )}
            <h3>How sure Raasta is</h3>
            <p>
              {cur.confidence !== null ? <><span className="num">{Math.round(cur.confidence * 100)}%</span> confidence in this finding.</> : "No confidence recorded."}
              {" "}A high number is not proof; the photos are the evidence.
            </p>
            <h3>Source</h3>
            <p className="small muted">{cur.citation ?? "—"}</p>
          </aside>
        )}
      </div>
    </div>
  );
}
