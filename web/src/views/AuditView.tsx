import { useCallback, useEffect, useState } from "react";
import { api, type AuditEntry } from "../api";
import { ErrorNote, Loading } from "../components/Status";
import { announceDecision } from "../decisions";

/** The review log: every decision, signed and chained, so a later edit or removal shows. */
export default function AuditView() {
  const [log, setLog] = useState<{ entries: AuditEntry[]; verification?: { valid: boolean; first_bad_seq: number | null; n: number } } | null>(null);
  const [error, setError] = useState<unknown>(null);
  const load = useCallback(() => {
    api.auditLog().then(setLog, setError);
  }, []);
  useEffect(load, [load]);
  const reset = async () => {
    await api.resetDemo();
    announceDecision();
    load();
  };
  if (error) return <ErrorNote error={error} />;
  if (!log) return <Loading what="review log" />;
  const v = log.verification;
  return (
    <div>
      <div className="panel-head">
        <h2>Review log</h2>
        <div className="row-actions">
          <button className="btn btn-secondary btn-sm" onClick={load}>Check the chain</button>
          <button className="btn btn-ghost btn-sm" onClick={reset}>Reset demo</button>
        </div>
      </div>
      <p className="muted small">
        Each decision is signed with the reviewer&apos;s name and linked to the entry before it by a SHA-256 hash, so any later
        change, removal or reordering shows. In this open demo the log lives in your browser session only.
      </p>
      {v && (
        <p className={v.valid ? "badge ok" : "badge warn"}>
          {v.valid ? `Chain intact: ${v.n} ${v.n === 1 ? "entry" : "entries"}.` : `Chain broken at entry ${v.first_bad_seq}.`}
        </p>
      )}
      {!log.entries.length ? (
        <p className="empty">No decisions yet. Accept, correct or reject a finding or a planned work to start the log.</p>
      ) : (
        <div className="table-scroll">
          <table className="data">
            <thead><tr><th>#</th><th>When (UTC)</th><th>Reviewer</th><th>Decision</th><th>Item</th><th>Hash</th></tr></thead>
            <tbody>
              {log.entries.map((e) => (
                <tr key={e.seq}>
                  <td className="num">{e.seq}</td>
                  <td className="num">{e.ts.replace("T", " ").replace("+00:00", "")}</td>
                  <td>{e.actor}</td>
                  <td>{e.action.replace("review.", "")}</td>
                  <td>{String(e.payload.item_type).replace("_", " ")} <span className="num">{String(e.payload.item_id)}</span></td>
                  <td><code title={e.hash}>{e.hash.slice(0, 12)}…</code></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
