import { useCallback, useEffect, useState } from "react";
import { api, type AuditEntry } from "../api";
import { ErrorNote, Loading } from "../components/Status";

export default function AuditView() {
  const [log, setLog] = useState<{ entries: AuditEntry[]; verification?: { valid: boolean; first_bad_seq: number | null; n: number } } | null>(null);
  const [error, setError] = useState<unknown>(null);
  const load = useCallback(() => {
    api.auditLog().then(setLog, setError);
  }, []);
  useEffect(load, [load]);
  const reset = async () => {
    await api.resetDemo();
    load();
  };
  if (error) return <ErrorNote error={error} />;
  if (!log) return <Loading what="review log" />;
  const v = log.verification;
  return (
    <section>
      <h2>Review log</h2>
      <p className="muted small">
        Every accept or reject is signed with the reviewer's name and chained to the previous entry by a SHA-256 hash, so
        any later change, removal or reordering is detected. In this open demo the log lives in your browser session only.
      </p>
      {v && (
        <p className={v.valid ? "badge ok" : "badge warn"}>
          {v.valid ? `Chain verified: ${v.n} ${v.n === 1 ? "entry" : "entries"} intact.` : `Chain broken at entry ${v.first_bad_seq}.`}
        </p>
      )}
      <div className="filters">
        <button onClick={load}>Verify again</button>
        <button onClick={reset}>Reset demo</button>
      </div>
      {!log.entries.length ? <p className="muted">No reviews yet. Accept or reject a finding or a planned work to start the log.</p> : (
        <table className="data">
          <thead><tr><th>#</th><th>When (UTC)</th><th>Who</th><th>Decision</th><th>Item</th><th>Hash</th></tr></thead>
          <tbody>
            {log.entries.map((e) => (
              <tr key={e.seq}>
                <td>{e.seq}</td>
                <td>{e.ts.replace("T", " ").replace("+00:00", "")}</td>
                <td>{e.actor}</td>
                <td>{e.action.replace("review.", "")}</td>
                <td>{String(e.payload.item_type)} {String(e.payload.item_id)}</td>
                <td><code title={e.hash}>{e.hash.slice(0, 12)}…</code></td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}
