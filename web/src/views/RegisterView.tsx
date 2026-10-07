import { Fragment, useMemo, useState } from "react";
import { api, kmNum, label, type Corridor, type RegisterRow } from "../api";
import { EvidenceImage } from "../components/Evidence";
import { ErrorNote, Loading, useLoad } from "../components/Status";

const PAGE = 100;

/** Everything the detectors found, placed on the road: the register the findings and ratings are built from. */
export default function RegisterView({ corridor, onSegment }: { corridor: Corridor; onSegment: (id: string) => void }) {
  const [rows, error] = useLoad<RegisterRow[]>(() => api.register(corridor.id), [corridor.id]);
  const [kind, setKind] = useState<"all" | "distress" | "asset">("all");
  const [cls, setCls] = useState("");
  const [side, setSide] = useState("");
  const [shown, setShown] = useState(PAGE);
  const [open, setOpen] = useState<string | null>(null);

  const counts = useMemo(() => {
    const m = new Map<string, { kind: string; n: number }>();
    for (const r of rows ?? []) m.set(r.class_name, { kind: r.kind, n: (m.get(r.class_name)?.n ?? 0) + 1 });
    return [...m.entries()].sort((a, b) => b[1].n - a[1].n);
  }, [rows]);
  const view = useMemo(
    () => (rows ?? []).filter((r) => (kind === "all" || r.kind === kind) && (!cls || r.class_name === cls) && (!side || r.side === side)),
    [rows, kind, cls, side],
  );
  if (error) return <ErrorNote error={error} />;
  if (!rows) return <Loading what="the register" />;

  const pick = (k: "all" | "distress" | "asset", c = "") => { setKind(k); setCls(c); setShown(PAGE); };
  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>Register: distress and assets</h1>
          <p className="muted">
            Every crack, pothole, sign, barrier and faded marking the photos show, placed on the road by distance. The
            ratings and the missing-asset checks are built from this list. These are detections, not reviewed findings.
          </p>
        </div>
        <a className="btn btn-secondary" href={api.exportUrl(corridor.id, "register")}>Download CSV</a>
      </header>

      <section className="panel" aria-label="What was found">
        <div className="seg" role="group" aria-label="Show">
          {(["all", "distress", "asset"] as const).map((k) => (
            <button key={k} aria-pressed={kind === k && !cls} className={kind === k && !cls ? "on" : ""} onClick={() => pick(k)}>
              {k === "all" ? `All (${rows.length})` : k === "distress" ? `Pavement distress (${rows.filter((r) => r.kind === "distress").length})` : `Roadside assets (${rows.filter((r) => r.kind === "asset").length})`}
            </button>
          ))}
        </div>
        <div className="chips">
          {counts.map(([c, v]) => (
            <button key={c} className={cls === c ? "chip on" : "chip"} onClick={() => pick(v.kind as "distress" | "asset", cls === c ? "" : c)}>
              {label(c)} <span className="num">{v.n}</span>
            </button>
          ))}
        </div>
        <p className="muted small">
          Size is the ground area the detection covers, with its range. There is no severity grade yet: the register shows how
          much and where, not how bad. Detectors miss things and sometimes see things that are not there; the photo is the check.
        </p>
      </section>

      <section className="panel" aria-label="The register">
        <div className="panel-head">
          <h2>{view.length.toLocaleString("en-IN")} items</h2>
          <label className="field inline"><span>Side</span>
            <select value={side} onChange={(e) => setSide(e.target.value)} aria-label="Side of the road">
              <option value="">Both</option><option value="L">Left</option><option value="R">Right</option>
            </select>
          </label>
        </div>
        {view.length === 0 ? <p className="empty">Nothing of this kind was found.</p> : (
          <div className="table-scroll">
            <table className="data stack">
              <thead><tr><th>Where</th><th>What</th><th>Side</th><th className="r">Size</th><th className="r">Confidence</th><th className="r">Photos</th><th /></tr></thead>
              <tbody>
                {view.slice(0, shown).map((r) => (
                  <Fragment key={r.obs_id}>
                    <tr>
                      <td data-label="Where" className="num">{kmNum(r.chainage_m)} km</td>
                      <td data-label="What">{label(r.class_name)}{r.sign_type ? ` · ${label(r.sign_type)}` : ""}</td>
                      <td data-label="Side">{r.side === "L" ? "Left" : r.side === "R" ? "Right" : "–"}</td>
                      <td data-label="Size" className="r num">
                        {r.extent_m2 === null ? "–" : `${r.extent_m2.toFixed(2)} m²`}
                        {r.extent_lo_m2 !== null && r.extent_hi_m2 !== null && <span className="muted small"> ({r.extent_lo_m2.toFixed(2)}–{r.extent_hi_m2.toFixed(2)})</span>}
                      </td>
                      <td data-label="Confidence" className="r num">{Math.round(r.confidence * 100)}%</td>
                      <td data-label="Photos" className="r num">{r.n_views}</td>
                      <td>
                        <button className="btn btn-secondary btn-sm" aria-expanded={open === r.obs_id} onClick={() => setOpen(open === r.obs_id ? null : r.obs_id)}>
                          {open === r.obs_id ? "Hide photo" : "Photo"}
                        </button>{" "}
                        {r.segment_id && <button className="btn btn-ghost btn-sm" onClick={() => onSegment(r.segment_id!)}>Stretch</button>}
                      </td>
                    </tr>
                    {open === r.obs_id && (
                      <tr><td colSpan={7}><EvidenceImage corridorId={corridor.id} imageId={r.image_id} /></td></tr>
                    )}
                  </Fragment>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {view.length > shown && <button className="btn btn-secondary" onClick={() => setShown((n) => n + PAGE)}>Show {Math.min(PAGE, view.length - shown)} more</button>}
      </section>
    </div>
  );
}
