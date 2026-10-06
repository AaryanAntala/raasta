import { useRef, useState, type MouseEvent } from "react";
import { api, label, type Corridor } from "../api";
import { ErrorNote, Loading, useLoad } from "../components/Status";

const DESCRIBE: [string, (v: string) => string][] = [
  ["data-segment-id", (v) => `Segment ${v}`],
  ["data-finding-id", (v) => `Finding ${v}`],
  ["data-rule-id", (v) => `Rule ${v}`],
  ["data-sign-type", (v) => label(v)],
  ["data-treatments", (v) => v.split(" ").map(label).join(", ")],
  ["data-feature-id", (v) => label(v.replace(/_\d+$/, ""))],
];

/** The chainage strip chart, one kilometre at a time, as drawn by the API. Hover for details, click to open a segment. */
export default function StripView({ corridor, onSegment }: { corridor: Corridor; onSegment: (id: string) => void }) {
  const kms = Math.max(1, Math.ceil(corridor.length_km));
  const [k, setK] = useState(0);
  const [svg, error] = useLoad(() => api.stripSvg(corridor.id, k * 1000, Math.min((k + 1) * 1000, corridor.length_km * 1000)), [corridor.id, k]);
  const [tip, setTip] = useState<{ x: number; y: number; text: string } | null>(null);
  const box = useRef<HTMLDivElement>(null);

  const describe = (el: Element | null): string | null => {
    for (let e = el; e && e !== box.current; e = e.parentElement) {
      const parts = DESCRIBE.filter(([a]) => e!.hasAttribute(a)).map(([a, f]) => f(e!.getAttribute(a)!));
      if (parts.length) return parts.join(" · ");
    }
    return null;
  };
  const onMove = (e: MouseEvent) => {
    const text = describe(e.target as Element);
    const r = box.current?.getBoundingClientRect();
    setTip(text && r ? { x: e.clientX - r.left + 12, y: e.clientY - r.top + 12, text } : null);
  };
  const onClick = (e: MouseEvent) => {
    const seg = (e.target as Element).closest("[data-segment-id]")?.getAttribute("data-segment-id");
    if (seg) onSegment(seg);
  };

  return (
    <section className="page">
      <header className="page-head">
        <div>
          <h1>Strip chart</h1>
          <p className="muted">One kilometre of road at a time, with every layer lined up on the same distance scale. Hover for details; click a stretch to open it.</p>
        </div>
      </header>
      <div className="filters">
        <button className="btn btn-secondary btn-sm" onClick={() => setK(Math.max(0, k - 1))} disabled={k === 0}>← Previous km</button>
        <label>Kilometre{" "}
          <select value={k} onChange={(e) => setK(Number(e.target.value))}>
            {Array.from({ length: kms }, (_, i) => <option key={i} value={i}>{i} to {Math.min(i + 1, corridor.length_km).toFixed(1)}</option>)}
          </select>
        </label>
        <button className="btn btn-secondary btn-sm" onClick={() => setK(Math.min(kms - 1, k + 1))} disabled={k >= kms - 1}>Next km →</button>
        <span className="filters-end">
          <a className="btn btn-ghost btn-sm" href={api.exportUrl(corridor.id, "segments")}>Segments CSV</a>
          <a className="btn btn-ghost btn-sm" href={api.exportUrl(corridor.id, "findings")}>Findings CSV</a>
        </span>
      </div>
      <p className="muted small only-sm">Swipe sideways to see the whole kilometre.</p>
      <p className="muted small">
        Tracks: road and features, rating (hatched: not assessable), cracking and potholes, assets left and right
        (triangle sign, square barrier, circle delineator; a cross marks a bad condition), findings (× missing, ! damaged,
        ? cannot be checked), drainage, 12-month risk and imaging coverage.
      </p>
      {error ? <ErrorNote error={error} /> : !svg ? <Loading what="strip" /> : (
        <div className="strip" ref={box} onMouseMove={onMove} onMouseLeave={() => setTip(null)} onClick={onClick}>
          {/* SVG produced by our own API with every text value escaped (reporting/strip.py) */}
          <div dangerouslySetInnerHTML={{ __html: svg }} />
          {tip && <div className="tooltip" style={{ left: tip.x, top: tip.y }}>{tip.text}</div>}
        </div>
      )}
    </section>
  );
}
