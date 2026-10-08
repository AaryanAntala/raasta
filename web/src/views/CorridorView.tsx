import { useEffect, useState } from "react";
import { api, kmNum, REVIEWABLE, type Corridor, type Finding, type SegmentCollection } from "../api";
import Dock from "../components/Dock";
import { ErrorNote, Loading, useLoad } from "../components/Status";
import MapView, { LAYERS, type Layer } from "./MapView";
import SegmentPanel from "./SegmentPanel";
import { isNarrow } from "../ui";

/** The corridor screen: overview on the left, the map and strip in the middle, the selected stretch on the right. */
export default function CorridorView({ corridor, segmentId, onSegment }: {
  corridor: Corridor; segmentId: string | null; onSegment: (id: string) => void;
}) {
  const [segments, segErr] = useLoad<SegmentCollection>(() => api.segments(corridor.id), [corridor.id]);
  const [findings] = useLoad<Finding[]>(() => api.findings(corridor.id), [corridor.id]);
  const [distress] = useLoad(() => api.register(corridor.id, "distress"), [corridor.id]);
  const [layer, setLayer] = useState<Layer>("rating");
  const [showFindings, setShowFindings] = useState(true);
  // On a phone the stretch details sit below the map: bring them into view when a stretch is chosen.
  useEffect(() => {
    if (segmentId && isNarrow()) document.querySelector(".inspector")?.scrollIntoView({ behavior: "smooth", block: "start" });
  }, [segmentId]);

  if (segErr) return <ErrorNote error={segErr} />;
  if (!segments) return <Loading what="road segments" />;

  const total = corridor.segments.total;
  const rated = corridor.segments.assessable;
  const bands = corridor.segments.bands;
  const asset = (findings ?? []).filter((f) => f.finding_type !== "distress");
  const surface = (findings ?? []).filter((f) => f.finding_type === "distress");
  const critical = asset.filter((f) => f.finding_type === "missing" && f.criticality === "critical").length;
  const surfaceBy = (c: string) => surface.filter((f) => f.criticality === c).length;
  const likelyRepair = segments.features.filter((f) => (f.properties.p_below_2_12m ?? 0) >= 0.5).length;
  const actionable = (findings ?? []).filter((f) => REVIEWABLE.includes(f.finding_type));

  return (
    <div className={segmentId ? "corridor has-inspector" : "corridor"}>
      <aside className="overview" aria-label="Corridor overview">
        <h1>{corridor.name}</h1>
        <p className="muted small">
          {corridor.length_km.toFixed(1)} km · {total} stretches of 100 m · {corridor.highway_class}
        </p>

        {corridor.lighting === "night" && (
          <p className="notice small">
            <strong>Night survey.</strong> Headlights show lit signs, not cracks, barriers or faded lines, so only signs are
            assessed here and every stretch is shown as not rated. Sign brightness is a relative measure from one camera and
            is not a retroreflectivity reading.
          </p>
        )}
        <section className="block">
          <h2>Pavement condition</h2>
          <p className="muted small">IRC:82-2015 rating, 1 (worst) to 3 (best)</p>
          <div className="stack-bar" aria-hidden="true">
            {(["Good", "Fair", "Poor"] as const).map((b) => (bands[b] ? <span key={b} className={`fill-${b.toLowerCase()}`} style={{ flex: bands[b] }} /> : null))}
            {total - rated > 0 && <span className="hatch" style={{ flex: total - rated }} />}
          </div>
          <dl className="counts">
            <div><dt><i className="swatch fill-good" />Good</dt><dd className="num">{bands.Good ?? 0}</dd></div>
            <div><dt><i className="swatch fill-fair" />Fair</dt><dd className="num">{bands.Fair ?? 0}</dd></div>
            <div><dt><i className="swatch fill-poor" />Poor</dt><dd className="num">{bands.Poor ?? 0}</dd></div>
            <div><dt><i className="swatch hatch" />Not rated</dt><dd className="num">{total - rated}</dd></div>
          </dl>
          <p className="small">
            Not rated means too few clear photos to judge that stretch (for example, where the drive left the road or
            the frames were blurred). Raasta leaves these blank instead of guessing; they are on the re-survey list.
          </p>
        </section>

        <section className="block">
          <h2>Needs your attention</h2>
          <ul className="attention">
            <li>
              <a href="#/review" className="attention-item">
                <span className="attention-count num">{critical}</span>
                <span>critical signs required by the rules but not found in the photos</span>
              </a>
            </li>
            <li>
              <a href="#/review" className="attention-item">
                <span className="attention-count num">{surface.length}</span>
                <span>road-surface findings (cracking and potholes): {surfaceBy("critical")} critical, {surfaceBy("major")} major, {surfaceBy("advisory")} advisory</span>
              </a>
            </li>
            <li>
              <a href="#/plan" className="attention-item">
                <span className="attention-count num">{likelyRepair}</span>
                <span>stretches with at least an even chance of needing preventive works (rating 2.0 or below) within 12 months</span>
              </a>
            </li>
            <li>
              <a href="#/register" className="attention-item">
                <span className="attention-count num">{distress ? distress.length : "…"}</span>
                <span>cracks, potholes and patches the photos show (the register lists each one with its photo)</span>
              </a>
            </li>
            <li>
              <a href="#/review" className="attention-item">
                <span className="attention-count num">{actionable.length}</span>
                <span>findings in total to review (critical, major and advisory)</span>
              </a>
            </li>
          </ul>
        </section>

        <section className="block">
          <h2>Colour key</h2>
          <ul className="legend">
            {layer === "rating" && (<><li><i className="swatch fill-good" />Good</li><li><i className="swatch fill-fair" />Fair</li><li><i className="swatch fill-poor" />Poor</li><li><i className="swatch hatch" />Not rated</li></>)}
            {layer === "risk" && (<><li><i className="swatch risk-low" />Unlikely to reach 2.0</li><li><i className="swatch risk-mid" />Even chance</li><li><i className="swatch risk-high" />Likely</li><li><i className="swatch hatch" />Not rated</li></>)}
            {layer === "drainage" && (<><li><i className="swatch fill-good" />Drain clear</li><li><i className="swatch fill-poor" />Blocked</li><li><i className="swatch fill-fair" />No drain seen</li><li><i className="swatch hatch" />Not visible</li></>)}
            {layer === "coverage" && (<><li><i className="swatch cover-none" />Not imaged</li><li><i className="swatch cover-part" />Partly imaged</li><li><i className="swatch cover-full" />Fully imaged</li></>)}
          </ul>
        </section>
      </aside>

      <div className="map-col">
        <div className="map-toolbar">
          <div className="seg" role="group" aria-label="Colour the road by">
            {LAYERS.map(([k, name]) => (
              <button key={k} aria-pressed={layer === k} className={layer === k ? "on" : ""} onClick={() => setLayer(k)}>{name}</button>
            ))}
          </div>
          <label className="toggle">
            <input type="checkbox" checked={showFindings} onChange={(e) => setShowFindings(e.target.checked)} /> Show findings to review
          </label>
        </div>
        {!segmentId && <p className="hint small">Tap or click any stretch of road, on the map or the strip below it, to see its condition, forecast and photos.</p>}
        <MapView segments={segments} findings={findings} layer={layer} showFindings={showFindings} segmentId={segmentId} onSegment={onSegment} />
        <Dock segments={segments} findings={findings ?? []} selectedStart={segmentId ? segments.features.find((f) => f.properties.segment_id === segmentId)?.properties.ch_start_m ?? null : null} onSegment={onSegment} />
      </div>

      {segmentId && (
        <SegmentPanel corridor={corridor} segmentId={segmentId} onClose={() => onSegment("")} />
      )}
      <span className="sr-only" aria-live="polite">{segmentId ? `Selected stretch at ${kmNum(segments.features.find((f) => f.properties.segment_id === segmentId)?.properties.ch_start_m ?? 0)} km` : ""}</span>
    </div>
  );
}
