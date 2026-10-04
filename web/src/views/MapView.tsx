import { useEffect, useRef, useState } from "react";
import {
  LngLatBounds,
  Map as MlMap,
  NavigationControl,
  type ErrorEvent,
  type ExpressionSpecification,
  type GeoJSONSource,
  type MapLayerMouseEvent,
  setWorkerUrl,
} from "maplibre-gl";
// MapLibre looks for its worker next to its own file, which a bundler does not copy: bundle it and point to it.
import workerUrl from "maplibre-gl/dist/maplibre-gl-worker.mjs?worker&url";

setWorkerUrl(workerUrl);
import { api, type Corridor, type Finding, type SegmentCollection } from "../api";
import { ErrorNote, Loading, useLoad } from "../components/Status";
import SegmentPanel from "./SegmentPanel";

const STYLE = "https://tiles.openfreemap.org/styles/positron";
type Layer = "rating" | "risk" | "drainage" | "coverage";
const LAYERS: [Layer, string][] = [
  ["rating", "IRC:82 rating"],
  ["risk", "Risk within 12 months"],
  ["drainage", "Drainage"],
  ["coverage", "Imaging coverage"],
];

function colourExpression(layer: Layer): ExpressionSpecification {
  switch (layer) {
    case "rating":
      return ["match", ["coalesce", ["get", "band"], "none"], "Good", "#2e7d32", "Fair", "#f9a825", "Poor", "#c62828", "#9e9e9e"];
    case "risk":
      return ["case", ["==", ["get", "p_below_2_12m"], null], "#9e9e9e",
        ["interpolate", ["linear"], ["get", "p_below_2_12m"], 0, "#e8f5e9", 0.5, "#ef6c00", 1, "#b71c1c"]];
    case "drainage":
      return ["case",
        ["any", ["==", ["get", "L", ["get", "drainage"]], "drain_blocked"], ["==", ["get", "R", ["get", "drainage"]], "drain_blocked"]], "#c62828",
        ["any", ["==", ["get", "L", ["get", "drainage"]], "no_drain_visible"], ["==", ["get", "R", ["get", "drainage"]], "no_drain_visible"]], "#ff8f00",
        ["any", ["==", ["get", "L", ["get", "drainage"]], "drain_clear"], ["==", ["get", "R", ["get", "drainage"]], "drain_clear"]], "#0277bd",
        "#9e9e9e"];
    case "coverage":
      return ["interpolate", ["linear"], ["get", "coverage_frac"], 0, "#eeeeee", 0.6, "#90caf9", 1, "#0d47a1"];
  }
}

const LEGEND: Record<Layer, [string, string][]> = {
  rating: [["#2e7d32", "Good"], ["#f9a825", "Fair"], ["#c62828", "Poor"], ["#9e9e9e", "Not assessable (dashed)"]],
  risk: [["#e8f5e9", "Unlikely"], ["#ef6c00", "Even chance"], ["#b71c1c", "Likely"], ["#9e9e9e", "Not assessable"]],
  drainage: [["#0277bd", "Clear"], ["#c62828", "Blocked"], ["#ff8f00", "No drain seen"], ["#9e9e9e", "Not visible"]],
  coverage: [["#eeeeee", "Not imaged"], ["#90caf9", "Partly"], ["#0d47a1", "Fully imaged"]],
};

export default function MapView({ corridor, segmentId, onSegment }: {
  corridor: Corridor; segmentId: string | null; onSegment: (id: string) => void;
}) {
  const box = useRef<HTMLDivElement>(null);
  const map = useRef<MlMap | null>(null);
  const [layer, setLayer] = useState<Layer>("rating");
  const [showFindings, setShowFindings] = useState(true);
  const [segments, segErr] = useLoad<SegmentCollection>(() => api.segments(corridor.id), [corridor.id]);
  const [findings] = useLoad<Finding[]>(() => api.findings(corridor.id), [corridor.id]);
  const [mapError, setMapError] = useState<string | null>(null);
  const [loaded, setLoaded] = useState(0);

  useEffect(() => {
    if (!box.current || !segments) return;
    const m = new MlMap({ container: box.current, style: STYLE, attributionControl: { compact: true } });
    map.current = m;
    m.addControl(new NavigationControl({ showCompass: false }), "top-right");
    m.on("error", (e: ErrorEvent) => setMapError(e.error?.message ?? "map error"));
    m.on("load", () => {
      m.addSource("segments", { type: "geojson", data: segments });
      m.addLayer({ id: "seg-line", type: "line", source: "segments",
        paint: { "line-width": 7, "line-color": colourExpression("rating") },
        layout: { "line-cap": "butt" } });
      m.addLayer({ id: "seg-blind", type: "line", source: "segments", filter: ["==", ["get", "assessable"], false],
        paint: { "line-width": 7, "line-color": "#ffffff", "line-dasharray": [0.6, 0.6] } });
      m.addLayer({ id: "seg-selected", type: "line", source: "segments", filter: ["==", ["get", "segment_id"], ""],
        paint: { "line-width": 13, "line-color": "#212121", "line-opacity": 0.35 } }, "seg-line");
      m.addSource("findings", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
      m.addLayer({ id: "findings", type: "circle", source: "findings",
        paint: { "circle-radius": ["case", ["==", ["get", "criticality"], "critical"], 6, 4],
          "circle-color": ["match", ["get", "finding_type"], "missing", "#b71c1c", "not_assessable", "#9e9e9e", "#ef6c00"],
          "circle-stroke-color": "#ffffff", "circle-stroke-width": 1.5 } });
      const b = new LngLatBounds();
      for (const f of segments.features) for (const c of f.geometry.coordinates) b.extend(c as [number, number]);
      m.fitBounds(b, { padding: 40, duration: 0 });
      m.on("click", "seg-line", (e: MapLayerMouseEvent) => {
        const id = e.features?.[0]?.properties?.segment_id;
        if (typeof id === "string") onSegment(id);
      });
      m.on("mouseenter", "seg-line", () => (m.getCanvas().style.cursor = "pointer"));
      m.on("mouseleave", "seg-line", () => (m.getCanvas().style.cursor = ""));
      setLoaded((n) => n + 1);
    });
    return () => {
      m.remove();
      map.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [segments]);

  useEffect(() => {
    const m = map.current;
    if (!m || !loaded) return;
    m.setPaintProperty("seg-line", "line-color", colourExpression(layer));
  }, [layer, loaded]);
  useEffect(() => {
    const m = map.current;
    if (!m || !loaded) return;
    m.setFilter("seg-selected", ["==", ["get", "segment_id"], segmentId ?? ""]);
  }, [segmentId, loaded]);
  useEffect(() => {
    const m = map.current;
    if (!m || !loaded || !findings) return;
    // the map shows what needs action; "present" and "cannot be checked" stay in the Findings tab and the strip chart
    const shown = showFindings ? findings.filter((f) => !["present_ok", "not_assessable"].includes(f.finding_type)) : [];
    (m.getSource("findings") as GeoJSONSource).setData({
      type: "FeatureCollection",
      features: shown.map((f) => ({ type: "Feature", geometry: { type: "Point", coordinates: [f.lon, f.lat] },
        properties: { finding_id: f.finding_id, finding_type: f.finding_type, criticality: f.criticality ?? "" } })),
    });
  }, [findings, showFindings, loaded]);

  if (segErr) return <ErrorNote error={segErr} />;
  if (!segments) return <Loading what="road segments" />;
  return (
    <div className="map-layout">
      <div className="map-wrap">
        <div ref={box} className="map" aria-label="Map of the corridor coloured by condition" />
        <div className="map-controls">
          <fieldset>
            <legend>Colour the road by</legend>
            {LAYERS.map(([k, name]) => (
              <label key={k}>
                <input type="radio" name="layer" checked={layer === k} onChange={() => setLayer(k)} /> {name}
              </label>
            ))}
            <label>
              <input type="checkbox" checked={showFindings} onChange={(e) => setShowFindings(e.target.checked)} /> Findings needing action
            </label>
          </fieldset>
          <ul className="legend">
            {LEGEND[layer].map(([c, t]) => (
              <li key={t}><span className="swatch" style={{ background: c }} /> {t}</li>
            ))}
          </ul>
          {mapError && <p className="muted small">Basemap unavailable ({mapError}); the road data is still shown.</p>}
        </div>
      </div>
      <SegmentPanel corridor={corridor} segmentId={segmentId} />
    </div>
  );
}
