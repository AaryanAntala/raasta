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
import type { Finding, SegmentCollection } from "../api";
import { isNarrow, useTheme } from "../ui";

setWorkerUrl(workerUrl);

const STYLE = { light: "https://tiles.openfreemap.org/styles/positron", dark: "https://tiles.openfreemap.org/styles/dark" };
export type Layer = "rating" | "risk" | "drainage" | "coverage";
export const LAYERS: [Layer, string][] = [
  ["rating", "Condition"],
  ["risk", "Repair risk"],
  ["drainage", "Drainage"],
  ["coverage", "Photos"],
];

const GOOD = "#2E9E6A", FAIR = "#E9A92E", POOR = "#B42318", NONE = "#A3A9B3";

function colourExpression(layer: Layer): ExpressionSpecification {
  switch (layer) {
    case "rating":
      return ["match", ["coalesce", ["get", "band"], "none"], "Good", GOOD, "Fair", FAIR, "Poor", POOR, NONE];
    case "risk":
      return ["case", ["==", ["get", "p_below_2_12m"], null], NONE,
        ["interpolate", ["linear"], ["get", "p_below_2_12m"], 0, "#9CC9AE", 0.5, "#E9A92E", 1, "#B42318"]];
    case "drainage":
      return ["case",
        ["any", ["==", ["get", "L", ["get", "drainage"]], "drain_blocked"], ["==", ["get", "R", ["get", "drainage"]], "drain_blocked"]], POOR,
        ["any", ["==", ["get", "L", ["get", "drainage"]], "no_drain_visible"], ["==", ["get", "R", ["get", "drainage"]], "no_drain_visible"]], FAIR,
        ["any", ["==", ["get", "L", ["get", "drainage"]], "drain_clear"], ["==", ["get", "R", ["get", "drainage"]], "drain_clear"]], GOOD,
        NONE];
    case "coverage":
      return ["interpolate", ["linear"], ["get", "coverage_frac"], 0, "#E4E6EA", 0.6, "#9DB4EE", 1, "#2B4ACB"];
  }
}

/** The corridor map: road segments coloured by the chosen layer; findings to review as points. */
export default function MapView({ segments, findings, layer, showFindings, segmentId, onSegment }: {
  segments: SegmentCollection;
  findings: Finding[] | null;
  layer: Layer;
  showFindings: boolean;
  segmentId: string | null;
  onSegment: (id: string) => void;
}) {
  const box = useRef<HTMLDivElement>(null);
  const map = useRef<MlMap | null>(null);
  const [mapError, setMapError] = useState<string | null>(null);
  const [loaded, setLoaded] = useState(0);
  const [dark] = useTheme();
  const onSegmentRef = useRef(onSegment);
  onSegmentRef.current = onSegment;

  useEffect(() => {
    if (!box.current) return;
    // On a phone, one finger scrolls the page and two fingers move the map, so the map never traps the scroll.
    const m = new MlMap({ container: box.current, style: dark ? STYLE.dark : STYLE.light, attributionControl: { compact: true },
      cooperativeGestures: isNarrow() });
    map.current = m;
    m.addControl(new NavigationControl({ showCompass: false }), "top-right");
    m.on("error", (e: ErrorEvent) => setMapError(e.error?.message ?? "map error"));
    m.on("load", () => {
      m.addSource("segments", { type: "geojson", data: segments });
      m.addLayer({ id: "seg-line", type: "line", source: "segments",
        paint: { "line-width": ["interpolate", ["linear"], ["zoom"], 10, 5, 15, 11], "line-color": colourExpression("rating") },
        layout: { "line-cap": "butt" } });
      m.addLayer({ id: "seg-blind", type: "line", source: "segments", filter: ["==", ["get", "assessable"], false],
        paint: { "line-width": ["interpolate", ["linear"], ["zoom"], 10, 5, 15, 11], "line-color": dark ? "#171A1F" : "#FFFFFF", "line-dasharray": [0.6, 0.9] } });
      m.addLayer({ id: "seg-selected", type: "line", source: "segments", filter: ["==", ["get", "segment_id"], ""],
        paint: { "line-width": ["interpolate", ["linear"], ["zoom"], 10, 12, 15, 20], "line-color": dark ? "#FFFFFF" : "#0E1013", "line-opacity": 0.9 } }, "seg-line");
      m.addSource("findings", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
      m.addLayer({ id: "findings", type: "circle", source: "findings",
        paint: { "circle-radius": ["case", ["==", ["get", "criticality"], "critical"], 7, 5],
          "circle-color": ["match", ["get", "criticality"], "critical", POOR, "major", "#B54708", "#475467"],
          "circle-stroke-color": dark ? "#171A1F" : "#FFFFFF", "circle-stroke-width": 2 } });
      const b = new LngLatBounds();
      for (const f of segments.features) for (const c of f.geometry.coordinates) b.extend(c as [number, number]);
      m.fitBounds(b, { padding: 36, duration: 0 });
      m.on("click", "seg-line", (e: MapLayerMouseEvent) => {
        const id = e.features?.[0]?.properties?.segment_id;
        if (typeof id === "string") onSegmentRef.current(id);
      });
      m.on("mouseenter", "seg-line", () => (m.getCanvas().style.cursor = "pointer"));
      m.on("mouseleave", "seg-line", () => (m.getCanvas().style.cursor = ""));
      setLoaded((n) => n + 1);
    });
    // a theme switch rebuilds the map with the matching basemap; re-apply the current layer and selection
    setLoaded(0);
    return () => {
      m.remove();
      map.current = null;
    };
    // the map is built once per corridor and theme; layer and selection changes are applied below
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [segments, dark]);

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
    // only findings that need a decision are drawn; the rest stay in the review and strip views
    const shown = showFindings ? findings.filter((f) => ["missing", "damaged", "faded", "obscured"].includes(f.finding_type)) : [];
    (m.getSource("findings") as GeoJSONSource).setData({
      type: "FeatureCollection",
      features: shown.map((f) => ({ type: "Feature", geometry: { type: "Point", coordinates: [f.lon, f.lat] },
        properties: { finding_id: f.finding_id, criticality: f.criticality ?? "" } })),
    });
  }, [findings, showFindings, loaded]);

  return (
    <div className="map-wrap">
      <div ref={box} className="map" role="region" aria-label="Map of the corridor coloured by the chosen layer" />
      {mapError && <p className="map-note small">Basemap unavailable ({mapError}); the road data is still shown.</p>}
    </div>
  );
}
