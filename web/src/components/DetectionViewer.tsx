import { useState } from "react";
import type { Layers } from "../features";

const COLOUR = { lit: "#00c853", unlit: "#ff9100", row: "#00b8d4", missing: "#ff1744" };
type Key = "lit" | "unlit" | "rows" | "missing";

/** A tunnel photo or video frame with what Raasta found drawn over it. Each layer can be switched off, and the view
 *  zoomed (scroll to move around). Coordinates of ``layers`` are in the image's own pixels (``width`` x ``height``). */
export default function DetectionViewer({ src, width, height, layers, caption }: { src: string; width: number; height: number; layers: Layers; caption?: string }) {
  const [on, setOn] = useState<Record<Key, boolean>>({ lit: true, unlit: true, rows: true, missing: true });
  const [zoom, setZoom] = useState(1);
  const s = width / 1024; // stroke and marker sizes follow the image size
  const toggle = (k: Key, label: string, colour: string, n: number) => (
    <label key={k} className="field inline row-field" style={{ marginRight: 12 }}>
      <input type="checkbox" checked={on[k]} onChange={(e) => setOn({ ...on, [k]: e.target.checked })} />
      <span style={{ display: "inline-block", width: 12, height: 12, border: `3px solid ${colour}`, borderRadius: 3 }} aria-hidden="true" />
      {label} ({n})
    </label>
  );
  return (
    <figure style={{ margin: 0 }}>
      <div className="filters" style={{ marginBottom: 6 }}>
        {toggle("lit", "lit lamps", COLOUR.lit, layers.lit.length)}
        {toggle("unlit", "fittings not lit (check)", COLOUR.unlit, layers.unlit.length)}
        {toggle("rows", "row of lamps, near to far", COLOUR.row, layers.rows.reduce((n, r) => n + r.length, 0))}
        {toggle("missing", "lamp missing from the row", COLOUR.missing, layers.missing.length)}
        <label className="field inline row-field" style={{ marginLeft: "auto" }}>
          zoom <input type="range" min={1} max={4} step={0.5} value={zoom} onChange={(e) => setZoom(Number(e.target.value))} style={{ width: 110 }} /> {zoom}×
        </label>
      </div>
      <div style={{ overflow: "auto", maxHeight: zoom > 1 ? 640 : undefined, borderRadius: 8, background: "#0e1013" }}>
        <div style={{ position: "relative", width: `${zoom * 100}%` }}>
          <img src={src} alt={caption ?? "Tunnel image with lamps found"} style={{ width: "100%", display: "block" }} />
          <svg viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" style={{ position: "absolute", inset: 0, width: "100%", height: "100%" }} aria-hidden="true">
            {on.lit && layers.lit.map((b, i) => <rect key={`l${i}`} x={b[0]} y={b[1]} width={b[2] - b[0]} height={b[3] - b[1]} fill="none" stroke={COLOUR.lit} strokeWidth={3 * s} />)}
            {on.unlit && layers.unlit.map((b, i) => <rect key={`u${i}`} x={b[0]} y={b[1]} width={b[2] - b[0]} height={b[3] - b[1]} fill="none" stroke={COLOUR.unlit} strokeWidth={3 * s} strokeDasharray={`${8 * s} ${5 * s}`} />)}
            {on.rows && layers.rows.map((row, r) => (
              <g key={`r${r}`}>
                <polyline points={row.map((p) => p.join(",")).join(" ")} fill="none" stroke={COLOUR.row} strokeWidth={1.5 * s} strokeOpacity={0.6} />
                {row.map((p, j) => (
                  <g key={j}>
                    <circle cx={p[0]} cy={p[1]} r={9 * s} fill="none" stroke={COLOUR.row} strokeWidth={2.5 * s} />
                    {j < 12 && <text x={p[0] + 11 * s} y={p[1] - 7 * s} fill={COLOUR.row} fontSize={16 * s} fontWeight={700}>{j + 1}</text>}
                  </g>
                ))}
              </g>
            ))}
            {on.missing && layers.missing.map((p, i) => (
              <g key={`m${i}`} stroke={COLOUR.missing} strokeWidth={5 * s}>
                <line x1={p[0] - 14 * s} y1={p[1] - 14 * s} x2={p[0] + 14 * s} y2={p[1] + 14 * s} />
                <line x1={p[0] - 14 * s} y1={p[1] + 14 * s} x2={p[0] + 14 * s} y2={p[1] - 14 * s} />
              </g>
            ))}
          </svg>
        </div>
      </div>
      {caption && <figcaption className="muted small">{caption}</figcaption>}
    </figure>
  );
}
