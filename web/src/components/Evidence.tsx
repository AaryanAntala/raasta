import { useState } from "react";
import { api, label } from "../api";
import { useLoad } from "./Status";

const BOX_COLOURS: Record<string, string> = {
  pothole: "#c62828", alligator_crack: "#6d4c41", longitudinal_crack: "#8d6e63", transverse_crack: "#a1887f",
  traffic_sign: "#1565c0", marking_faded: "#f9a825", crash_barrier: "#00838f", delineator: "#6a1b9a",
};

/** A blurred frame with the detector's boxes drawn over it (toggle to compare). */
export function EvidenceImage({ corridorId, imageId, highlight }: { corridorId: string; imageId: string; highlight?: string[] }) {
  const [dets] = useLoad(() => api.imageDetections(corridorId, imageId), [corridorId, imageId]);
  const [boxes, setBoxes] = useState(true);
  return (
    <figure className="evidence">
      <div className="evidence-frame">
        <img src={api.imageUrl(corridorId, imageId)} alt={`Street-level frame ${imageId} (faces and plates blurred)`} loading="lazy" />
        {dets && boxes && (
          <svg viewBox={`0 0 ${dets.width} ${dets.height}`} preserveAspectRatio="none" aria-hidden="true">
            {dets.boxes.map((b) => {
              const strong = !highlight || highlight.includes(b.class_name);
              return (
                <g key={b.det_id} opacity={strong ? 1 : 0.35}>
                  <rect x={b.x1} y={b.y1} width={b.x2 - b.x1} height={b.y2 - b.y1} fill="none"
                    stroke={BOX_COLOURS[b.class_name] ?? "#212121"} strokeWidth={4} />
                  <text x={b.x1} y={Math.max(b.y1 - 6, 24)} className="box-label" fill={BOX_COLOURS[b.class_name] ?? "#212121"}>
                    {label(b.sign_type ?? b.class_name)} {Math.round(b.score * 100)}%
                  </text>
                </g>
              );
            })}
          </svg>
        )}
      </div>
      <figcaption>
        <label><input type="checkbox" checked={boxes} onChange={(e) => setBoxes(e.target.checked)} /> show detections</label>
        {dets && <span className="muted small"> · captured {dets.captured_at.slice(0, 10)}</span>}
      </figcaption>
    </figure>
  );
}

export function EvidenceStrip({ corridorId, imageIds, highlight }: { corridorId: string; imageIds: string[]; highlight?: string[] }) {
  if (!imageIds.length) return <p className="muted">No evidence frames.</p>;
  return (
    <div className="evidence-strip">
      {imageIds.slice(0, 4).map((id) => <EvidenceImage key={id} corridorId={corridorId} imageId={id} highlight={highlight} />)}
    </div>
  );
}
