import type { FeatureCollection, LineString } from "geojson";

// Types of the API responses (written from src/raasta/db/repo.py and api/app.py) and a small fetch client.
// The UI holds no business logic: every number shown comes from the API.

export type Band = "Good" | "Fair" | "Poor";
export type Decision = "accept" | "reject" | "correct";

export interface Corridor {
  id: string;
  name: string;
  run_id: string;
  length_km: number;
  highway_class: string;
  lanes: number | null;
  carriageway_width_m: number;
  as_of_date: string | null;
  lighting?: "day" | "night";
  geometry?: LineString;
  segments: { total: number; assessable: number; bands: Partial<Record<Band, number>> };
  findings: Record<string, number>;
  imagery: { frames: number; sequences: number; first_capture: string | null; last_capture: string | null; kind?: string };
  attribution: string[];
}

export interface SegmentProps {
  segment_id: string;
  ch_start_m: number;
  ch_end_m: number;
  assessable: boolean;
  coverage_frac: number;
  band: Band | null;
  rating: number | null;
  rating_lo: number | null;
  rating_hi: number | null;
  p_below_2_12m: number | null;
  drainage: Record<string, string>;
}
export type SegmentCollection = FeatureCollection<LineString, SegmentProps>;

export interface ForecastRow {
  horizon_m: number;
  horizon_label: string;
  rating_p10: number;
  rating_p50: number;
  rating_p90: number;
  p_below_2: number;
  p_below_1_1: number;
}

export interface Observation {
  obs_id: string;
  kind: "distress" | "asset";
  class_name: string;
  chainage_m: number;
  side: string;
  extent_m2: number | null;
  n_views: number;
  best_image_id: string;
  sign_type: string | null;
  condition: string | null;
  mean_score: number;
}

export interface SegmentDetail {
  segment_id: string;
  ch_start_m: number;
  ch_end_m: number;
  assessable: boolean;
  coverage_frac: number;
  rating: {
    value: number | null; published: number | null; lo: number | null; hi: number | null; band: Band | null;
    parameters_assessed: number;
    parameters: Record<string, { pct: number; rating: number; weight: number }>;
  };
  quantities_pct: Record<string, { value: number | null; lo: number | null; hi: number | null }>;
  edge_break_m: number | null;
  forecast: ForecastRow[];
  drainage: Record<string, string>;
  observations: Observation[];
  evidence_image_ids: string[];
}

export interface Finding {
  finding_id: string;
  req_id: string | null;
  obs_id: string | null;
  rule_id: string | null;
  asset_type: string | null;
  finding_type: "missing" | "damaged" | "faded" | "obscured" | "present_ok" | "not_assessable" | "distress";
  criticality: "critical" | "major" | "advisory" | null;
  chainage_m: number;
  evidence_image_ids: string[];
  confidence: number | null;
  citation: string | null;
  segment_id: string | null;
  lon: number;
  lat: number;
  requirement?: Record<string, unknown>;
  /** Plain-language account of a pavement-distress finding. */
  detail?: string | null;
}

export interface AtRisk {
  segment_id: string;
  ch_start_m: number;
  rating_now: number | null;
  rating_12m_p50: number;
  rating_12m_p10: number;
  rating_12m_p90: number;
  p_below_2_12m: number;
}

export interface FrontierPoint {
  scenario: string;
  budget_inr: number;
  cost_inr: number;
  benefit_p50: number;
  benefit_lo: number;
  benefit_hi: number;
  n_selected: number;
}

export interface Waiting { mean: number; lo: number; hi: number }
export interface DeferredItem {
  iv_id: string; treatment_code: string; target_id: string; cost_inr: number; benefit_inr: number;
  trigger_month: number | null; delay_cost_3m: number; delay_cost_6m: number; delay_cost_12m: number;
}
export interface PlanTotals {
  cost_inr: number; unspent_inr: number; benefit_inr: number; benefit_lo_inr: number; benefit_hi_inr: number;
  benefit_pav: number; benefit_safety: number; n_selected: number; km_treated: number; assets_fixed: number;
  potholes_patched: number;
}
export interface Plan {
  plan_id?: string;
  scenario?: string;
  budget_inr?: number;
  params: { budget_inr: number; lam_safety: number; outcome: string; shortfall_inr: number; scenario?: string;
            months_to_onset?: number; months_to_end?: number; works_complete_by_month?: number };
  selected_iv_ids: string[];
  totals: PlanTotals;
  deferred: DeferredItem[];
  deferred_cost_of_waiting: Record<"3m" | "6m" | "12m", Waiting>;
}

export interface Work {
  iv_id: string; group_id: string | null; target_type: "segment" | "finding"; target_id: string; treatment_code: string;
  treatment_description: string; qty: number; unit: string; cost_inr: number; benefit_pav_inr: number;
  benefit_safety_inr: number; must_do: boolean; rating_now: number | null; ch_from_m: number; ch_to_m: number;
  side: string | null; rationale: string; trigger_month: number | null;
  delay_cost_3m: number; delay_cost_6m: number; delay_cost_12m: number;
}
export interface Sensitivity { scenario: string; assumption: string; jaccard: number; kendall_tau: number | null; n_selected: number }

export interface Section {
  rank: number; ch_start_m: number; ch_end_m: number; stretches: number; rated: number; mean_rating: number | null;
  poor: number; fair: number; good: number; works: number; works_cost_inr: number;
  surface_critical: number; surface_major: number; surface_advisory: number;
  assets_critical: number; assets_major: number; assets_advisory: number;
}

export interface ResurveyStretch {
  stretch_id: string; ch_start_m: number; ch_end_m: number; length_m: number; reasons: string[];
  coverage_frac: number; n_critical_requirements_blocked: number; last_capture_date: string | null;
  recommended_action: string;
  segment_id: string | null;
}

export interface Monsoon {
  timing: { months_to_onset: number; months_to_end: number; works_complete_by_month: number };
  summary: { assessed_km: number; km_with_blocked_or_missing_drains: number; n_segments_with_blocked_drains: number;
             n_hotspots: number; cost_to_clear_blocked_drains_inr: number; avoided_damage_benefit_inr: number };
  hotspots: { segment_id: string; p_below_2_monsoon_end: number | null; drain_state_left: string; drain_state_right: string }[];
}

export interface ImageDetections {
  image_id: string; width: number; height: number; captured_at: string;
  boxes: { det_id: string; class_name: string; score: number; x1: number; y1: number; x2: number; y2: number; sign_type: string | null }[];
}

export interface AuditEntry {
  seq: number; ts: string; actor: string; action: string; payload: Record<string, unknown>; prev_hash: string; hash: string;
}

export interface FieldAudit {
  corridor: string; reviewer: string; note: string;
  per_class: Record<string, { n: number; tp: number; fp: number; unsure: number; precision: number | null; ci95: [number, number] | null }>;
}

export type ChangeLabel = "worse" | "better" | "no_clear_change" | "not_comparable";
export interface ChangeSegment {
  later_segment: string; later_ch_start_m: number; gap_m: number; band_earlier: string | null; band_later: string | null;
  rating_earlier: number | null; rating_later: number | null; rating_change: ChangeLabel;
  cracking_earlier: number | null; cracking_later: number | null; cracking_change: ChangeLabel;
  potholes_earlier: number | null; potholes_later: number | null; potholes_change: ChangeLabel;
}
export interface AssetChange { finding_id: string; finding_type: string; criticality: string | null; rule_id: string | null; asset_type: string | null; chainage_m: number }
export interface Changes {
  earlier: { id: string; captured: string | null }; later: { id: string; captured: string | null };
  summary: { segments_compared: number; rating_change: Record<string, number>; cracking_change: Record<string, number>;
    potholes_change: Record<string, number>; band_changes: number; warning?: string };
  segments: ChangeSegment[];
  assets: { counts: Record<"persisting" | "new" | "not_seen_again" | "not_resurveyed", number> } & Record<string, unknown>;
  note: string;
}

export interface NightPass {
  night_frames: number; sign_boxes: number; measured: number; contrast_ratio_p10_p25_p50_p75_p90: number[];
  share_saturated_faces: number | null; note: string;
}

export interface RegisterRow {
  obs_id: string; kind: "distress" | "asset"; class_name: string; chainage_m: number; side: "L" | "R" | null;
  lon: number; lat: number; segment_id: string | null; extent_m2: number | null; extent_lo_m2: number | null;
  extent_hi_m2: number | null; n_views: number; confidence: number; image_id: string; sign_type: string | null;
}

export interface AuditBlock { judged: number; unsure: number; right: number; share_right: number | null; ci95: [number, number] | null; counts: Record<string, number> }
export interface FindingsAudit {
  corridor: string; reviewer: string; gap_findings: AuditBlock; present_results: AuditBlock | null;
  by_criticality: Record<string, AuditBlock>; by_rule: Record<string, AuditBlock>; note: string;
}

export interface PlanChoice { budget_inr: number; lambda_safety: number; scenario: "standard" | "pre_monsoon" }

export interface UploadConfig { allowed: boolean; max_video_mb: number; video_types: string[]; track_types: string[] }
export interface UploadStatus {
  id: string; name: string; created: number;
  state: "queued" | "running" | "done" | "failed";
  steps: Record<string, { label: string; fraction: number }>;
  current?: string; error?: string; corridor_id?: string; run_id?: string;
}
export interface UploadForm {
  video: File; track: File; name: string; road_ref: string; hfov_deg: number; offset_s: number; bonnet_frac: number;
}

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, { credentials: "same-origin", ...init });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = (await res.json()) as { detail?: unknown };
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* not JSON */
    }
    throw new ApiError(res.status, detail);
  }
  const type = res.headers.get("content-type") ?? "";
  return (type.includes("json") ? res.json() : res.text()) as Promise<T>;
}

export interface BridgeResult {
  crack_share_pct: number; regions: number; band: string; width: number; height: number; overlay_png_base64: string;
}

const c = (id: string) => `/corridors/${encodeURIComponent(id)}`;
const post = (body: unknown): RequestInit => ({
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
});

export const api = {
  corridors: () => call<Corridor[]>("/corridors"),
  corridor: (id: string) => call<Corridor>(c(id)),
  segments: (id: string) => call<SegmentCollection>(`${c(id)}/segments`),
  segment: (id: string, seg: string) => call<SegmentDetail>(`${c(id)}/segments/${encodeURIComponent(seg)}`),
  findings: (id: string) => call<Finding[]>(`${c(id)}/findings`),
  finding: (id: string, f: string) => call<Finding>(`${c(id)}/findings/${encodeURIComponent(f)}`),
  atRisk: (id: string) => call<AtRisk[]>(`${c(id)}/at-risk?limit=25`),
  frontier: (id: string, scenario: string) => call<FrontierPoint[]>(`${c(id)}/frontier?scenario=${scenario}`),
  plan: (id: string, body: { budget_inr: number; lambda_safety: number; scenario: string; must_do_policy: boolean }) =>
    call<Plan>(`${c(id)}/plan`, post(body)),
  works: (id: string, scenario: string) => call<Work[]>(`${c(id)}/works?scenario=${scenario}`),
  sensitivity: (id: string, scenario: string) => call<Sensitivity[]>(`${c(id)}/sensitivity?scenario=${scenario}`),
  monsoon: (id: string) => call<Monsoon>(`${c(id)}/monsoon`),
  resurvey: (id: string) => call<ResurveyStretch[]>(`${c(id)}/resurvey`),
  sections: (id: string, blockKm = 5) => call<Section[]>(`${c(id)}/sections?block_km=${blockKm}`),
  imageDetections: (id: string, img: string) => call<ImageDetections>(`${c(id)}/images/${encodeURIComponent(img)}/detections`),
  imageUrl: (id: string, img: string) => `${c(id)}/images/${encodeURIComponent(img)}`,
  stripSvg: (id: string, from: number, to: number) => call<string>(`${c(id)}/strip?from_m=${from}&to_m=${to}`),
  exportUrl: (id: string, what: "findings" | "segments" | "register" | "sections") => `${c(id)}/export/${what}.csv`,
  signoff: (id: string, body: PlanChoice & { must_do_policy: boolean; engineer_name: string; designation: string; note?: string }) =>
    call<{ entry: AuditEntry; plan: Plan }>(`${c(id)}/signoff`, post(body)),
  register: (id: string, kind?: "distress" | "asset") =>
    call<RegisterRow[]>(`${c(id)}/register${kind ? `?kind=${kind}` : ""}`),
  changes: (id: string, against: string) => call<Changes>(`${c(id)}/changes?against=${encodeURIComponent(against)}`),
  review: (id: string, body: { item_type: string; item_id: string; decision: Decision; reviewer_name: string; note?: string }) =>
    call<AuditEntry>(`${c(id)}/reviews`, post(body)),
  auditLog: () => call<{ entries: AuditEntry[]; verification?: { valid: boolean; first_bad_seq: number | null; n: number } }>(
    "/audit-log?verify=true"),
  resetDemo: () => call<{ reset: boolean }>("/reset-demo", { method: "POST" }),
  evalSummary: () => call<{ note: string; models: Record<string, { note?: string; runs: Record<string, unknown> }>; field?: Record<string, FieldAudit>; field_human?: Record<string, FieldAudit>; findings_human?: Record<string, FindingsAudit>; night?: Record<string, NightPass> }>("/eval/summary"),
  bridgeConfig: () => call<{ available: boolean; max_mb: number; note: string }>("/bridge/config"),
  bridgeAnalyse: (photo: File) => {
    const form = new FormData();
    form.append("photo", photo);
    return call<BridgeResult>("/bridge/analyse", { method: "POST", body: form });
  },
  uploadConfig: () => call<UploadConfig>("/uploads/config"),
  uploads: () => call<UploadStatus[]>("/uploads"),
  upload: (id: string) => call<UploadStatus>(`/uploads/${encodeURIComponent(id)}`),
  /** Send a video and its track; ``onProgress`` gets the share uploaded (XMLHttpRequest, which reports it). */
  startUpload: (f: UploadForm, onProgress: (share: number) => void) =>
    new Promise<{ id: string; corridor_id: string }>((resolve, reject) => {
      const body = new FormData();
      body.append("video", f.video);
      body.append("track", f.track);
      body.append("name", f.name);
      body.append("road_ref", f.road_ref);
      body.append("hfov_deg", String(f.hfov_deg));
      body.append("offset_s", String(f.offset_s));
      body.append("bonnet_frac", String(f.bonnet_frac));
      const xhr = new XMLHttpRequest();
      xhr.open("POST", "/uploads");
      xhr.withCredentials = true;
      xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
      xhr.onerror = () => reject(new ApiError(0, "the upload was interrupted; check the connection and try again"));
      xhr.onload = () => {
        let doc: { detail?: unknown; id?: string; corridor_id?: string } = {};
        try {
          doc = JSON.parse(xhr.responseText);
        } catch {
          /* not JSON */
        }
        if (xhr.status >= 200 && xhr.status < 300 && doc.id) resolve({ id: doc.id, corridor_id: doc.corridor_id ?? "" });
        else {
          const d = doc.detail;
          const msg = typeof d === "string" ? d
            : Array.isArray(d) ? d.map((x: { loc?: unknown[]; msg?: string }) => `${String(x.loc?.at(-1) ?? "")}: ${x.msg ?? ""}`).join("; ")
            : xhr.statusText || "upload failed";
          reject(new ApiError(xhr.status, msg));
        }
      };
      xhr.send(body);
    }),
};

// ---- formatting (Indian English: lakh and crore) ----------------------------------------------
const inr = new Intl.NumberFormat("en-IN", { maximumFractionDigits: 0 });
export function rupees(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "–";
  if (Math.abs(v) >= 1e7) return `₹${(v / 1e7).toFixed(2)} crore`;
  if (Math.abs(v) >= 1e5) return `₹${(v / 1e5).toFixed(1)} lakh`;
  return `₹${inr.format(v)}`;
}
export const km = (m: number) => `${(m / 1000).toFixed(2)} km`;
export const kmNum = (m: number) => (m / 1000).toFixed(2);
export const pct = (v: number | null | undefined, digits = 0) =>
  v === null || v === undefined ? "–" : `${(v * 100).toFixed(digits)}%`;
/** Finding types that need an engineer's decision: missing or bad assets and pavement distress. */
export const REVIEWABLE = ["missing", "damaged", "faded", "obscured", "distress"];
export const label = (code: string) => code.replace(/_/g, " ").replace(/^./, (s) => s.toUpperCase());
