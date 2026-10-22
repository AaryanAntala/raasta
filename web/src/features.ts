// Data of the three feature pages (works verification, bridge monitoring, tunnel lighting). Static files written by
// `demo/export_web.py` from the demo run, served from /features/: no API route is needed.

export type Verdict = "done" | "partly_done" | "not_done" | "already_present" | "not_assessable";

export interface Work {
  work_id: string;
  treatment_code: string;
  description?: string;
  side?: string | null;
  sign_type?: string | null;
  ch_from_m: number | null;
  ch_to_m: number | null;
  claimed_qty: number | null;
  unit?: string | null;
  verdict: Verdict;
  reason: string;
  measured_qty: number | null;
  baseline_qty: number | null;
  coverage: number | null;
  amount_inr?: number | null;
  answer?: Verdict; // simulated works only: the right verdict
}

export interface VerificationData {
  simulated: {
    draws: { seed: number; claims: number; judged: number; right: number; wrong: number; not_assessable: number }[];
    works: Work[];
  };
  nothing_done: Record<Verdict, number>;
  real_pair: { before: string; after: string; by_verdict: Record<Verdict, number>; warnings: string[]; works: Work[] };
}

export interface BridgeEvent {
  record_id: string;
  event: number;
  time: string;
  state: string;
  baseline: boolean;
  score: number;
  unusual: boolean;
  alarm: boolean;
  top_sensors: string | null;
  max_angle_deg?: number | null;
  temperature?: number | null;
  faults?: string | null;
}

export interface BridgeAlarm {
  time: string;
  sensors: string[];
  explanation: string;
  inspect: string;
}

export interface BridgeDataset {
  events: BridgeEvent[];
  threshold: number;
  alarms: BridgeAlarm[];
  sensor_faults: { sensor: string; problem?: string; reason?: string }[];
  sensors_set_aside: Record<string, string>;
  summary: Record<string, unknown>;
}

export interface MonitoringData {
  vanersborg: BridgeDataset;
  route345: BridgeDataset;
}

export interface LampScore {
  lamps: number;
  found: number;
  false_alarms: number;
  recall: number;
  precision: number;
  f1: number;
}

export interface TunnelData {
  lamps: Record<string, LampScore>;
  single_photos: { photos: number; usable: number; gaps_reported: number; on_a_lit_lamp: number };
  drive: {
    photos: number;
    usable: number;
    spacing_m: number;
    lamps_lit: number;
    measured_m: number;
    length_m: number;
    lamps_out: number;
    single_photo_suspects: number;
    lamps_at: number[];
    measured_spans: [number, number][];
    out_at: number[];
    suspects_at: number[];
    switch_off: {
      targets: number;
      found: number;
      others: number;
      lamps: { at_m: number; photos_switched_off_in: number; found: boolean; missing_in: number; measured_by: number }[];
    } | null;
  };
  pictures: { file: string; kind: "lamps" | "drive" }[];
}

export async function loadFeature<T>(name: "verification" | "monitoring" | "tunnel"): Promise<T> {
  const res = await fetch(`/features/${name}.json`);
  if (!res.ok) throw new Error(`The ${name} results are not available (${res.status}). Run demo/run_demo.py and demo/export_web.py.`);
  return (await res.json()) as T;
}

export const VERDICT_LABEL: Record<Verdict, string> = {
  done: "Done",
  partly_done: "Partly done",
  not_done: "Not done",
  already_present: "Already there before",
  not_assessable: "Can't tell from this survey",
};

// ---- live tools: the visitor's own inputs (src/raasta/api/features.py) ----------------------------

async function send<T>(path: string, body?: FormData): Promise<T> {
  const res = await fetch(path, { method: "POST", body, credentials: "same-origin" });
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const j = await res.json();
      if (j?.detail) detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
    } catch {
      /* not JSON */
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

async function get<T>(path: string): Promise<T> {
  const res = await fetch(path, { credentials: "same-origin" });
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
  return (await res.json()) as T;
}

export interface LiveWork extends Work {
  lon?: number;
  lat?: number;
  ref_ch_from_m?: number | null;
  ref_ch_to_m?: number | null;
  evidence_image_ids?: string[] | null;
  baseline_image_ids?: string[] | null;
}

export interface VerifyResult {
  before: string;
  after: string;
  reference: string;
  summary: { works: number; by_verdict: Record<Verdict, number>; direction?: string };
  warnings: string[];
  works: LiveWork[];
  line: [number, number][];
}

export interface MonitorResult {
  rows: number;
  sensors: string[];
  healthy_events: number;
  healthy_from: string;
  threshold: number;
  events: (BridgeEvent & { explanation?: string | null })[];
  alarms: BridgeAlarm[];
  sensor_faults: { sensor: string; reason?: string }[];
  sensors_set_aside: Record<string, string>;
  warnings: string[];
  readings_as_shares: boolean;
  sensor_scores: { sensors: string[]; values: (number | null)[][] };
}

/** What is drawn over a frame, in the frame's pixels: boxes are [x1, y1, x2, y2, score]. */
export interface Layers {
  lit: number[][];
  unlit: number[][];
  rows: [number, number][][];
  missing: [number, number][];
}

export interface TunnelPhotoResult {
  width: number;
  height: number;
  camera: string;
  focal: number | null;
  focal_source: string;
  lit_lamps: number;
  unlit_fittings: number;
  rows: { lamps: number; judged_steps: number; missing: number }[];
  missing_lamps: number;
  row_found: boolean;
  why_no_row: string;
  layers: Layers;
  image_jpg_base64: string;
}

export interface TunnelFrame extends Layers {
  id: string;
  file: string;
  t: number;
  at_m: number;
}

export interface TunnelVideoResult {
  frames: number;
  frames_with_a_row: number;
  seconds: number;
  speed_kmh: number;
  metres: number;
  spacing_m: number | null;
  lamps_lit: number;
  measured_m: number;
  lamps_out: { at_m: number; at_s: number; near_frame_s: number; missing_in: number; measured_by: number; frames: string[] }[];
  suspects: { at_m: number; frames: string[] }[];
  single_frame_calls_set_aside: number;
  notes: string[];
  lamps_at: number[];
  measured_spans: [number, number][];
  frame_list: TunnelFrame[];
  frame_width: number;
  seconds_taken: number;
}

export interface TunnelJob {
  id: string;
  name?: string;
  created?: number;
  speed_kmh?: number;
  state: "queued" | "running" | "done" | "failed" | "cancelled";
  step?: string;
  done?: number;
  total?: number;
  started?: number;
  error?: string;
  result?: TunnelVideoResult | null;
}

export const live = {
  plans: (corridor: string) => get<{ plan_id?: string; budget_inr?: number; params: { budget_inr: number } }[]>(`/corridors/${encodeURIComponent(corridor)}/plans`),
  verify: (f: { before: string; after: string; works: "plan" | "all" | "claims"; plan_id?: string; claims?: File; chainage_offset_m?: number; claims_on_after?: boolean; compare_across_cameras?: boolean }) => {
    const b = new FormData();
    b.append("before", f.before);
    b.append("after", f.after);
    b.append("works", f.works);
    if (f.plan_id) b.append("plan_id", f.plan_id);
    if (f.claims) b.append("claims", f.claims);
    if (f.chainage_offset_m) b.append("chainage_offset_m", String(f.chainage_offset_m));
    if (f.claims_on_after) b.append("claims_on_after", "true");
    if (f.compare_across_cameras) b.append("compare_across_cameras", "true");
    return send<VerifyResult>("/verify", b);
  },
  monitor: (table: File, healthy: { events?: number; rows?: [number, number]; from?: string; to?: string }) => {
    const b = new FormData();
    b.append("table", table);
    if (healthy.rows) b.append("healthy_rows", `${healthy.rows[0]}:${healthy.rows[1]}`);
    if (healthy.from) b.append("healthy_from", healthy.from);
    if (healthy.to) b.append("healthy_to", healthy.to);
    if (healthy.events) b.append("healthy_events", String(healthy.events));
    return send<MonitorResult>("/monitor/analyse", b);
  },
  tunnelConfig: () => get<{ available: boolean; max_photo_mb: number; max_video_mb: number; busy: boolean }>("/tunnel/config"),
  tunnelPhoto: (photo: File, hfov: number) => {
    const b = new FormData();
    b.append("photo", photo);
    b.append("hfov_deg", String(hfov));
    return send<TunnelPhotoResult>("/tunnel/photo", b);
  },
  tunnelVideo: (video: File, speed: number, hfov: number) => {
    const b = new FormData();
    b.append("video", video);
    b.append("speed_kmh", String(speed));
    b.append("hfov_deg", String(hfov));
    return send<{ id: string; state: string }>("/tunnel/video", b);
  },
  tunnelJobs: (ids: string[]) => get<TunnelJob[]>(`/tunnel/jobs?ids=${encodeURIComponent(ids.join(","))}`),
  tunnelJob: (id: string) => get<TunnelJob>(`/tunnel/jobs/${encodeURIComponent(id)}`),
  tunnelCancel: (id: string) => send<TunnelJob>(`/tunnel/jobs/${encodeURIComponent(id)}/cancel`),
  tunnelFrameUrl: (id: string, file: string) => `/tunnel/jobs/${encodeURIComponent(id)}/frames/${encodeURIComponent(file)}`,
};

/** A CSV file the browser saves: header from the first row's keys (or ``columns``). */
export function downloadCsv(name: string, rows: Record<string, unknown>[], columns?: string[]) {
  const cols = columns ?? (rows.length ? Object.keys(rows[0]) : []);
  const cell = (v: unknown) => {
    const s = v == null ? "" : Array.isArray(v) ? v.join(";") : typeof v === "object" ? JSON.stringify(v) : String(v);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  const text = [cols.join(","), ...rows.map((r) => cols.map((c) => cell(r[c])).join(","))].join("\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type: "text/csv" }));
  a.download = name;
  a.click();
  URL.revokeObjectURL(a.href);
}
