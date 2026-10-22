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
