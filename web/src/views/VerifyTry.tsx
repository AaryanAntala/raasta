import { useEffect, useMemo, useRef, useState } from "react";
import { LngLatBounds, Map as MlMap, NavigationControl, type GeoJSONSource, type MapLayerMouseEvent, setWorkerUrl } from "maplibre-gl";
import workerUrl from "maplibre-gl/dist/maplibre-gl-worker.mjs?worker&url";
import { api } from "../api";
import { EvidenceStrip } from "../components/Evidence";
import { useLoad } from "../components/Status";
import { downloadCsv, live, VERDICT_LABEL, type LiveWork, type Verdict, type VerifyResult } from "../features";
import { isNarrow, useTheme } from "../ui";

setWorkerUrl(workerUrl);

const VERDICT_CLASS: Record<Verdict, string> = { done: "ok", partly_done: "warn", not_done: "warn", already_present: "muted", not_assessable: "muted" };
const VERDICT_COLOUR: Record<Verdict, string> = { done: "#2E9E6A", partly_done: "#E9A92E", not_done: "#B42318", already_present: "#5B7BD5", not_assessable: "#A3A9B3" };
const VERDICTS = Object.keys(VERDICT_LABEL) as Verdict[];
const label = (code: string) => code.replace(/_/g, " ").toLowerCase().replace(/^\w/, (c) => c.toUpperCase());
const km = (m: number | null | undefined) => (m == null ? "–" : `${(m / 1000).toFixed(2)} km`);
const message = (e: unknown) => (e instanceof Error ? e.message : String(e));

/** The detector classes that show a work in the photos, so its boxes stand out from the rest. */
function classesFor(code: string): string[] | undefined {
  const c = code.toUpperCase();
  if (c.includes("SIGN") || c.includes("CHEVRON")) return ["traffic_sign"];
  if (c.includes("BARRIER")) return ["crash_barrier"];
  if (c.includes("POTHOLE")) return ["pothole"];
  if (c.includes("MARKING")) return ["marking_faded"];
  if (c.includes("DELINEATOR")) return ["delineator"];
  if (/SURF|CRACK|OVERLAY|SEAL|RESURFAC/.test(c)) return ["alligator_crack", "longitudinal_crack", "transverse_crack", "pothole"];
  return undefined;
}

type Decision = "accepted" | "rejected";
const DECISIONS = "raasta.verify.decisions";

function loadDecisions(): Record<string, Decision> {
  try {
    return JSON.parse(localStorage.getItem(DECISIONS) ?? "{}") as Record<string, Decision>;
  } catch {
    return {};
  }
}

/** Verify works between two analysed roads: the planned works of the earlier one, or a contractor's claims CSV. */
export default function VerifyTry() {
  const [corridors] = useLoad(api.corridors, []);
  const [before, setBefore] = useState("");
  const [after, setAfter] = useState("");
  const [works, setWorks] = useState<"all" | "plan" | "claims">("all");
  const [planId, setPlanId] = useState("");
  const [claims, setClaims] = useState<File | null>(null);
  const [offset, setOffset] = useState(0);
  const [onAfter, setOnAfter] = useState(false);
  const [acrossCameras, setAcrossCameras] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<VerifyResult | null>(null);
  const [plans, setPlans] = useState<{ id: string; budget: number }[]>([]);

  useEffect(() => {
    if (corridors?.length && !before) {
      // the earliest survey is "before", the latest "after"
      const byDate = [...corridors].sort((a, b) => (a.imagery.first_capture ?? "").localeCompare(b.imagery.first_capture ?? ""));
      setBefore(byDate[0].id);
      setAfter(byDate[byDate.length - 1].id);
    }
  }, [corridors, before]);
  useEffect(() => {
    if (!before) return;
    live.plans(before).then(
      (ps) => setPlans(ps.filter((p) => p.plan_id).map((p) => ({ id: p.plan_id as string, budget: p.budget_inr ?? p.params.budget_inr }))),
      () => setPlans([]),
    );
  }, [before]);

  const run = async () => {
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      setResult(await live.verify({ before, after, works, plan_id: planId, claims: claims ?? undefined, chainage_offset_m: offset, claims_on_after: onAfter, compare_across_cameras: acrossCameras }));
    } catch (e) {
      setError(message(e));
    } finally {
      setBusy(false);
    }
  };
  const name = (id: string) => corridors?.find((c) => c.id === id)?.name ?? id;
  const option = (c: NonNullable<typeof corridors>[number]) => (
    <option key={c.id} value={c.id}>{c.name}{c.imagery.first_capture ? ` (${c.imagery.first_capture.slice(0, 10)})` : ""}</option>
  );

  return (
    <section className="panel" style={{ marginBottom: 16 }} aria-labelledby="vtry-heading">
      <h2 id="vtry-heading">Try it: verify works between two surveys</h2>
      <p className="muted small">
        Pick the survey from before the works and the re-survey after. Any road analysed in this app can be used, including
        one added from your own dashcam video under "Analyse a new road". Then check the earlier survey's planned works,
        or upload a contractor's bill.
      </p>
      <div className="filters">
        <label className="field inline row-field">Before the works
          <select value={before} onChange={(e) => setBefore(e.target.value)}>{corridors?.map(option)}</select>
        </label>
        <label className="field inline row-field">After the works
          <select value={after} onChange={(e) => setAfter(e.target.value)}>{corridors?.map(option)}</select>
        </label>
      </div>
      <div className="filters" role="radiogroup" aria-label="Works to check" style={{ marginTop: 8 }}>
        <span className="muted small">Works to check:</span>
        {(["all", "plan", "claims"] as const).map((w) => (
          <button key={w} className={w === works ? "chip on" : "chip"} role="radio" aria-checked={w === works} onClick={() => setWorks(w)}>
            {w === "all" ? "Every work the earlier survey called for" : w === "plan" ? "One stored budget plan" : "A contractor's claims (CSV)"}
          </button>
        ))}
      </div>
      {works === "plan" && (
        <label className="field inline row-field" style={{ marginTop: 8 }}>Plan
          <select value={planId} onChange={(e) => setPlanId(e.target.value)}>
            <option value="">choose…</option>
            {plans.map((p) => <option key={p.id} value={p.id}>{p.id} (₹{Math.round(p.budget).toLocaleString("en-IN")})</option>)}
          </select>
          {!plans.length && <span className="muted small">no plan stored for this road yet: make one on its Plan page</span>}
        </label>
      )}
      {works === "claims" && (
        <div style={{ marginTop: 8 }}>
          <div className="filters">
            <label className="field inline row-field">Claims (.csv) <input type="file" accept=".csv,text/csv" onChange={(e) => setClaims(e.target.files?.[0] ?? null)} /></label>
            <a className="btn btn-secondary btn-sm" href="/features/samples/claims_template.csv" download>Download a template</a>
          </div>
          <div className="filters" style={{ marginTop: 6 }}>
            <label className="field inline row-field">Chainage at survey start <input type="number" value={offset} onChange={(e) => setOffset(Number(e.target.value) || 0)} style={{ width: 100 }} /> m
              <span className="muted small">the project chainage where the survey video starts; 0 if the claims count from there</span>
            </label>
            <label className="field inline row-field"><input type="checkbox" checked={onAfter} onChange={(e) => setOnAfter(e.target.checked)} /> chainages are measured on the later survey</label>
          </div>
          <p className="muted small">
            One row per item: <code>work_id</code>, <code>treatment_code</code> (e.g. SIGN_INSTALL, BARRIER_INSTALL, POTHOLE_PATCH,
            MARKING_REPAINT, MICRO_SURF), <code>qty</code>, and a place: <code>ch_from_m</code> (and <code>ch_to_m</code>) or
            <code> lon_from</code>/<code>lat_from</code>. Optional: <code>side</code> (L/R), <code>sign_type</code>, <code>amount_inr</code>.
          </p>
        </div>
      )}
      <div className="filters" style={{ marginTop: 8 }}>
        <label className="field inline row-field">
          <input type="checkbox" checked={acrossCameras} onChange={(e) => setAcrossCameras(e.target.checked)} /> compare cracks and markings across different cameras
          <span className="muted small">off by default: they look different through different cameras</span>
        </label>
        <button className="btn btn-primary" disabled={busy || !before || !after || (works === "plan" && !planId) || (works === "claims" && !claims)} onClick={() => void run()}>
          {busy ? "Checking…" : "Verify the works"}
        </button>
      </div>
      {before && before === after && <p className="muted small">Before and after are the same survey: every work will read as not done or already there.</p>}
      {error && <p className="notice warn" role="alert">{error}</p>}
      {result && <VerifyResults result={result} name={name} />}
    </section>
  );
}

function VerifyResults({ result, name }: { result: VerifyResult; name: (id: string) => string }) {
  const [verdicts, setVerdicts] = useState<Set<Verdict>>(() => new Set(VERDICTS.filter((v) => v !== "not_assessable")));
  const types = useMemo(() => [...new Set(result.works.map((w) => w.treatment_code))].sort(), [result]);
  const [type, setType] = useState("");
  const [open, setOpen] = useState<string | null>(null);
  const [decisions, setDecisions] = useState<Record<string, Decision>>(loadDecisions);
  const key = (w: LiveWork) => `${result.before}|${result.after}|${w.work_id}`;
  const decide = (w: LiveWork, d: Decision | null) => {
    const next = { ...decisions };
    if (d) next[key(w)] = d;
    else delete next[key(w)];
    setDecisions(next);
    try {
      localStorage.setItem(DECISIONS, JSON.stringify(next));
    } catch {
      /* decisions then last for this visit only */
    }
  };
  const shown = useMemo(() => result.works.filter((w) => verdicts.has(w.verdict) && (!type || w.treatment_code === type)), [result, verdicts, type]);
  const v = result.summary.by_verdict;
  const flip = (k: Verdict) => {
    const next = new Set(verdicts);
    if (next.has(k)) next.delete(k);
    else next.add(k);
    setVerdicts(next);
  };
  const selected = result.works.find((w) => w.work_id === open) ?? null;

  return (
    <div style={{ marginTop: 12 }}>
      <p>
        <strong>{name(result.before)} → {name(result.after)}:</strong> {result.summary.works} works checked.
      </p>
      {result.warnings.map((w) => <p key={w} className="notice warn">{w}</p>)}
      <div className="filters" role="group" aria-label="Show verdicts">
        {VERDICTS.map((k) => (
          <button key={k} className={verdicts.has(k) ? "chip on" : "chip"} aria-pressed={verdicts.has(k)} onClick={() => flip(k)}>
            <span className="swatch" style={{ background: VERDICT_COLOUR[k], display: "inline-block", width: 10, height: 10, borderRadius: 5, marginRight: 6 }} aria-hidden="true" />
            {VERDICT_LABEL[k]} ({v[k] ?? 0})
          </button>
        ))}
        <label className="field inline row-field">Type
          <select value={type} onChange={(e) => setType(e.target.value)}>
            <option value="">all types</option>
            {types.map((t) => <option key={t} value={t}>{label(t)}</option>)}
          </select>
        </label>
        <button className="btn btn-secondary btn-sm" style={{ marginLeft: "auto" }} onClick={() => downloadCsv(`verification_${result.before}_${result.after}.csv`,
          result.works.map((w) => ({ ...w, your_decision: decisions[key(w)] ?? "" })),
          ["work_id", "treatment_code", "description", "side", "sign_type", "ch_from_m", "ch_to_m", "claimed_qty", "unit", "measured_qty", "baseline_qty",
            "coverage", "amount_inr", "verdict", "reason", "lon", "lat", "your_decision"])}>
          Download all works (CSV)
        </button>
      </div>
      <VerdictMap result={result} shown={shown} selected={open} onSelect={setOpen} />
      {selected && (
        <WorkDetail work={selected} result={result} decision={decisions[key(selected)]} onDecide={(d) => decide(selected, d)} onClose={() => setOpen(null)} />
      )}
      <div className="table-scroll" style={{ marginTop: 12 }}>
        <table className="data">
          <caption className="sr-only">Works and verdicts; choose a work to see its photos</caption>
          <thead><tr><th scope="col">Work</th><th scope="col">Place</th><th scope="col">Verdict</th><th scope="col">Why</th><th scope="col">Your decision</th></tr></thead>
          <tbody>
            {shown.map((w) => (
              <tr key={w.work_id} className={w.work_id === open ? "on" : undefined} style={{ cursor: "pointer", background: w.work_id === open ? "var(--sel)" : undefined }}
                onClick={() => setOpen(w.work_id === open ? null : w.work_id)}>
                <th scope="row"><button className="link" aria-expanded={w.work_id === open}>{label(w.treatment_code)}</button></th>
                <td className="num">{km(w.ch_from_m)}{w.side ? ` ${w.side}` : ""}</td>
                <td className={VERDICT_CLASS[w.verdict]}>{VERDICT_LABEL[w.verdict]}</td>
                <td className="small">{w.reason}</td>
                <td className="small">{decisions[key(w)] ?? "–"}</td>
              </tr>
            ))}
            {!shown.length && <tr><td colSpan={5} className="muted">No works match these filters.</td></tr>}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function WorkDetail({ work, result, decision, onDecide, onClose }: {
  work: LiveWork; result: VerifyResult; decision?: Decision; onDecide: (d: Decision | null) => void; onClose: () => void;
}) {
  const highlight = classesFor(work.treatment_code);
  const qty = (q: number | null | undefined) => (q == null ? "–" : `${Math.round(q * 10) / 10}${work.unit ? ` ${work.unit}` : ""}`);
  return (
    <div className="panel" style={{ marginTop: 12, background: "var(--sunk)" }} aria-live="polite">
      <div className="panel-head">
        <div>
          <h3 style={{ margin: 0 }}>{label(work.treatment_code)}{work.sign_type ? `: ${label(work.sign_type)}` : ""} <span className={VERDICT_CLASS[work.verdict]}>· {VERDICT_LABEL[work.verdict]}</span></h3>
          <p className="muted small" style={{ margin: "4px 0 0" }}>
            {work.work_id} · {km(work.ch_from_m)}{work.ch_to_m != null && work.ch_to_m !== work.ch_from_m ? ` to ${km(work.ch_to_m)}` : ""}{work.side ? `, side ${work.side}` : ""} ·
            claimed {qty(work.claimed_qty)}, before {qty(work.baseline_qty)}, after {qty(work.measured_qty)}
          </p>
        </div>
        <div className="filters">
          <button className={decision === "accepted" ? "chip on" : "chip"} aria-pressed={decision === "accepted"} onClick={() => onDecide(decision === "accepted" ? null : "accepted")}>✓ Accept</button>
          <button className={decision === "rejected" ? "chip on" : "chip"} aria-pressed={decision === "rejected"} onClick={() => onDecide(decision === "rejected" ? null : "rejected")}>✕ Reject</button>
          <button className="btn btn-ghost btn-sm" onClick={onClose}>Close</button>
        </div>
      </div>
      <p className="small">{work.reason}</p>
      <div className="two-col">
        <div>
          <h4 className="small">Before ({result.before})</h4>
          <EvidenceStrip corridorId={result.before} imageIds={(work.baseline_image_ids ?? []).slice(0, 2)} highlight={highlight} />
        </div>
        <div>
          <h4 className="small">After ({result.after})</h4>
          <EvidenceStrip corridorId={result.after} imageIds={(work.evidence_image_ids ?? []).slice(0, 2)} highlight={highlight} />
        </div>
      </div>
      <p className="muted small">The boxes for this kind of work are drawn bold; other detections are faded. Your decisions stay in this browser and are added to the CSV.</p>
    </div>
  );
}

/** The road of the reference survey with each work as a dot coloured by its verdict; click a dot to open the work. */
function VerdictMap({ result, shown, selected, onSelect }: { result: VerifyResult; shown: LiveWork[]; selected: string | null; onSelect: (id: string) => void }) {
  const box = useRef<HTMLDivElement>(null);
  const map = useRef<MlMap | null>(null);
  const [ready, setReady] = useState(0);
  const [mapError, setMapError] = useState<string | null>(null);
  const [dark] = useTheme();
  const pick = useRef(onSelect);
  pick.current = onSelect;

  const points = useMemo(() => ({
    type: "FeatureCollection" as const,
    features: shown.filter((w) => w.lon != null && w.lat != null).map((w) => ({
      type: "Feature" as const,
      geometry: { type: "Point" as const, coordinates: [w.lon as number, w.lat as number] },
      properties: { id: w.work_id, colour: VERDICT_COLOUR[w.verdict], name: `${label(w.treatment_code)}: ${VERDICT_LABEL[w.verdict]}` },
    })),
  }), [shown]);

  useEffect(() => {
    if (!box.current || result.line.length < 2) return;
    const m = new MlMap({ container: box.current, style: dark ? "https://tiles.openfreemap.org/styles/dark" : "https://tiles.openfreemap.org/styles/positron",
      attributionControl: { compact: true }, cooperativeGestures: isNarrow() });
    map.current = m;
    m.addControl(new NavigationControl({ showCompass: false }), "top-right");
    m.on("error", (e) => setMapError(e.error?.message ?? "map error"));
    m.on("load", () => {
      m.addSource("road", { type: "geojson", data: { type: "Feature", properties: {}, geometry: { type: "LineString", coordinates: result.line } } });
      m.addLayer({ id: "road", type: "line", source: "road", paint: { "line-width": 4, "line-color": dark ? "#5c6370" : "#9aa1ab" } });
      m.addSource("works", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
      m.addLayer({ id: "works", type: "circle", source: "works", paint: {
        "circle-radius": ["case", ["==", ["get", "id"], ""], 10, 6], "circle-color": ["get", "colour"],
        "circle-stroke-color": dark ? "#171A1F" : "#FFFFFF", "circle-stroke-width": 2 } });
      const b = new LngLatBounds();
      for (const c of result.line) b.extend(c);
      m.fitBounds(b, { padding: 30, duration: 0 });
      m.on("click", "works", (e: MapLayerMouseEvent) => {
        const id = e.features?.[0]?.properties?.id;
        if (typeof id === "string") pick.current(id);
      });
      m.on("mouseenter", "works", () => (m.getCanvas().style.cursor = "pointer"));
      m.on("mouseleave", "works", () => (m.getCanvas().style.cursor = ""));
      setReady((n) => n + 1);
    });
    return () => {
      m.remove();
      map.current = null;
      setReady(0);
    };
  }, [result, dark]);

  useEffect(() => {
    const m = map.current;
    if (!m || !ready) return;
    (m.getSource("works") as GeoJSONSource | undefined)?.setData(points);
    m.setPaintProperty("works", "circle-radius", ["case", ["==", ["get", "id"], selected ?? ""], 10, 6]);
    const w = shown.find((x) => x.work_id === selected);
    if (w?.lon != null && w.lat != null) m.easeTo({ center: [w.lon, w.lat], duration: 400 });
  }, [points, selected, ready, shown]);

  if (result.line.length < 2) return null;
  return (
    <div style={{ marginTop: 10 }}>
      <div ref={box} style={{ height: 300, borderRadius: 8, overflow: "hidden", border: "1px solid var(--line)" }} role="region" aria-label="Map of the works, coloured by verdict" />
      <p className="muted small" style={{ margin: "4px 0 0" }}>{mapError ? `The base map could not load (${mapError}); the dots are still placed.` : "Each dot is a work, coloured as the filter chips above. Click one to see its photos."}</p>
    </div>
  );
}
