import { useEffect, useMemo, useRef, useState } from "react";
import DetectionViewer from "../components/DetectionViewer";
import DriveStrip from "../components/DriveStrip";
import { useLoad } from "../components/Status";
import { downloadCsv, live, type TunnelJob, type TunnelPhotoResult, type TunnelVideoResult } from "../features";

const SAMPLE_PHOTOS = ["1421778339831795.jpg", "1715745849729811.jpg", "750568253755362.jpg"];
const SAMPLE_VIDEO = "eidet_drive_sample.mp4";
const MY_JOBS = "raasta.tunnel.jobs";

/** A sample file from /features/samples/tunnel/, as if the visitor had picked it. */
async function sample(name: string, type: string): Promise<File> {
  const res = await fetch(`/features/samples/tunnel/${name}`);
  if (!res.ok) throw new Error(`The sample ${name} is not available (${res.status}).`);
  return new File([await res.blob()], name, { type });
}

function myJobs(): string[] {
  try {
    return JSON.parse(localStorage.getItem(MY_JOBS) ?? "[]") as string[];
  } catch {
    return [];
  }
}

function rememberJob(id: string) {
  try {
    localStorage.setItem(MY_JOBS, JSON.stringify([id, ...myJobs().filter((j) => j !== id)].slice(0, 10)));
  } catch {
    /* private window: the job still runs, it just isn't listed later */
  }
}

const message = (e: unknown) => (e instanceof Error ? e.message : String(e));

/** Upload a tunnel photo or a drive video: lamps found and lamps out, on the visitor's own input. */
export default function TunnelTry() {
  const [config] = useLoad(live.tunnelConfig, []);
  const [mode, setMode] = useState<"photo" | "video">("photo");
  const available = config?.available !== false;
  return (
    <section className="panel" style={{ marginBottom: 16 }} aria-labelledby="try-heading">
      <div className="panel-head">
        <div>
          <h2 id="try-heading">Try it on your own photo or video</h2>
          <p className="muted small">A photo or video taken inside a road tunnel, from a dashcam, a phone or a 360° camera. Uploads are deleted after the analysis; a video's frames are kept for the last 10 analyses only.</p>
        </div>
        <div className="filters" role="group" aria-label="Input">
          <button className={mode === "photo" ? "chip on" : "chip"} aria-pressed={mode === "photo"} onClick={() => setMode("photo")}>Photo</button>
          <button className={mode === "video" ? "chip on" : "chip"} aria-pressed={mode === "video"} onClick={() => setMode("video")}>Video</button>
        </div>
      </div>
      {!available ? (
        <p className="notice warn">The tunnel lamp model is not installed on this server (data/weights/lamps/lamps_rfdetr_s.onnx).</p>
      ) : mode === "photo" ? (
        <PhotoTry maxMb={config?.max_photo_mb ?? 40} />
      ) : (
        <VideoTry maxMb={config?.max_video_mb ?? 1024} />
      )}
    </section>
  );
}

function FovField({ hfov, setHfov }: { hfov: number; setHfov: (v: number) => void }) {
  return (
    <label className="field inline row-field">
      Field of view <input type="number" min={30} max={170} value={hfov} onChange={(e) => setHfov(Number(e.target.value) || 90)} style={{ width: 70 }} />°
      <span className="muted small">used only when the file carries no focal length; phones ≈ 70°, dashcams 100–140°, 360° needs none</span>
    </label>
  );
}

function PhotoTry({ maxMb }: { maxMb: number }) {
  const [file, setFile] = useState<File | null>(null);
  const [hfov, setHfov] = useState(90);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<TunnelPhotoResult | null>(null);
  const [name, setName] = useState("");

  const run = async (f: File | null = file) => {
    if (!f) return;
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      setResult(await live.tunnelPhoto(f, hfov));
      setName(f.name);
    } catch (e) {
      setError(message(e));
    } finally {
      setBusy(false);
    }
  };
  const trySample = async (s: string) => {
    try {
      const f = await sample(s, "image/jpeg");
      setFile(f);
      await run(f);
    } catch (e) {
      setError(message(e));
    }
  };

  return (
    <div>
      <div className="filters">
        <label className="field inline row-field">
          Photo (up to {maxMb} MB) <input type="file" accept="image/*" disabled={busy} onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
        </label>
        <FovField hfov={hfov} setHfov={setHfov} />
        <button className="btn btn-primary" disabled={!file || busy} onClick={() => void run()}>{busy ? "Analysing…" : "Analyse photo"}</button>
      </div>
      <div className="filters" style={{ marginTop: 6 }}>
        <span className="muted small">or try a sample (Mapillary, CC BY-SA):</span>
        {SAMPLE_PHOTOS.map((s, i) => (
          <button key={s} className="chip" disabled={busy} onClick={() => void trySample(s)}>Tunnel photo {i + 1}</button>
        ))}
      </div>
      {busy && <p className="muted" role="status">Finding the lamps (about 10 seconds)…</p>}
      {error && <p className="notice warn" role="alert">{error}</p>}
      {result && (
        <div style={{ marginTop: 12 }}>
          <DetectionViewer src={`data:image/jpeg;base64,${result.image_jpg_base64}`} width={result.width} height={result.height} layers={result.layers}
            caption={`${name}: switch layers on and off above; zoom in to check a lamp.`} />
          <div className="two-col" style={{ marginTop: 12 }}>
            <table className="kv">
              <tbody>
                <tr><th scope="row">Lit lamps found</th><td>{result.lit_lamps}</td></tr>
                <tr><th scope="row">Fittings seen but not lit</th><td className={result.unlit_fittings ? "warn" : undefined}>{result.unlit_fittings} <span className="muted small">(a box with no bright core: check by eye)</span></td></tr>
                <tr><th scope="row">Rows of lamps</th><td>{result.row_found ? result.rows.map((r) => `${r.lamps} lamps`).join(", ") : `none (${result.why_no_row})`}</td></tr>
                <tr><th scope="row">Lamps missing from a row</th><td className={result.missing_lamps ? "warn" : "ok"}>{result.missing_lamps}</td></tr>
                <tr><th scope="row">Camera</th><td>{result.camera === "spherical" ? "360°" : `focal ${result.focal} px (${result.focal_source})`}</td></tr>
              </tbody>
            </table>
            <div>
              <button className="btn btn-secondary btn-sm" onClick={() => downloadCsv(`${name}_lamps.csv`, [
                ...result.layers.lit.map((b) => ({ kind: "lit lamp", x1: b[0], y1: b[1], x2: b[2], y2: b[3], score: b[4] })),
                ...result.layers.unlit.map((b) => ({ kind: "fitting not lit", x1: b[0], y1: b[1], x2: b[2], y2: b[3], score: b[4] })),
                ...result.layers.missing.map((p) => ({ kind: "lamp missing", x1: p[0], y1: p[1], x2: p[0], y2: p[1], score: "" })),
              ], ["kind", "x1", "y1", "x2", "y2", "score"])}>Download the boxes (CSV)</button>
              <p className="muted small">
                Pixel positions in the image as shown ({result.width} × {result.height}). One photo measures only its nearest 4 or 5 lamps
                precisely, so it finds about one lamp out in three. For an audit, use a video: each lamp is then seen in several frames.
              </p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

function eta(job: TunnelJob): string {
  if (!job.started || !job.done || !job.total || job.done >= job.total) return "";
  const per = (Date.now() / 1000 - job.started) / job.done;
  const left = Math.max(0, Math.round((per * (job.total - job.done)) / 60));
  return left < 1 ? "under a minute left" : `about ${left} min left`;
}

function VideoTry({ maxMb }: { maxMb: number }) {
  const [file, setFile] = useState<File | null>(null);
  const [speed, setSpeed] = useState(60);
  const [hfov, setHfov] = useState(90);
  const [jobId, setJobId] = useState<string | null>(null);
  const [job, setJob] = useState<TunnelJob | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [sending, setSending] = useState(false);
  const [recent, setRecent] = useState<TunnelJob[]>([]);
  const timer = useRef<number | null>(null);

  const refreshRecent = async () => {
    const mine = myJobs();
    if (!mine.length) return setRecent([]);
    try {
      setRecent(await live.tunnelJobs(mine));
    } catch {
      /* the list is a convenience */
    }
  };
  useEffect(() => void refreshRecent(), []);

  useEffect(() => {
    if (!jobId) return;
    let stop = false;
    const poll = async () => {
      try {
        const j = await live.tunnelJob(jobId);
        if (stop) return;
        setJob(j);
        if (j.state !== "queued" && j.state !== "running") return void refreshRecent();
      } catch (e) {
        setError(message(e));
        return;
      }
      timer.current = window.setTimeout(poll, 3000);
    };
    void poll();
    return () => {
      stop = true;
      if (timer.current) window.clearTimeout(timer.current);
    };
  }, [jobId]);

  const start = async (f: File | null = file) => {
    if (!f) return;
    setError(null);
    setJob(null);
    setJobId(null);
    setSending(true);
    try {
      const { id } = await live.tunnelVideo(f, speed, hfov);
      rememberJob(id);
      setJobId(id);
      void refreshRecent();
    } catch (e) {
      setError(message(e));
    } finally {
      setSending(false);
    }
  };
  const trySample = async () => {
    try {
      const f = await sample(SAMPLE_VIDEO, "video/mp4");
      setFile(f);
      setSpeed(70);
      await start(f);
    } catch (e) {
      setError(message(e));
    }
  };
  const cancel = async () => {
    if (!jobId) return;
    try {
      setJob(await live.tunnelCancel(jobId));
      void refreshRecent();
    } catch (e) {
      setError(message(e));
    }
  };

  const running = sending || (!!job && (job.state === "queued" || job.state === "running"));
  const pct = job?.total ? Math.min(100, Math.round(((job.done ?? 0) / job.total) * 100)) : 0;
  return (
    <div>
      <div className="filters">
        <label className="field inline row-field">
          Video (up to {maxMb} MB) <input type="file" accept="video/*" disabled={running} onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
        </label>
        <label className="field inline row-field">
          Average speed <input type="number" min={5} max={150} value={speed} onChange={(e) => setSpeed(Number(e.target.value) || 60)} style={{ width: 70 }} /> km/h
          <span className="muted small">GPS is lost in a tunnel, so frames are placed by time at this speed</span>
        </label>
        <FovField hfov={hfov} setHfov={setHfov} />
        <button className="btn btn-primary" disabled={!file || running} onClick={() => void start()}>Start the analysis</button>
        <button className="chip" disabled={running} onClick={() => void trySample()}>or try the sample drive (Eidet tunnel, 40 s)</button>
      </div>
      {sending && <p className="muted" role="status">Uploading…</p>}
      {job && running && (
        <div role="status" style={{ marginTop: 10 }}>
          <div className="progress-track"><span style={{ transform: `scaleX(${pct / 100})` }} /></div>
          <p className="muted small" style={{ display: "flex", gap: 12, alignItems: "center", flexWrap: "wrap" }}>
            <span>{job.step ?? "Queued, waiting for the analysis before it"}{job.total ? `: ${job.done ?? 0} of about ${job.total} frames (${pct}%)` : ""}</span>
            <span>{eta(job)}</span>
            <button className="chip" onClick={() => void cancel()}>Cancel</button>
          </p>
          <p className="muted small">About 2 to 3 seconds per frame on this server. You can leave this page; the result is listed under "Your recent videos".</p>
        </div>
      )}
      {job?.state === "cancelled" && <p className="notice">Cancelled.</p>}
      {(error || job?.state === "failed") && <p className="notice warn" role="alert">{error ?? job?.error}</p>}
      {job?.result && jobId && <VideoResult id={jobId} r={job.result} name={job.name ?? "video"} />}
      {recent.length > 0 && (
        <div style={{ marginTop: 16 }}>
          <h3 className="small">Your recent videos</h3>
          <ul className="list">
            {recent.map((j) => (
              <li key={j.id}>
                <button className="link" disabled={j.id === jobId} onClick={() => { setError(null); setJob(null); setJobId(j.id); }}>
                  {j.name || j.id}
                </button>{" "}
                <span className="muted small">
                  {j.created ? new Date(j.created * 1000).toLocaleString() : ""} · {j.state}{j.state === "running" && j.total ? ` (${j.done ?? 0}/${j.total})` : ""}
                </span>
              </li>
            ))}
          </ul>
        </div>
      )}
      <p className="muted small" style={{ marginTop: 20 }}>
        Positions in metres assume the average speed given; the times are exact. Curved stretches and very wide-angle,
        distorted lenses leave rows unjudged.
      </p>
    </div>
  );
}

function VideoResult({ id, r, name }: { id: string; r: TunnelVideoResult; name: string }) {
  const frames = r.frame_list ?? []; // results from before the frame viewer have none
  const [k, setK] = useState(() => Math.max(0, frames.findIndex((f) => f.missing.length > 0)));
  useEffect(() => setK(Math.max(0, frames.findIndex((f) => f.missing.length > 0))), [id]);
  const byId = useMemo(() => new Map(frames.map((f, i) => [f.id, i])), [frames]);
  const frame = frames[Math.min(k, frames.length - 1)];
  const nearest = (m: number) => frames.reduce((best, f, i) => (Math.abs(f.at_m - m) < Math.abs(frames[best].at_m - m) ? i : best), 0);
  const height = frame ? Math.round((r.frame_width * 9) / 16) : 0;
  const [size, setSize] = useState<{ w: number; h: number } | null>(null);
  useEffect(() => {
    if (!frame) return;
    const img = new Image();
    img.onload = () => setSize({ w: img.naturalWidth, h: img.naturalHeight });
    img.src = live.tunnelFrameUrl(id, frame.file);
  }, [id, frame?.file]);

  return (
    <div style={{ marginTop: 12 }}>
      <table className="kv">
        <tbody>
          <tr><th scope="row">Frames analysed</th><td>{r.frames} ({r.frames_with_a_row} with a row of lamps), {r.seconds} s of video, ≈{r.metres} m</td></tr>
          <tr><th scope="row">Lit lamps placed</th><td>{r.lamps_lit} over {r.measured_m} m judged{r.spacing_m ? `, about ${r.spacing_m} m apart` : ""}</td></tr>
          <tr><th scope="row">Lamps out</th><td className={r.lamps_out.length ? "warn" : "ok"}>{r.lamps_out.length || "none"}</td></tr>
          <tr><th scope="row">Single-frame calls set aside</th><td>{r.single_frame_calls_set_aside}</td></tr>
        </tbody>
      </table>
      {r.notes.map((n) => <p key={n} className="notice">{n}</p>)}
      {r.lamps_out.length > 0 && (
        <div className="filters" style={{ marginTop: 8 }}>
          <span className="muted small">Go to a lamp out:</span>
          {r.lamps_out.map((l) => (
            <button key={l.at_m} className="chip" onClick={() => setK(byId.get(l.frames[0]) ?? nearest(l.at_m))}
              title={`missing in ${l.missing_in} of the ${l.measured_by} frames that measured this spot`}>
              {l.at_s} s (≈{Math.round(l.at_m)} m), {l.missing_in}/{l.measured_by} frames
            </button>
          ))}
        </div>
      )}
      <h3 className="small" style={{ marginTop: 14 }}>Along the drive</h3>
      <DriveStrip lengthM={r.metres} lampsAt={r.lamps_at ?? []} spans={r.measured_spans ?? []} outAt={r.lamps_out.map((l) => l.at_m)}
        suspectsAt={r.suspects.map((s) => s.at_m)} currentAt={frame?.at_m} onPick={frames.length ? (m) => setK(nearest(m)) : undefined} />
      {frame && (
        <div style={{ marginTop: 14 }}>
          <div className="filters">
            <button className="chip" disabled={k === 0} onClick={() => setK(k - 1)} aria-label="Previous frame">◀</button>
            <input type="range" min={0} max={frames.length - 1} value={k} onChange={(e) => setK(Number(e.target.value))} style={{ flex: 1, minWidth: 160 }} aria-label="Frame" />
            <button className="chip" disabled={k === frames.length - 1} onClick={() => setK(k + 1)} aria-label="Next frame">▶</button>
            <span className="muted small num">frame {k + 1} of {frames.length} · {frame.t.toFixed(1)} s · ≈{Math.round(frame.at_m)} m{frame.missing.length ? ` · ${frame.missing.length} missing` : ""}</span>
          </div>
          <DetectionViewer src={live.tunnelFrameUrl(id, frame.file)} width={size?.w ?? r.frame_width} height={size?.h ?? height} layers={frame}
            caption="Every analysed frame, with what was found in it. A lamp is reported out only when several frames agree." />
        </div>
      )}
      <div className="filters" style={{ marginTop: 10 }}>
        <button className="btn btn-secondary btn-sm" onClick={() => downloadCsv(`${name}_lamps_out.csv`, r.lamps_out.map((l) => ({ ...l, frames: l.frames.join(";") })),
          ["at_m", "at_s", "near_frame_s", "missing_in", "measured_by", "frames"])}>Download lamps out (CSV)</button>
        <button className="btn btn-secondary btn-sm" onClick={() => downloadCsv(`${name}_frames.csv`, frames.map((f) => ({ frame: f.id, t_s: f.t, at_m: f.at_m, lit: f.lit.length, not_lit: f.unlit.length, missing: f.missing.length })))}>
          Download per-frame counts (CSV)
        </button>
      </div>
    </div>
  );
}
