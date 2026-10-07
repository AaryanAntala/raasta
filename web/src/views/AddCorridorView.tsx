import { useEffect, useState, type FormEvent } from "react";
import { api, type UploadStatus } from "../api";
import { ErrorNote, Loading, useLoad } from "../components/Status";

const ORDER = ["frames", "road", "ingest", "vehicles", "privacy", "detect A", "detect B", "detect surface",
  "detect delineator", "detect barrier", "signs", "analysis"];

/** Add a corridor from a dashcam video and its GPS track; the server cuts frames and runs the whole analysis. */
export default function AddCorridorView({ onAdded }: { onAdded: (corridorId: string) => void }) {
  const [config, cfgErr] = useLoad(api.uploadConfig, []);
  const [video, setVideo] = useState<File | null>(null);
  const [track, setTrack] = useState<File | null>(null);
  const [name, setName] = useState("");
  const [roadRef, setRoadRef] = useState("");
  const [hfov, setHfov] = useState(90);
  const [offset, setOffset] = useState(0);
  const [bonnet, setBonnet] = useState(0);
  const [sent, setSent] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [jobId, setJobId] = useState<string | null>(null);
  const [job, setJob] = useState<UploadStatus | null>(null);
  const [recent] = useLoad(api.uploads, [jobId, job?.state]);

  useEffect(() => {
    if (!jobId) return;
    let live = true;
    const poll = async () => {
      try {
        const s = await api.upload(jobId);
        if (!live) return;
        setJob(s);
        if (s.state === "queued" || s.state === "running") setTimeout(poll, 2000);
      } catch (e) {
        if (live) setError(e instanceof Error ? e.message : String(e));
      }
    };
    void poll();
    return () => {
      live = false;
    };
  }, [jobId]);

  if (cfgErr) return <ErrorNote error={cfgErr} />;
  if (!config) return <Loading what="upload settings" />;

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    if (!video || !track) {
      setError("Choose both the video and its GPS track.");
      return;
    }
    if (video.size > config.max_video_mb * 1024 * 1024) {
      setError(`The video is larger than ${config.max_video_mb} MB. Split it into shorter drives.`);
      return;
    }
    setSent(0);
    try {
      const r = await api.startUpload(
        { video, track, name: name.trim(), road_ref: roadRef.trim(), hfov_deg: hfov, offset_s: offset, bonnet_frac: bonnet / 100 },
        setSent,
      );
      setJobId(r.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setSent(null);
    }
  };

  const busy = sent !== null && (!job || job.state === "queued" || job.state === "running");
  const steps = job ? Object.entries(job.steps).sort((a, b) => ORDER.indexOf(a[0]) - ORDER.indexOf(b[0])) : [];

  return (
    <div className="page add-page">
      <header className="page-head">
        <div>
          <h1>Add a corridor from a video</h1>
          <p className="muted">
            Upload a forward-facing dashcam video and the GPS track recorded with it. Raasta cuts a frame every few metres,
            finds the road in OpenStreetMap and runs the same analysis as for the NH-48 demo corridor.
          </p>
        </div>
      </header>

      {!config.allowed && (
        <p className="notice warn">
          Uploads are switched off on this server, because an open demo cannot accept large files from anyone. They are on
          by default when you run Raasta yourself; to turn them on here set <code>RAASTA_ALLOW_UPLOADS=1</code>, or run{" "}
          <code>raasta video add --video drive.mp4 --track drive.gpx --name "Road name"</code>.
        </p>
      )}

      <div className="split-wide">
        <form className="panel upload-form" onSubmit={submit} aria-label="Upload a video">
          <label className="field">
            <span>Corridor name</span>
            <input type="text" required minLength={3} maxLength={80} value={name} disabled={busy || !config.allowed}
              onChange={(e) => setName(e.target.value)} placeholder="e.g. SH-12 Hajipur to Muzaffarpur" />
          </label>
          <label className="field">
            <span>Dashcam video ({config.video_types.join(", ")}; up to {config.max_video_mb.toLocaleString("en-IN")} MB)</span>
            <input type="file" accept={config.video_types.join(",")} required disabled={busy || !config.allowed}
              onChange={(e) => setVideo(e.target.files?.[0] ?? null)} />
          </label>
          <label className="field">
            <span>GPS track recorded with it (GPX, or CSV with time, lat, lon)</span>
            <input type="file" accept={config.track_types.join(",")} required disabled={busy || !config.allowed}
              onChange={(e) => setTrack(e.target.files?.[0] ?? null)} />
          </label>
          <label className="field">
            <span>Road reference (optional; found from the track when left blank)</span>
            <input type="text" maxLength={40} value={roadRef} disabled={busy || !config.allowed}
              onChange={(e) => setRoadRef(e.target.value)} placeholder="e.g. NH 48" />
          </label>
          <label className="field">
            <span>Camera's horizontal field of view: <span className="num">{hfov}°</span></span>
            <input type="range" min={60} max={150} step={1} value={hfov} disabled={busy || !config.allowed}
              onChange={(e) => setHfov(Number(e.target.value))} />
            <span className="muted small">GoPro in linear mode is about 87°; most dashcams are 100° to 140°. Fisheye lenses are not supported.</span>
          </label>
          <details>
            <summary>Advanced: clock and bonnet</summary>
            <label className="field">
              <span>Seconds to add to the video's clock to match the GPS clock</span>
              <input type="number" step={0.1} value={offset} disabled={busy || !config.allowed}
                onChange={(e) => setOffset(Number(e.target.value))} />
            </label>
            <label className="field">
              <span>Bottom of the frame showing the car's own bonnet: <span className="num">{bonnet}%</span></span>
              <input type="range" min={0} max={40} step={1} value={bonnet} disabled={busy || !config.allowed}
                onChange={(e) => setBonnet(Number(e.target.value))} />
              <span className="muted small">Anything found in that strip is ignored (reflections, the car itself).</span>
            </label>
          </details>
          {error && <p className="error small" role="alert">{error}</p>}
          <button className="btn btn-primary" type="submit" disabled={busy || !config.allowed}>
            {sent === null ? "Upload and analyse" : busy ? "Working…" : "Upload another"}
          </button>
        </form>

        <section className="panel" aria-label="Progress" aria-live="polite">
          <div className="panel-head"><h2>Progress</h2></div>
          {sent === null ? (
            <div className="muted small">
              <p><strong>What you need.</strong> A video from a camera facing forward through the windscreen, and the GPS
                track of the same drive with a time on every point. The video's own recording time is matched to the
                track; if the two clocks differ, set the offset under Advanced.</p>
              <p><strong>Privacy.</strong> Every person and vehicle in the frames is blurred before anything is stored for
                viewing. The video and the track are deleted once the frames are cut.</p>
              <p><strong>Time.</strong> On a laptop the analysis takes about 6 minutes per kilometre of road.</p>
            </div>
          ) : (
            <>
              <Bar label="Upload" fraction={sent} />
              {steps.map(([k, s]) => <Bar key={k} label={s.label} fraction={s.fraction} />)}
              {job?.state === "queued" && <p className="muted small">Waiting for the analysis to start…</p>}
              {job?.state === "failed" && <p className="error" role="alert">The analysis stopped: {job.error}</p>}
              {job?.state === "done" && job.corridor_id && (
                <div className="done">
                  <p>The corridor is ready.</p>
                  <button className="btn btn-primary" onClick={() => onAdded(job.corridor_id!)}>Open the corridor</button>
                </div>
              )}
            </>
          )}
        </section>
      </div>

      {recent && recent.length > 0 && (
        <section className="panel" aria-label="Earlier uploads">
          <div className="panel-head"><h2>Earlier uploads</h2></div>
          <div className="table-scroll">
            <table className="data">
              <thead><tr><th>Name</th><th>Started</th><th>State</th><th /></tr></thead>
              <tbody>
                {recent.map((u) => (
                  <tr key={u.id}>
                    <td>{u.name}</td>
                    <td className="num">{new Date(u.created * 1000).toLocaleString("en-IN")}</td>
                    <td>{u.state === "failed" ? <span className="error">failed: {u.error}</span> : u.state}</td>
                    <td>{u.state === "done" && u.corridor_id && <button className="btn btn-secondary btn-sm" onClick={() => onAdded(u.corridor_id!)}>Open</button>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}

function Bar({ label, fraction }: { label: string; fraction: number }) {
  const pct = Math.round(fraction * 100);
  return (
    <div className="step-bar">
      <div className="step-bar-text"><span>{label}</span><span className="num muted">{pct}%</span></div>
      <div className="progress-track"><span style={{ transform: `scaleX(${fraction})` }} /></div>
    </div>
  );
}
