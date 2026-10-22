import { useState } from "react";
import { api, type BridgeResult } from "../api";
import { ErrorNote, useLoad } from "../components/Status";

const EXAMPLES = [0, 44, 110, 132].map((n) => ({ name: `Example ${n}`, url: `/bridge-samples/example-${n}.jpg` }));

/** Bridge and tunnel triage demo: one photo in, visible cracking marked. A surrogate model, not an inspection. */
export default function BridgeView() {
  const [config, cfgErr] = useLoad(api.bridgeConfig, []);
  const [original, setOriginal] = useState<string | null>(null);
  const [result, setResult] = useState<BridgeResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const run = async (file: File, preview: string) => {
    setBusy(true);
    setError(null);
    setResult(null);
    setOriginal(preview);
    try {
      setResult(await api.bridgeAnalyse(file));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };
  const pick = (file: File | undefined) => file && void run(file, URL.createObjectURL(file));
  const example = async (url: string) => {
    const blob = await (await fetch(url)).blob();
    void run(new File([blob], url.split("/").pop() ?? "example.jpg", { type: blob.type }), url);
  };

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>Bridge & tunnel crack triage</h1>
          <p className="muted">
            Upload a photo of a bridge deck, pier, girder or tunnel lining; visible cracks are marked and measured.
          </p>
        </div>
      </header>
      <p className="note">
        Demonstration on a surrogate model: it was trained on a small public bridge-crack set, not on Indian
        structures, and it has not been validated. It sees visible cracking only. Scour, bearings, corrosion under
        the surface and internal defects need an engineer (IRC:SP:35) and are out of its reach.
      </p>
      {cfgErr ? <ErrorNote error={cfgErr} /> : config && !config.available && (
        <p className="error" role="alert">The bridge-crack model is not installed on this server.</p>
      )}
      <section className="panel" style={{ marginTop: 16 }}>
        <div className="panel-head">
          <h2>Photo</h2>
          <label className="btn btn-primary">
            Choose a photo
            <input type="file" accept="image/*" hidden disabled={busy || config?.available === false}
              onChange={(e) => { pick(e.target.files?.[0]); e.target.value = ""; }} />
          </label>
        </div>
        <p className="muted">Or try an example from the public set:</p>
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap", margin: "8px 0 16px" }}>
          {EXAMPLES.map((x) => (
            <button key={x.url} className="btn btn-secondary btn-sm" disabled={busy || config?.available === false}
              onClick={() => void example(x.url)}>{x.name}</button>
          ))}
        </div>
        {busy && <p className="muted" role="status">Analysing…</p>}
        {error && <p className="error" role="alert">{error}</p>}
        {original && (
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))", gap: 16 }}>
            <figure style={{ margin: 0 }}>
              <img src={original} alt="The photo you chose" style={{ width: "100%", borderRadius: 8 }} />
              <figcaption className="muted">Photo</figcaption>
            </figure>
            <figure style={{ margin: 0 }}>
              {result ? (
                <img src={`data:image/png;base64,${result.overlay_png_base64}`} alt="The photo with cracks marked in red"
                  style={{ width: "100%", borderRadius: 8 }} />
              ) : <div className="muted" style={{ padding: 24 }}>{busy ? "…" : "No result"}</div>}
              <figcaption className="muted">Cracks marked in red</figcaption>
            </figure>
          </div>
        )}
        {result && (
          <p style={{ marginTop: 16 }}>
            <strong>{result.band}</strong> · cracks cover {result.crack_share_pct.toFixed(2)}% of the photo in{" "}
            {result.regions} {result.regions === 1 ? "region" : "regions"}. The band is a demonstration rule on the
            crack area, not an IRC rating, and it is not an inspection.
          </p>
        )}
      </section>
    </div>
  );
}
