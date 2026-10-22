import { useEffect, useRef, useState } from "react";
import { api, type BridgeResult } from "../api";
import { ErrorNote, useLoad } from "../components/Status";

const EXAMPLES = [0, 44, 110, 132].map((n, i) => ({
  name: `Example ${i + 1}`,
  url: `/bridge-samples/example-${n}.jpg`,
  key: String(i + 1),
}));

/** Bridge and tunnel crack demo: one photo in, visible cracking marked. A prototype model.
 *  Keyboard: 1 to 4 run an example, O opens the file picker, Escape clears the result. */
export default function BridgeView() {
  const [config, cfgErr] = useLoad(api.bridgeConfig, []);
  const [original, setOriginal] = useState<string | null>(null);
  const [result, setResult] = useState<BridgeResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const resultHeading = useRef<HTMLHeadingElement>(null);
  const available = config?.available !== false;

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
  const pick = (file: File | undefined) => {
    if (file) void run(file, URL.createObjectURL(file));
  };
  const example = async (url: string) => {
    const blob = await (await fetch(url)).blob();
    void run(new File([blob], url.split("/").pop() ?? "example.jpg", { type: blob.type }), url);
  };
  const clear = () => {
    setOriginal(null);
    setResult(null);
    setError(null);
  };

  // move focus to the result once it arrives, so a keyboard or screen-reader user hears it
  useEffect(() => {
    if (result) resultHeading.current?.focus();
  }, [result]);

  // keyboard shortcuts, ignored while typing in a field or when a modifier key is held
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement;
      if (e.ctrlKey || e.metaKey || e.altKey || target.matches("input, textarea, select")) return;
      if (e.key === "Escape") return clear();
      if (!available || busy) return;
      if (e.key.toLowerCase() === "o") {
        e.preventDefault();
        fileInput.current?.click();
        return;
      }
      const ex = EXAMPLES.find((x) => x.key === e.key);
      if (ex) void example(ex.url);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>Bridge & tunnel crack demo</h1>
          <p className="muted">Upload a photo of a bridge deck, pier, girder or tunnel lining. Visible cracks are marked in red.</p>
        </div>
      </header>

      <section className="panel" style={{ marginBottom: 16 }} aria-labelledby="plain-heading">
        <h2 id="plain-heading">What this shows, in plain words</h2>
        <p>
          The computer has learned what a crack looks like from a set of example photos. Give it a photo and it paints
          over the cracks it can see, then tells you how much of the photo they cover.
        </p>
        <p>
          It shows the idea working on photos from one visible surface at a time. In practice, a bridge engineer
          combines this kind of view with hands-on inspection of the structure, and Raasta is built to support that work.
        </p>
      </section>

      <section className="panel" style={{ marginBottom: 16 }} aria-labelledby="scale-heading">
        <h2 id="scale-heading">Reading the result: none, light, moderate, heavy</h2>
        <p className="muted">
          The four words describe how much of the photo the cracks cover. They are a demonstration scale for this
          prototype, and the next section shows how it becomes an IRC-based grade.
        </p>
        <div className="table-scroll">
          <table className="data">
            <caption className="sr-only">How the demonstration categories are set</caption>
            <thead>
              <tr><th scope="col">Category</th><th scope="col">Cracks cover this share of the photo</th><th scope="col">What it means here</th></tr>
            </thead>
            <tbody>
              <tr><th scope="row">None visible</th><td>under 0.1%</td><td>No crack the model can see</td></tr>
              <tr><th scope="row">Light</th><td>0.1% to 1%</td><td>A few hairline or short cracks</td></tr>
              <tr><th scope="row">Moderate</th><td>1% to 3%</td><td>Several cracks, or a longer one</td></tr>
              <tr><th scope="row">Heavy</th><td>3% or more</td><td>Dense or wide cracking the model can see</td></tr>
            </tbody>
          </table>
        </div>

        <details>
          <summary>What we need to adopt the IRC standards</summary>
          <ol style={{ paddingLeft: 20, lineHeight: 1.6 }}>
            <li>
              <strong>Get licensed copies.</strong> IRC:SP:35 (bridge inspection and maintenance), IRC:SP:91-2019 (tunnels).
              IRC:82-2015 (roads) is already used in the road side of Raasta.
            </li>
            <li>
              <strong>Read the grading tables.</strong> Write down each grade, its criteria and the clause it comes from.
            </li>
            <li>
              <strong>Name the element.</strong> A grade is per element (deck, girder, pier, bearing, lining). The engineer
              confirms the element, or the photo is tagged with it when taken.
            </li>
            <li>
              <strong>Replace our rule.</strong> Map the crack evidence to the IRC grade for that element. Keep the
              current categories only as an internal screening step.
            </li>
            <li>
              <strong>Check against inspectors.</strong> Have an engineer grade a set of photos, then compare with the
              model, and publish the agreement with each grade.
            </li>
          </ol>
          <p className="muted">
            Each step is a clear path to an IRC-based result. The demo already shows the workflow end to end.
          </p>
        </details>
      </section>

      <p className="note" role="note">
        Prototype on a public bridge-crack dataset. It focuses on visible cracking, and an engineer's inspection
        (IRC:SP:35) covers the rest: scour, bearings, corrosion and internal defects.
      </p>

      {cfgErr ? <ErrorNote error={cfgErr} /> : config && !config.available && (
        <p className="error" role="alert">The bridge-crack model is being set up on this server.</p>
      )}

      <section className="panel" style={{ marginTop: 16 }} aria-labelledby="photo-heading">
        <div className="panel-head">
          <h2 id="photo-heading">Photo</h2>
          <button type="button" className="btn btn-primary" disabled={busy || !available}
            onClick={() => fileInput.current?.click()} aria-keyshortcuts="O">
            Choose a photo <kbd aria-hidden="true">O</kbd>
          </button>
          <input ref={fileInput} type="file" accept="image/*" className="visually-hidden" tabIndex={-1}
            aria-label="Choose a photo to analyse" disabled={busy || !available}
            onChange={(e) => { pick(e.target.files?.[0]); e.target.value = ""; }} />
        </div>

        <p className="muted" id="examples-help">Try an example from the public set, or press 1 to 4 to run one.</p>
        <div role="group" aria-labelledby="examples-help" style={{ display: "flex", gap: 8, flexWrap: "wrap", margin: "8px 0 16px" }}>
          {EXAMPLES.map((x) => (
            <button key={x.url} type="button" className="btn btn-secondary btn-sm" disabled={busy || !available}
              aria-keyshortcuts={x.key} onClick={() => void example(x.url)}>
              {x.name} <kbd aria-hidden="true">{x.key}</kbd>
            </button>
          ))}
          {original && (
            <button type="button" className="btn btn-ghost btn-sm" onClick={clear} aria-keyshortcuts="Escape">
              Clear <kbd aria-hidden="true">Esc</kbd>
            </button>
          )}
        </div>

        <div role="status" aria-live="polite">
          {busy && <p className="muted">Analysing the photo. This takes a few seconds.</p>}
        </div>
        {error && <p className="error" role="alert">{error}</p>}

        {original && (
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))", gap: 16 }}>
            <figure style={{ margin: 0 }}>
              <img src={original} alt="The photo you chose, before analysis" style={{ width: "100%", borderRadius: 8 }} />
              <figcaption className="muted">Original photo</figcaption>
            </figure>
            <figure style={{ margin: 0 }}>
              {result ? (
                <img src={`data:image/png;base64,${result.overlay_png_base64}`}
                  alt={`The same photo with ${result.regions} crack regions marked in red, covering ${result.crack_share_pct.toFixed(1)} percent of the photo`}
                  style={{ width: "100%", borderRadius: 8 }} />
              ) : <div className="muted" style={{ padding: 24 }}>{busy ? "Working…" : "No result yet"}</div>}
              <figcaption className="muted">Cracks marked in red</figcaption>
            </figure>
          </div>
        )}

        {result && (
          <div style={{ marginTop: 16 }}>
            <h3 ref={resultHeading} tabIndex={-1}>Result</h3>
            <p>
              Cracks cover <strong>{result.crack_share_pct.toFixed(2)}%</strong> of the photo, in{" "}
              {result.regions} {result.regions === 1 ? "region" : "regions"}. Category: <strong>{result.band}</strong>.
            </p>
            <p className="muted">
              This category is the prototype's scale on the share of the photo covered by cracks. The IRC-based grade
              comes from the next step of the workflow.
            </p>
          </div>
        )}
      </section>
    </div>
  );
}
