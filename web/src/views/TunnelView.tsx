import { ErrorNote, Loading, useLoad } from "../components/Status";
import { loadFeature, type TunnelData } from "../features";
import TunnelTry from "./TunnelTry";
import DriveStrip from "../components/DriveStrip";

/** Tunnel lighting audit: lamps found in drive photos, and lamps out along a tunnel. */
export default function TunnelView() {
  const [data, error] = useLoad(() => loadFeature<TunnelData>("tunnel"), []);
  if (error) return <div className="page"><TunnelTry /><ErrorNote error={error} /></div>;
  if (!data) return <Loading what="the tunnel results" />;
  const ours = data.lamps["Trained detector + lit-lamp checks"];
  const mly = data.lamps["Mapillary's own street-light boxes"];
  const d = data.drive;
  const sw = d.switch_off;

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>Tunnel lighting</h1>
          <p className="muted">
            From ordinary drive photos through a tunnel, Raasta finds the lamps, which are lit, and which lamps are out along
            the tunnel, without knowing how the camera was mounted.
          </p>
        </div>
      </header>

      <TunnelTry />

      <h2 style={{ margin: "8px 0" }}>Our test results</h2>
      <section className="home-grid" style={{ marginBottom: 16 }} aria-label="Results in short">
        <div className="panel">
          <span className="eyebrow">Finding lamps: 69 tunnel photos, 355 lamps marked by hand</span>
          <p className="big ok">{Math.round(ours.recall * 100)}% of lamps found</p>
          <p className="muted small">
            Score F1 {ours.f1.toFixed(2)} (1.00 = every lamp found and no false boxes). Mapillary's own detector on the same
            photos: {Math.round(mly.recall * 100)}% found, F1 {mly.f1.toFixed(2)}.
          </p>
        </div>
        <div className="panel">
          <span className="eyebrow">Real drive, every lamp working</span>
          <p className="big ok">{d.lamps_out} false "lamp out"</p>
          <p className="muted small">No working lamp wrongly reported out: {d.lamps_lit} lamps placed along {d.measured_m} m of the Eidet tunnel, Norway, from {d.usable} photos.</p>
        </div>
        {sw && (
          <div className="panel">
            <span className="eyebrow">Same drive, 15 lamps painted out as a test</span>
            <p className="big ok">{sw.found} of {sw.targets} found</p>
            <p className="muted small">We painted 15 real lamps out of the photos, so we knew the answer. {sw.found} were found at the right place, and {sw.others} working lamps were wrongly reported.</p>
          </div>
        )}
      </section>

      <details className="disclose">
        <summary>Show the full test results and how it works</summary>
      <section className="panel" style={{ marginBottom: 16 }} aria-labelledby="strip-heading">
        <h2 id="strip-heading">Eidet tunnel, one drive: every lamp placed along the tunnel</h2>
        <p className="muted small">
          {d.photos} photos about 3.5 m apart. Each yellow tick is a lit lamp placed by the photos that saw it (spacing{" "}
          {d.spacing_m.toFixed(1)} m); the shaded band is the stretch photos measured precisely enough to call a lamp out.
          {sw && " Below: the 15 real lamps switched off in the photos for the test, green where the report found them."}
        </p>
        <DriveStrip lengthM={d.length_m} lampsAt={d.lamps_at} spans={d.measured_spans} outAt={d.out_at} suspectsAt={d.suspects_at}
          markers={sw?.lamps.map((t) => ({ at_m: t.at_m, ok: t.found, title: `lamp at ${t.at_m} m switched off in ${t.photos_switched_off_in} photos: ${t.found ? `found (missing in ${t.missing_in} of ${t.measured_by} photos that measured it)` : "not found"}` }))}
          markersLabel="switched off for the test:" />
      </section>

      <div className="two-col" style={{ marginBottom: 16 }}>
        <section className="panel" aria-labelledby="score-heading">
          <h2 id="score-heading">Finding lamps: four methods on the same photos</h2>
          <p className="muted small">69 Mapillary photos from 12 Norwegian tunnels, 355 lit lamps marked by hand and checked by the team.</p>
          <div className="table-scroll">
            <table className="data">
              <caption className="sr-only">Lamps found, false alarms, recall, precision and F1 per method</caption>
              <thead><tr><th scope="col">Method</th><th scope="col" className="r">Found</th><th scope="col" className="r">False alarms</th><th scope="col" className="r">F1</th></tr></thead>
              <tbody>
                {Object.entries(data.lamps).map(([name, s]) => (
                  <tr key={name}>
                    <th scope="row">{name}</th>
                    <td className="r num">{s.found} / {s.lamps}</td>
                    <td className="r num">{s.false_alarms}</td>
                    <td className="r num"><strong>{s.f1.toFixed(2)}</strong></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
        <section className="panel" aria-labelledby="how-heading">
          <h2 id="how-heading">How it works, in plain words</h2>
          <ol className="list small">
            <li><strong>Find the lamps.</strong> A small detector (RF-DETR, Apache-2.0) trained on 10,000 public photos of lamps, then two checks: a lit lamp has a bright core, and two boxes on one bright spot are one lamp.</li>
            <li><strong>Spot a gap in one photo.</strong> Along a straight row, evenly spaced lamps stay evenly spaced in a simple measure of their angle, whatever the camera's tilt. A double step is a lamp missing; the place is looked at first, in case the lamp is lit and was just missed.</li>
            <li><strong>Agree along the drive.</strong> Each lamp is seen up close in several photos. It is reported out only when at least 2 photos, and half of those that measured that place, call it missing.</li>
          </ol>
          <p className="muted small">Single photos of the test set: {data.single_photos.usable} of {data.single_photos.photos} usable, {data.single_photos.gaps_reported} missing lamps called, {data.single_photos.on_a_lit_lamp} on a lit lamp.</p>
        </section>
      </div>

      <section className="panel" aria-labelledby="photos-heading">
        <h2 id="photos-heading">What the detector sees</h2>
        <p className="muted small">
          Green: lamps found by Raasta. Yellow: Mapillary's own street-light boxes. White dots: lamps marked by hand. The last
          photo is from the Eidet drive, with its row of lamps numbered. Photos: Mapillary contributors, CC BY-SA 4.0.
        </p>
        <div className="evidence-strip">
          {data.pictures.map((p) => (
            <figure key={p.file} className="evidence">
              <a href={p.file} target="_blank" rel="noreferrer" className="evidence-frame">
                <img src={p.file} alt={p.kind === "drive" ? "A drive photo with its row of lamps numbered" : "A tunnel photo with lamps found and marked"} loading="lazy" />
              </a>
            </figure>
          ))}
        </div>
      </section>
      </details>
    </div>
  );
}
