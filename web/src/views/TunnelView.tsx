import { ErrorNote, Loading, useLoad } from "../components/Status";
import { loadFeature, type TunnelData } from "../features";

/** Tunnel lighting audit: lamps found in drive photos, and lamps out along a tunnel. */
export default function TunnelView() {
  const [data, error] = useLoad(() => loadFeature<TunnelData>("tunnel"), []);
  if (error) return <ErrorNote error={error} />;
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

      <section className="home-grid" style={{ marginBottom: 16 }} aria-label="Results in short">
        <div className="panel">
          <span className="eyebrow">Lamps found, 355 hand-checked lamps</span>
          <p className="big ok">{Math.round(ours.recall * 100)}% found, F1 {ours.f1.toFixed(2)}</p>
          <p className="muted small">Mapillary's own detector: {Math.round(mly.recall * 100)}% found, F1 {mly.f1.toFixed(2)}</p>
        </div>
        <div className="panel">
          <span className="eyebrow">A full drive, every lamp lit</span>
          <p className="big ok">{d.lamps_out} lamps out reported</p>
          <p className="muted small">{d.lamps_lit} lamps placed over {d.measured_m} m of Eidet tunnel from {d.usable} photos</p>
        </div>
        {sw && (
          <div className="panel">
            <span className="eyebrow">Lamps switched off in the photos</span>
            <p className="big ok">{sw.found} of {sw.targets} found</p>
            <p className="muted small">at the right place, with {sw.others} other lamps wrongly reported</p>
          </div>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 16 }} aria-labelledby="strip-heading">
        <h2 id="strip-heading">Eidet tunnel, one drive: every lamp placed along the tunnel</h2>
        <p className="muted small">
          {d.photos} photos about 3.5 m apart. Each yellow tick is a lit lamp placed by the photos that saw it (spacing{" "}
          {d.spacing_m.toFixed(1)} m); the shaded band is the stretch photos measured precisely enough to call a lamp out.
          {sw && " Below: the 15 real lamps switched off in the photos for the test, green where the report found them."}
        </p>
        <Strip data={data} />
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
    </div>
  );
}

function Strip({ data }: { data: TunnelData }) {
  const d = data.drive;
  const sw = d.switch_off;
  const W = 900, H = sw ? 120 : 76, L = 10, R = 10;
  const len = Math.max(d.length_m, ...d.lamps_at, 1);
  const x = (m: number) => L + (Math.max(0, Math.min(m, len)) / len) * (W - L - R);
  const ticks = Array.from({ length: Math.floor(len / 100) + 1 }, (_, i) => i * 100);
  return (
    <div className="table-scroll">
      <svg viewBox={`0 0 ${W} ${H}`} className="chart" role="img" aria-label={`Lamps placed along ${Math.round(len)} m of tunnel`} style={{ minWidth: 640 }}>
        {d.measured_spans.map(([a, b]) => (
          <rect key={a} x={x(a)} y={10} width={Math.max(1, x(b) - x(a))} height={34} className="chart-band" />
        ))}
        {d.lamps_at.map((m) => (
          <line key={m} x1={x(m)} x2={x(m)} y1={16} y2={38} stroke="#d7a04a" strokeWidth={2}><title>{`lamp at ${m.toFixed(1)} m`}</title></line>
        ))}
        {d.out_at.map((m) => (
          <text key={m} x={x(m)} y={10} textAnchor="middle" fill="var(--poor)" fontSize={14}>✕<title>{`lamp out at ${m} m`}</title></text>
        ))}
        {ticks.map((m) => (
          <text key={m} x={x(m)} y={58} textAnchor="middle" className="axis num">{m} m</text>
        ))}
        {sw && (
          <>
            <text x={L} y={80} className="axis">switched off for the test:</text>
            {sw.lamps.map((t) => (
              <g key={t.at_m}>
                <circle cx={x(t.at_m)} cy={100} r={7} fill="none" stroke={t.found ? "var(--good-ink)" : "var(--poor)"} strokeWidth={2.4} />
                <title>{`lamp at ${t.at_m} m switched off in ${t.photos_switched_off_in} photos: ${t.found ? `found (missing in ${t.missing_in} of ${t.measured_by} photos that measured it)` : "not found"}`}</title>
              </g>
            ))}
          </>
        )}
      </svg>
    </div>
  );
}
