import { useMemo, useRef, useState } from "react";
import { downloadCsv, live, type MonitorResult } from "../features";
import { Legend } from "./MonitoringView";

const SAMPLES = [
  { file: "/features/samples/example_six_gauges.csv", name: "Six strain gauges, one loses 18 % of its load from day 91 (simulated)" },
  { file: "/features/samples/vanersborg_bridge.csv", name: "Vänersborg Bridge, Sweden: a real crack on 9 March 2023 (CC BY 4.0)" },
  { file: "/features/samples/route345_bridge.csv", name: "Route 345 Bridge, USA: damages added step by step (CC BY 4.0)" },
];

type Healthy = "auto" | "first" | "dates" | "chart";
type Event = MonitorResult["events"][number];
const message = (e: unknown) => (e instanceof Error ? e.message : String(e));
const when = (t: string) => (/^\d{4}-\d\d-\d\dT/.test(t) ? t.slice(0, 16).replace("T", " ") : t);
const colour = (e: Event) => (e.baseline ? "var(--mut)" : e.alarm || e.unusual ? "var(--poor)" : "var(--accent)");

/** Upload a table of a bridge's sensor readings: healthy behaviour is learnt, changes are flagged and placed. */
export default function MonitorTry() {
  const [file, setFile] = useState<File | null>(null);
  const [mode, setMode] = useState<Healthy>("auto");
  const [first, setFirst] = useState(50);
  const [from, setFrom] = useState("");
  const [to, setTo] = useState("");
  const [brush, setBrush] = useState<[number, number] | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<MonitorResult | null>(null);
  const [name, setName] = useState("");
  const [picked, setPicked] = useState<number | null>(null);

  const run = async (f: File | null = file, m: Healthy = mode, rows: [number, number] | null = brush) => {
    if (!f) return;
    setBusy(true);
    setError(null);
    try {
      const healthy = m === "first" ? { events: first } : m === "dates" ? { from, to } : m === "chart" && rows ? { rows } : {};
      const r = await live.monitor(f, healthy);
      setResult(r);
      setName(f.name);
      const firstAlarm = r.events.findIndex((e) => e.alarm);
      setPicked(firstAlarm >= 0 ? firstAlarm : null);
    } catch (e) {
      setError(message(e));
    } finally {
      setBusy(false);
    }
  };
  const sample = async (url: string) => {
    try {
      const f = new File([await (await fetch(url)).blob()], url.split("/").pop() ?? "sample.csv", { type: "text/csv" });
      setFile(f);
      setMode("auto");
      setBrush(null);
      await run(f, "auto", null);
    } catch (e) {
      setError(message(e));
    }
  };
  const ready = !!file && !busy && !(mode === "chart" && !brush) && !(mode === "dates" && !from && !to);

  return (
    <section className="panel" style={{ marginBottom: 16 }} aria-labelledby="mtry-heading">
      <h2 id="mtry-heading">Try it</h2>
      <ol className="try-steps">
        <li>Upload your bridge's sensor readings, or click a sample</li>
        <li>Press "Analyse"</li>
        <li>Click an event on the chart to see which sensors moved</li>
      </ol>
      <div className="filters">
        <label className="field inline row-field">
          Sensor table (.csv) <input type="file" accept=".csv,text/csv" disabled={busy} onChange={(e) => { setFile(e.target.files?.[0] ?? null); setBrush(null); if (mode === "chart") setMode("auto"); }} />
        </label>
        <button className="btn btn-primary" disabled={!ready} onClick={() => void run()}>{busy ? "Analysing…" : "Analyse"}</button>
      </div>
      <details className="fmt">
        <summary>What should the file look like?</summary>
        <div>
          A CSV with one row per event (a vehicle pass, an opening, a daily reading) and one column per sensor, with any
          names. Optional columns: <code>time</code>, <code>healthy</code> (1 for events known to be from the healthy bridge)
          and <code>temperature</code>, whose effect is removed. Readings are compared as shares of the load, so a heavier
          truck does not alarm and a member carrying a different share does. Download a sample below to see one.
        </div>
      </details>
      <p className="small" style={{ marginTop: 6 }}>
        Or try a sample:{" "}
        {SAMPLES.map((s, i) => (
          <span key={s.file}>
            {i > 0 && " · "}
            <button className="link" disabled={busy} onClick={() => void sample(s.file)}>{s.name}</button>{" "}
            (<a href={s.file} download>download</a>)
          </span>
        ))}
      </p>
      <fieldset style={{ border: 0, padding: 0, margin: "8px 0 0" }}>
        <legend className="small" style={{ marginBottom: 4 }}>Healthy period (optional; the default suits most tables):</legend>
        <div className="filters" role="radiogroup" aria-label="Healthy period">
          {([
            ["auto", "the table's healthy column, else the first third"],
            ["first", "the first rows"],
            ["dates", "between two dates"],
            ["chart", "drag on the chart"],
          ] as [Healthy, string][]).map(([k, t]) => (
            <button key={k} className={mode === k ? "chip on" : "chip"} role="radio" aria-checked={mode === k} onClick={() => setMode(k)}
              disabled={k === "chart" && !result}>{t}</button>
          ))}
        </div>
        {mode === "first" && (
          <label className="field inline row-field" style={{ marginTop: 6 }}>
            First <input type="number" min={5} value={first} onChange={(e) => setFirst(Math.max(5, Number(e.target.value) || 5))} style={{ width: 80 }} /> rows
            <span className="muted small">at least 5; more rows learn the normal spread better</span>
          </label>
        )}
        {mode === "dates" && (
          <div className="filters" style={{ marginTop: 6 }}>
            <label className="field inline row-field">From <input type="date" value={from} onChange={(e) => setFrom(e.target.value)} /></label>
            <label className="field inline row-field">To <input type="date" value={to} onChange={(e) => setTo(e.target.value)} /></label>
            <span className="muted small">needs a <code>time</code> column; leave one end empty for the start or end</span>
          </div>
        )}
        {mode === "chart" && (
          <p className="muted small" style={{ marginTop: 6 }}>
            {brush ? `Rows ${brush[0] + 1} to ${brush[1] + 1} picked. Press Analyse to learn from them.` : "Drag across the chart below to pick the healthy rows, then press Analyse."}
          </p>
        )}
      </fieldset>
      {busy && <p className="muted" role="status">Learning the healthy behaviour and scoring every event…</p>}
      {error && <p className="notice warn" role="alert">{error}</p>}
      {result && (
        <Results result={result} name={name} picked={picked} setPicked={setPicked} brush={mode === "chart" ? brush : null}
          onBrush={(b) => { setBrush(b); setMode("chart"); }} />
      )}
    </section>
  );
}

function Results({ result, name, picked, setPicked, brush, onBrush }: {
  result: MonitorResult; name: string; picked: number | null; setPicked: (i: number | null) => void;
  brush: [number, number] | null; onBrush: (b: [number, number]) => void;
}) {
  const ev = picked != null ? result.events[picked] : null;
  return (
    <div style={{ marginTop: 12 }}>
      <p className="small muted">
        {name}: {result.rows} events, {result.sensors.length} readings{result.readings_as_shares ? " (compared as shares of the load)" : ""}, healthy
        period {result.healthy_events} events ({result.healthy_from}).
      </p>
      {result.alarms.length === 0 ? (
        <p className="notice">No alarm: no sensor changed in the same way twice in a row beyond the healthy variation.</p>
      ) : (
        result.alarms.slice(0, 5).map((a) => {
          const i = result.events.findIndex((e) => e.time === a.time);
          return (
            <p key={a.time + a.sensors.join()} className="notice warn" role="status">
              <strong>Alarm, {when(a.time)}.</strong> {a.explanation}. {a.inspect}{" "}
              {i >= 0 && <button className="link" onClick={() => setPicked(i)}>show this event</button>}
            </p>
          );
        })
      )}
      <EventChart events={result.events} threshold={result.threshold} picked={picked} onPick={setPicked} brush={brush} onBrush={onBrush} />
      <Legend />
      {ev && <SensorBars result={result} index={picked as number} />}
      {!ev && <p className="muted small">Click an event on the chart to see which sensors moved.</p>}
      <Heatmap result={result} picked={picked} onPick={setPicked} />
      <div className="filters" style={{ marginTop: 8 }}>
        <button className="btn btn-secondary btn-sm" onClick={() => downloadCsv(`${name.replace(/\.csv$/i, "")}_scores.csv`,
          result.events.map((e, i) => ({ row: i + 1, ...e })), ["row", "time", "state", "score", "unusual", "alarm", "top_sensors", "explanation", "faults"])}>
          Download event scores (CSV)
        </button>
        <button className="btn btn-secondary btn-sm" disabled={!result.sensor_scores.sensors.length} onClick={() => downloadCsv(`${name.replace(/\.csv$/i, "")}_sensor_scores.csv`,
          result.events.map((e, i) => ({ row: i + 1, time: e.time, ...Object.fromEntries(result.sensor_scores.sensors.map((s, j) => [s, result.sensor_scores.values[i]?.[j]])) })))}>
          Download per-sensor scores (CSV)
        </button>
      </div>
      {(result.warnings.length > 0 || result.sensor_faults.length > 0 || Object.keys(result.sensors_set_aside).length > 0) && (
        <ul className="list small muted">
          {result.sensor_faults.map((f) => <li key={f.sensor}><strong>{f.sensor}</strong>: sensor fault ({f.reason}).</li>)}
          {Object.entries(result.sensors_set_aside).map(([s, why]) => <li key={s}><strong>{s}</strong>: set aside, {why}.</li>)}
          {result.warnings.map((w) => <li key={w}>{w}</li>)}
        </ul>
      )}
    </div>
  );
}

/** Each event's score over time. Click an event to pick it; drag across to pick a healthy period. */
function EventChart({ events, threshold, picked, onPick, brush, onBrush }: {
  events: Event[]; threshold: number; picked: number | null; onPick: (i: number) => void;
  brush: [number, number] | null; onBrush: (b: [number, number]) => void;
}) {
  const W = 760, H = 220, L = 40, R = 12, T = 14, B = 34;
  const n = events.length;
  const max = Math.max(threshold * 1.4, ...events.map((e) => e.score));
  const x = (i: number) => L + (i / Math.max(1, n - 1)) * (W - L - R);
  const y = (s: number) => T + (1 - Math.min(s, max) / max) * (H - T - B);
  const svg = useRef<SVGSVGElement>(null);
  const [drag, setDrag] = useState<[number, number] | null>(null);
  const index = (clientX: number) => {
    const box = svg.current!.getBoundingClientRect();
    const px = ((clientX - box.left) / box.width) * W;
    return Math.max(0, Math.min(n - 1, Math.round(((px - L) / (W - L - R)) * (n - 1))));
  };
  const span = drag ?? brush;
  const healthy = useMemo(() => {
    const first = events.findIndex((e) => e.baseline);
    let last = first;
    events.forEach((e, i) => e.baseline && (last = i));
    return first >= 0 ? [first, last] : null;
  }, [events]);
  return (
    <svg ref={svg} viewBox={`0 0 ${W} ${H}`} className="chart" role="img" aria-label="Score of each event, with the alarm threshold; click an event to see its sensors"
      style={{ cursor: "crosshair", touchAction: "pan-y" }}
      onPointerDown={(e) => { const i = index(e.clientX); setDrag([i, i]); (e.target as Element).setPointerCapture?.(e.pointerId); }}
      onPointerMove={(e) => drag && setDrag([drag[0], index(e.clientX)])}
      onPointerUp={() => {
        if (!drag) return;
        const [a, b] = [Math.min(...drag), Math.max(...drag)];
        if (b - a >= 4) onBrush([a, b]);
        else {
          // a click: the event nearest the pointer, preferring the highest score near it
          let best = drag[1];
          for (let i = Math.max(0, drag[1] - 2); i <= Math.min(n - 1, drag[1] + 2); i++) if (events[i].score > events[best].score) best = i;
          onPick(best);
        }
        setDrag(null);
      }}>
      {healthy && <rect x={x(healthy[0])} y={T} width={Math.max(2, x(healthy[1]) - x(healthy[0]))} height={H - T - B} fill="var(--chip)" />}
      {span && <rect x={x(Math.min(...span))} y={T} width={Math.max(2, x(Math.max(...span)) - x(Math.min(...span)))} height={H - T - B} fill="var(--accent)" opacity={0.15} stroke="var(--accent)" />}
      <line x1={L} x2={W - R} y1={y(threshold)} y2={y(threshold)} className="chart-trigger" />
      <text x={W - R} y={y(threshold) - 4} textAnchor="end" className="axis">threshold</text>
      <line x1={L} x2={W - R} y1={H - B} y2={H - B} className="chart-axis" />
      <text x={L - 6} y={y(max) + 4} textAnchor="end" className="axis num">{Math.round(max)}</text>
      <text x={L - 6} y={H - B} textAnchor="end" className="axis num">0</text>
      {n > 0 && (
        <>
          <text x={L} y={H - 12} className="axis">{when(events[0].time).slice(0, 16)}</text>
          <text x={W - R} y={H - 12} textAnchor="end" className="axis">{when(events[n - 1].time).slice(0, 16)}</text>
          {healthy && <text x={x(healthy[0]) + 4} y={T + 12} className="axis">healthy period</text>}
        </>
      )}
      {picked != null && picked < n && <line x1={x(picked)} x2={x(picked)} y1={T} y2={H - B} stroke="var(--ink)" strokeDasharray="3 2" />}
      {events.map((e, i) => (
        <g key={`${e.record_id}-${e.event}-${i}`}>
          <circle cx={x(i)} cy={y(e.score)} r={i === picked ? 6 : e.unusual ? 4.5 : 3} fill={e.unusual ? colour(e) : "none"} stroke={colour(e)} strokeWidth={i === picked ? 2.4 : 1.4}>
            <title>{`${when(e.time)}: score ${e.score}${e.unusual ? ", flagged" : ""}${e.alarm ? ", ALARM" : ""}${e.top_sensors ? ` (${e.top_sensors})` : ""}`}</title>
          </circle>
          {e.alarm && <path d={`M${x(i)},${y(e.score) - 13} l5,8 h-10 z`} fill="var(--poor)" />}
        </g>
      ))}
    </svg>
  );
}

/** How far each sensor moved at one event, largest first. */
function SensorBars({ result, index }: { result: MonitorResult; index: number }) {
  const e = result.events[index];
  const row = result.sensor_scores.values[index] ?? [];
  const bars = result.sensor_scores.sensors.map((s, j) => ({ s, v: row[j] ?? 0 })).filter((b) => b.v > 0).sort((a, b) => b.v - a.v).slice(0, 12);
  const max = Math.max(1, ...bars.map((b) => b.v));
  const W = 760, rowH = 22, L = 180, R = 50;
  return (
    <div className="panel" style={{ background: "var(--sunk)", marginTop: 8 }}>
      <h3 className="small" style={{ margin: "0 0 4px" }}>
        Event {index + 1}, {when(e.time)}: score {e.score}{e.alarm ? ", alarm" : e.unusual ? ", flagged" : ""}{e.baseline ? " (healthy period)" : ""}
      </h3>
      {e.explanation && <p className="small" style={{ margin: "0 0 6px" }}>{e.explanation}</p>}
      {bars.length === 0 ? (
        <p className="muted small">No sensor moved at this event.</p>
      ) : (
        <svg viewBox={`0 0 ${W} ${bars.length * rowH + 6}`} className="chart" role="img" aria-label={`Which sensors moved at event ${index + 1}`}>
          {bars.map((b, i) => (
            <g key={b.s} transform={`translate(0, ${i * rowH + 3})`}>
              <text x={L - 8} y={rowH / 2 + 4} textAnchor="end" className="axis">{b.s.length > 28 ? `${b.s.slice(0, 27)}…` : b.s}</text>
              <rect x={L} y={3} width={Math.max(1, ((W - L - R) * b.v) / max)} height={rowH - 8} rx={3} fill={i < 3 && (e.unusual || e.alarm) ? "var(--poor)" : "var(--accent)"} />
              <text x={L + ((W - L - R) * b.v) / max + 6} y={rowH / 2 + 4} className="axis num">{b.v.toFixed(1)}</text>
            </g>
          ))}
        </svg>
      )}
      <p className="muted small" style={{ margin: "4px 0 0" }}>Each bar: how many healthy spreads that sensor sits from its healthy behaviour at this event.</p>
    </div>
  );
}

/** Sensors down, time across: how far each sensor sat from its healthy behaviour, darker for further. */
function Heatmap({ result, picked, onPick }: { result: MonitorResult; picked: number | null; onPick: (i: number) => void }) {
  const { sensors, values } = result.sensor_scores;
  const shown = sensors.slice(0, 24);
  const n = values.length;
  const cols = Math.min(n, 240);
  const per = n / Math.max(1, cols);
  const W = 760, L = 180, cellH = 14, T = 4;
  const cw = (W - L) / Math.max(1, cols);
  const cells = useMemo(() => {
    const out: number[][] = shown.map(() => new Array(cols).fill(0));
    for (let c = 0; c < cols; c++) {
      for (let i = Math.floor(c * per); i < Math.min(n, Math.floor((c + 1) * per) || c + 1); i++) {
        const row = values[i] ?? [];
        shown.forEach((_, j) => (out[j][c] = Math.max(out[j][c], row[j] ?? 0)));
      }
    }
    return out;
  }, [result]);
  if (!shown.length || !n) return null;
  const top = Math.max(3 * 1.5, ...cells.flat());
  const shade = (v: number) => `color-mix(in srgb, var(--poor) ${Math.round(Math.min(1, v / top) * 100)}%, var(--panel))`;
  return (
    <div style={{ marginTop: 12 }}>
      <h3 className="small" style={{ margin: "0 0 4px" }}>Every sensor at every event</h3>
      <div className="table-scroll">
        <svg viewBox={`0 0 ${W} ${shown.length * cellH + T + 16}`} className="chart" role="img" aria-label="Heat map of each sensor's score over time" style={{ minWidth: 560 }}>
          {shown.map((s, j) => (
            <g key={s}>
              <text x={L - 8} y={T + j * cellH + cellH - 3} textAnchor="end" className="axis" style={{ fontSize: 10 }}>{s.length > 28 ? `${s.slice(0, 27)}…` : s}</text>
              {cells[j].map((v, c) => (
                <rect key={c} x={L + c * cw} y={T + j * cellH} width={cw + 0.3} height={cellH - 1} fill={shade(v)} style={{ cursor: "pointer" }}
                  onClick={() => onPick(Math.min(n - 1, Math.floor(c * per)))}>
                  <title>{`${s}, ${when(result.events[Math.min(n - 1, Math.floor(c * per))].time)}: ${v.toFixed(1)}`}</title>
                </rect>
              ))}
            </g>
          ))}
          {picked != null && <line x1={L + (picked / per) * cw} x2={L + (picked / per) * cw} y1={T} y2={T + shown.length * cellH} stroke="var(--ink)" strokeWidth={1.5} />}
          <text x={L} y={T + shown.length * cellH + 12} className="axis">{when(result.events[0].time).slice(0, 16)}</text>
          <text x={W} y={T + shown.length * cellH + 12} textAnchor="end" className="axis">{when(result.events[n - 1].time).slice(0, 16)}</text>
        </svg>
      </div>
      <p className="muted small" style={{ margin: "4px 0 0" }}>
        Darker: further from healthy. {sensors.length > shown.length ? `The ${shown.length} sensors that moved most are shown. ` : ""}Click a cell to see that event.
      </p>
    </div>
  );
}
