import { ErrorNote, Loading, useLoad } from "../components/Status";
import { loadFeature, type BridgeDataset, type BridgeEvent, type MonitoringData } from "../features";
import MonitorTry from "./MonitorTry";

const fmtTime = (t: string) =>
  new Date(t).toLocaleString("en-GB", { day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit", timeZone: "UTC" }) + " UTC";

/** Bridge structural health monitoring from strain and vibration sensors, on two public bridges with known damage. */
export default function MonitoringView() {
  const [data, error] = useLoad(() => loadFeature<MonitoringData>("monitoring"), []);
  if (error) return <div className="page"><MonitorTry /><ErrorNote error={error} /></div>;
  if (!data) return <Loading what="the monitoring results" />;
  const v = data.vanersborg;
  const r = data.route345;
  const vs = v.summary as { false_alarms: number; hours_from_fracture_to_alarm: number; healthy_test_openings: number };
  const rs = r.summary as { healthy_flagged: number; healthy_tests: number; damage_states_alarmed: number; states: unknown[] };

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>Bridge monitoring</h1>
          <p className="muted">
            For a bridge with sensors (strain gauges, accelerometers, temperature): Raasta learns how the bridge carries load
            while healthy, and raises an alarm when that changes, naming the sensors and the members to inspect.
          </p>
        </div>
      </header>

      <MonitorTry />

      <h2 style={{ margin: "8px 0" }}>Our test results</h2>
      <section className="home-grid" style={{ marginBottom: 16 }} aria-label="Results in short">
        <div className="panel">
          <span className="eyebrow">Real bridge, real crack: Vänersborg, Sweden</span>
          <p className="big ok">Alarm {Math.round(vs.hours_from_fracture_to_alarm)} h after the crack</p>
          <p className="muted small">
            It named the two gauges next to the cracked member. Before the crack: {vs.false_alarms} false alarms in{" "}
            {vs.healthy_test_openings} openings of the healthy bridge.
          </p>
        </div>
        <div className="panel">
          <span className="eyebrow">Real bridge, damage made on purpose: Route 345, USA</span>
          <p className="big">{rs.damage_states_alarmed} of {rs.states.length} damages caught</p>
          <p className="muted small">
            Engineers lifted a bearing and removed bolts step by step. Only the smallest damage (4 of 6 bolts out) was missed;{" "}
            {rs.healthy_flagged} of {rs.healthy_tests} tests of the healthy bridge were flagged.
          </p>
        </div>
        <div className="panel">
          <span className="eyebrow">Broken sensors, told apart from damage</span>
          <p className="big">{v.sensor_faults.length + r.sensor_faults.length} faulty sensors found</p>
          <p className="muted small">On the two bridges above. Dead or stuck sensors are reported separately, so a broken sensor is not mistaken for a damaged bridge.</p>
        </div>
      </section>

      <details className="disclose">
        <summary>Show the full test results and how it works</summary>
      <section className="panel" style={{ marginBottom: 16 }} aria-labelledby="v-heading">
        <h2 id="v-heading">Vänersborg Bridge: a crack forms on 9 March 2023</h2>
        <p className="muted small">
          A railway bascule bridge, 16 strain gauges, recorded at every opening. Each dot is one opening, scored by how far the
          load sharing between gauges moved from the healthy pattern. One odd opening is flagged; an alarm needs the same
          sensors odd twice in a row.
        </p>
        <ScoreChart events={v.events} threshold={v.threshold} label="Score of each opening" />
        <Legend />
        {v.alarms.slice(0, 1).map((a) => (
          <div key={a.time} className="notice warn" role="status">
            <strong>Alarm, {fmtTime(a.time)}.</strong> {a.explanation}. {a.inspect}
          </div>
        ))}
        <SensorNotes data={v} />
      </section>

      <section className="panel" aria-labelledby="r-heading">
        <h2 id="r-heading">Route 345 Bridge: six damages made on purpose, one after another</h2>
        <p className="muted small">
          A steel road bridge with 30 accelerometers, tested under passing traffic on one day in 2008: two healthy states, then a
          bearing lifted and diaphragm bolts removed step by step. Each dot is one test.
        </p>
        <ScoreChart events={r.events} threshold={r.threshold} label="Score of each test" categorical />
        <Legend />
        <div className="table-scroll" style={{ marginTop: 12 }}>
          <table className="data">
            <caption className="sr-only">Damage states and whether they raised an alarm</caption>
            <thead><tr><th scope="col">State</th><th scope="col">Tests flagged</th><th scope="col">Alarm</th></tr></thead>
            <tbody>
              {groups(r.events).map(([state, evs]) => (
                <tr key={state}>
                  <th scope="row">{state.replace("_", " ")}</th>
                  <td className="num">{evs.filter((e) => e.unusual).length} of {evs.length}</td>
                  <td className={evs.some((e) => e.alarm) ? "warn" : evs[0].baseline ? "muted" : ""}>
                    {evs[0].baseline ? "healthy (learning period)" : evs.some((e) => e.alarm) ? "alarm" : "no alarm"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <SensorNotes data={r} />
      </section>
      </details>
    </div>
  );
}

function groups(events: BridgeEvent[]): [string, BridgeEvent[]][] {
  const out: [string, BridgeEvent[]][] = [];
  for (const e of events) {
    const last = out[out.length - 1];
    if (last && last[0] === e.state) last[1].push(e);
    else out.push([e.state, [e]]);
  }
  return out;
}

const colour = (e: BridgeEvent) => (e.baseline ? "var(--mut)" : e.state.startsWith("healthy") || e.state.startsWith("baseline") ? "var(--accent)" : "var(--poor)");

export function ScoreChart({ events, threshold, label, categorical = false }: { events: BridgeEvent[]; threshold: number; label: string; categorical?: boolean }) {
  const W = 760, H = 220, L = 40, R = 12, T = 12, B = 34;
  const max = Math.max(threshold * 1.4, ...events.map((e) => e.score));
  const x = (i: number) => L + (i / Math.max(1, events.length - 1)) * (W - L - R);
  const y = (s: number) => T + (1 - Math.min(s, max) / max) * (H - T - B);
  const breaks = groups(events);
  let at = 0;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="chart" role="img" aria-label={`${label}, with the alarm threshold`}>
      <line x1={L} x2={W - R} y1={y(threshold)} y2={y(threshold)} className="chart-trigger" />
      <text x={W - R} y={y(threshold) - 4} textAnchor="end" className="axis">threshold</text>
      <line x1={L} x2={W - R} y1={H - B} y2={H - B} className="chart-axis" />
      <text x={L - 6} y={y(max) + 4} textAnchor="end" className="axis num">{Math.round(max)}</text>
      <text x={L - 6} y={H - B} textAnchor="end" className="axis num">0</text>
      {categorical &&
        breaks.map(([state, evs]) => {
          const x0 = x(at), x1 = x(at + evs.length - 1);
          at += evs.length;
          return <text key={state} x={(x0 + x1) / 2} y={H - 12} textAnchor="middle" className="axis">{state.replace(/_/g, " ").replace("baseline", "healthy").replace("damage", "dmg")}</text>;
        })}
      {!categorical && events.length > 0 && (
        <>
          <text x={L} y={H - 12} className="axis">{fmtTime(events[0].time).slice(0, 11)}</text>
          <text x={W - R} y={H - 12} textAnchor="end" className="axis">{fmtTime(events[events.length - 1].time).slice(0, 11)}</text>
        </>
      )}
      {events.map((e, i) => (
        <g key={`${e.record_id}-${e.event}`}>
          <circle cx={x(i)} cy={y(e.score)} r={e.unusual ? 5 : 3.5} fill={e.unusual ? colour(e) : "none"} stroke={colour(e)} strokeWidth={1.6}>
            <title>{`${e.state}, score ${e.score}${e.unusual ? ", flagged" : ""}${e.alarm ? ", ALARM" : ""}${e.top_sensors ? ` (${e.top_sensors})` : ""}`}</title>
          </circle>
          {e.alarm && <path d={`M${x(i)},${y(e.score) - 13} l5,8 h-10 z`} fill="var(--poor)" />}
        </g>
      ))}
    </svg>
  );
}

export function Legend() {
  const item = (c: string, t: string, filled = false) => (
    <span style={{ display: "inline-flex", alignItems: "center", gap: 6, marginRight: 14 }}>
      <svg width="12" height="12" aria-hidden="true"><circle cx="6" cy="6" r="4.5" fill={filled ? c : "none"} stroke={c} strokeWidth="1.6" /></svg>{t}
    </span>
  );
  return (
    <p className="muted small">
      {item("var(--mut)", "learning period (healthy)")}
      {item("var(--accent)", "healthy, tested")}
      {item("var(--poor)", "after the damage")}
      {item("var(--ink-2)", "flagged", true)}
      <span style={{ color: "var(--poor)" }}>▲</span> alarm
    </p>
  );
}

function SensorNotes({ data }: { data: BridgeDataset }) {
  const aside = Object.entries(data.sensors_set_aside);
  if (!data.sensor_faults.length && !aside.length) return null;
  return (
    <ul className="list small muted">
      {data.sensor_faults.slice(0, 4).map((f) => (
        <li key={f.sensor}><strong>{f.sensor}</strong>: sensor fault ({f.reason ?? f.problem}).</li>
      ))}
      {aside.map(([s, why]) => (
        <li key={s}><strong>{s}</strong>: set aside, {why}.</li>
      ))}
    </ul>
  );
}
