import { useState } from "react";
import { api, kmNum, rupees, type Corridor, type Section } from "../api";
import { ErrorNote, Loading, useLoad } from "../components/Status";

const Chips = ({ c, m, a }: { c: number; m: number; a: number }) => (
  <span className="chips">
    <span className={`badge crit-critical${c ? "" : " dim"}`} title="critical">{c}</span>{" "}
    <span className={`badge crit-major${m ? "" : " dim"}`} title="major">{m}</span>{" "}
    <span className={`badge crit-advisory${a ? "" : " dim"}`} title="advisory">{a}</span>
  </span>
);

const Mix = ({ s }: { s: Section }) => {
  const n = Math.max(1, s.rated);
  return (
    <span className="mix" title={`${s.good} good, ${s.fair} fair, ${s.poor} poor of ${s.rated} rated stretches`}>
      <span style={{ width: `${(100 * s.good) / n}%`, background: "var(--good-bg)" }} />
      <span style={{ width: `${(100 * s.fair) / n}%`, background: "var(--fair-bg)" }} />
      <span style={{ width: `${(100 * s.poor) / n}%`, background: "var(--poor-bg)" }} />
    </span>
  );
};

/** One row per block of road, worst first: the answer to "where should the team go first?" */
export default function SectionsView({ corridor }: { corridor: Corridor }) {
  const [block, setBlock] = useState(5);
  const [rows, error] = useLoad(() => api.sections(corridor.id, block), [corridor.id, block]);
  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>Km sections</h1>
          <p className="muted">
            The road cut into blocks, ranked worst first by critical, then major findings. Use it to send a team to the right
            kilometres, or to hold a contractor to a package: blocks are plain lengths, so match a block to a package by its chainage.
          </p>
        </div>
        <div className="head-actions">
          <label className="field inline"><span>Block length</span>
            <select value={block} onChange={(e) => setBlock(Number(e.target.value))}>
              {[1, 2, 5, 10].map((k) => <option key={k} value={k}>{k} km</option>)}
            </select>
          </label>
          <a className="btn btn-secondary" href={`${api.exportUrl(corridor.id, "sections")}?block_km=${block}`}>Download CSV</a>
        </div>
      </header>
      {error ? <ErrorNote error={error} /> : !rows ? <Loading what="the sections" /> : (
        <div className="table-scroll">
          <table className="data stack">
            <caption className="muted small">
              Counts are critical / major / advisory. Road surface = cracking and potholes; assets = signs, barriers and markings.
              Works cost is the sum of candidate works starting in the block, before any budget is applied.
            </caption>
            <thead><tr><th>#</th><th>Section</th><th>Rated</th><th>Condition (good / fair / poor)</th><th>Road surface</th><th>Assets</th><th className="r">Candidate works</th></tr></thead>
            <tbody>
              {rows.map((s) => (
                <tr key={s.ch_start_m}>
                  <td data-label="#" className="num">{s.rank}</td>
                  <td data-label="Section" className="num">km {kmNum(s.ch_start_m)} to {kmNum(s.ch_end_m)}</td>
                  <td data-label="Rated" className="num">{s.rated} of {s.stretches}</td>
                  <td data-label="Condition"><Mix s={s} /> <span className="num small muted">{s.mean_rating === null ? "not rated" : `mean ${s.mean_rating.toFixed(2)} of 3`}</span></td>
                  <td data-label="Road surface"><Chips c={s.surface_critical} m={s.surface_major} a={s.surface_advisory} /></td>
                  <td data-label="Assets"><Chips c={s.assets_critical} m={s.assets_major} a={s.assets_advisory} /></td>
                  <td data-label="Candidate works" className="r num">{s.works} · {rupees(s.works_cost_inr)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
