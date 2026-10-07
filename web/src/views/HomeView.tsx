import { api, type Corridor } from "../api";
import { ErrorNote, Loading, useLoad } from "../components/Status";
import Icon from "../components/Icon";

/** The start screen: nothing is open. Analyse a new road, or open a result that was made earlier. */
export default function HomeView({ corridors, error, onOpen }: {
  corridors: Corridor[] | null; error: unknown; onOpen: (id: string) => void;
}) {
  const [upload] = useLoad(api.uploadConfig, []);
  const previous = (corridors ?? []).filter((c) => c.id !== "synthetic");
  return (
    <div className="page home">
      <header className="home-head">
        <h1>Raasta</h1>
        <p className="muted">
          Road condition, missing signs and barriers, and a costed works plan from a dashcam video. Start a new analysis, or
          open one you made earlier.
        </p>
      </header>

      <div className="home-grid">
        <section className="panel home-card" aria-label="Analyse a new road">
          <Icon name="plus" size={22} />
          <h2>Analyse a new road</h2>
          <p className="small">
            Add a forward-facing dashcam video and the GPS track recorded with it. Raasta finds the road, cuts and blurs the
            frames and runs the full analysis.
          </p>
          <a className="btn btn-primary" href="#/add">Add a video</a>
          {upload && !upload.allowed && (
            <p className="muted small">Uploading is switched off on this public demo. Results made earlier can still be opened.</p>
          )}
        </section>

        <section className="panel home-card" aria-label="Previous results">
          <Icon name="history" size={22} />
          <h2>Previous results</h2>
          {error ? <ErrorNote error={error} /> : !corridors ? <Loading what="previous results" /> : previous.length === 0 ? (
            <p className="muted small">Nothing yet. Analyse a road and it will appear here.</p>
          ) : (
            <ul className="previous">
              {previous.map((c) => (
                <li key={c.id}>
                  <button className="previous-item" onClick={() => onOpen(c.id)}>
                    <strong>{c.name}</strong>
                    <span className="muted small num">
                      {c.length_km.toFixed(1)} km · {c.imagery.frames.toLocaleString("en-IN")} frames
                      {c.imagery.first_capture ? ` · ${c.imagery.first_capture.slice(0, 10)}` : ""}
                      {c.lighting === "night" ? " · night" : ""}
                    </span>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </section>
      </div>
    </div>
  );
}
