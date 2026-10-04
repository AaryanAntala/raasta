import { useEffect, useState } from "react";
import { api, type Corridor } from "./api";
import { ErrorNote, Loading, useLoad } from "./components/Status";
import MapView from "./views/MapView";
import FindingsView from "./views/FindingsView";
import PlannerView from "./views/PlannerView";
import StripView from "./views/StripView";
import ResurveyView from "./views/ResurveyView";
import AuditView from "./views/AuditView";
import AboutView from "./views/AboutView";

const TABS = [
  ["map", "Map"],
  ["findings", "Findings"],
  ["planner", "Budget planner"],
  ["strip", "Strip chart"],
  ["resurvey", "Monsoon & re-survey"],
  ["audit", "Review log"],
  ["about", "About & evaluation"],
] as const;
type Tab = (typeof TABS)[number][0];

function readHash(): { tab: Tab; segment: string | null } {
  const [tab, segment] = window.location.hash.replace(/^#\/?/, "").split("/");
  const known = TABS.some(([t]) => t === tab);
  return { tab: (known ? tab : "map") as Tab, segment: segment || null };
}

export default function App() {
  const [corridors, error] = useLoad(api.corridors, []);
  const [corridorId, setCorridorId] = useState<string | null>(null);
  const [{ tab, segment }, setRoute] = useState(readHash);
  const [hintSeen, setHintSeen] = useState(() => {
    try {
      return localStorage.getItem("raasta.hint") === "seen";
    } catch {
      return false;
    }
  });

  useEffect(() => {
    const onHash = () => setRoute(readHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);
  useEffect(() => {
    if (corridors && corridors.length && !corridorId) {
      setCorridorId((corridors.find((c) => c.id !== "synthetic") ?? corridors[0]).id);
    }
  }, [corridors, corridorId]);

  const go = (t: Tab, seg?: string) => {
    window.location.hash = seg ? `/${t}/${seg}` : `/${t}`;
  };
  const dismissHint = () => {
    setHintSeen(true);
    try {
      localStorage.setItem("raasta.hint", "seen");
    } catch {
      /* private window: the hint simply shows again */
    }
  };
  const corridor: Corridor | undefined = corridors?.find((c) => c.id === corridorId);

  return (
    <div className="app">
      <header className="top">
        <div className="brand">
          <strong>Raasta</strong>
          <span className="muted">road health, safety compliance and budget planning</span>
        </div>
        {corridors && (
          <label className="corridor-pick">
            Corridor{" "}
            <select value={corridorId ?? ""} onChange={(e) => setCorridorId(e.target.value)}>
              {corridors.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.name}
                </option>
              ))}
            </select>
          </label>
        )}
      </header>
      <div className="sandbox" role="note">
        Open demo: reviews you make are kept only in this browser session and never change the results. Use “Reset
        demo” on the Review log tab to start again.
      </div>
      <nav className="tabs" aria-label="Sections">
        {TABS.map(([t, name]) => (
          <button key={t} className={t === tab ? "tab active" : "tab"} aria-current={t === tab ? "page" : undefined} onClick={() => go(t)}>
            {name}
          </button>
        ))}
      </nav>
      {!hintSeen && (
        <aside className="hint">
          <p>
            <strong>Start here.</strong> The map colours each 100 m of road by its IRC:82 condition rating (grey hatching:
            not enough imagery to rate). Click a segment for its evidence and forecast, open <em>Findings</em> for missing
            or damaged safety assets, and use the <em>Budget planner</em> to see which works a budget buys.
          </p>
          <button onClick={dismissHint}>Got it</button>
        </aside>
      )}
      <main className="content">
        {error ? <ErrorNote error={error} /> : !corridor ? <Loading what="corridors" /> : (
          <>
            {tab === "map" && <MapView corridor={corridor} segmentId={segment} onSegment={(s) => go("map", s)} />}
            {tab === "findings" && <FindingsView corridor={corridor} onSegment={(s) => go("map", s)} />}
            {tab === "planner" && <PlannerView corridor={corridor} />}
            {tab === "strip" && <StripView corridor={corridor} onSegment={(s) => go("map", s)} />}
            {tab === "resurvey" && <ResurveyView corridor={corridor} onSegment={(s) => go("map", s)} />}
            {tab === "audit" && <AuditView />}
            {tab === "about" && <AboutView corridor={corridor} />}
          </>
        )}
      </main>
      <footer className="foot">
        Imagery © Mapillary contributors, CC BY-SA 4.0 · Road data © OpenStreetMap contributors (ODbL) · Basemap ©
        OpenFreeMap, © OpenMapTiles · Faces and number plates are blurred.
      </footer>
    </div>
  );
}
