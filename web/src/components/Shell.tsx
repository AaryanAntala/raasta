import { api, REVIEWABLE, type Corridor, type Finding } from "../api";
import { useDecisions } from "../decisions";
import Icon, { type IconName } from "./Icon";
import { useLoad } from "./Status";
import { useTheme } from "../ui";

export type Tab = "home" | "register" | "corridor" | "review" | "plan" | "reports" | "strip" | "sections" | "survey" | "changes" | "add" | "bridge" | "verify" | "monitor" | "tunnel" | "about";

// `short` labels the phone tab bar, where four tabs share one row.
export const TABS: { id: Tab; name: string; short?: string; icon: IconName; primary: boolean }[] = [
  { id: "home", name: "Start", icon: "home", primary: false },
  { id: "corridor", name: "Corridor", icon: "map", primary: true },
  { id: "review", name: "Review findings", short: "Review", icon: "check", primary: true },
  { id: "plan", name: "Plan works", short: "Plan", icon: "wallet", primary: true },
  { id: "reports", name: "Reports & sign-off", short: "Reports", icon: "file", primary: true },
  { id: "sections", name: "Km sections: where to go first", short: "Sections", icon: "route", primary: false },
  { id: "register", name: "Register: distress & assets", short: "Register", icon: "file", primary: false },
  { id: "strip", name: "Strip chart", icon: "route", primary: false },
  { id: "survey", name: "Survey & monsoon", icon: "camera", primary: false },
  { id: "changes", name: "Changes between surveys", icon: "history", primary: false },
  { id: "add", name: "Analyse a new road", short: "Analyse", icon: "plus", primary: false },
  { id: "bridge", name: "Bridge & tunnel crack triage", short: "Bridge", icon: "camera", primary: false },
  { id: "verify", name: "Works verification", short: "Verify", icon: "shield", primary: false },
  { id: "monitor", name: "Bridge monitoring (sensors)", short: "Monitor", icon: "alert", primary: false },
  { id: "tunnel", name: "Tunnel lighting", short: "Tunnel", icon: "sun", primary: false },
  { id: "about", name: "About & method", icon: "info", primary: false },
];

/** Sections that need a chosen result; before one is chosen the app shows only the start screen, new analysis and About. */
export const NEEDS_CORRIDOR: ReadonlySet<Tab> = new Set<Tab>(["corridor", "sections", "register", "review", "plan", "reports", "strip", "survey", "changes"]);

// Earlier links (before the redesign) keep working.
const LEGACY: Record<string, Tab> = { map: "corridor", findings: "review", planner: "plan", audit: "reports", resurvey: "survey" };

export function parseRoute(hash: string): { tab: Tab; segment: string | null } {
  const [raw, segment] = hash.replace(/^#\/?/, "").split("/");
  const alias = LEGACY[raw] ?? raw;
  const known = TABS.find((t) => t.id === alias);
  return { tab: known ? known.id : "home", segment: segment || null };
}

export { REVIEWABLE };

function Logo({ size = 26 }: { size?: number }) {
  return (
    <svg className="logo" width={size} height={size} viewBox="0 0 26 26" aria-hidden="true">
      <rect width="26" height="26" rx="7" fill="#0E1013" />
      <path d="M8 21 11.4 5M18 21l-3.4-16" stroke="#FFFFFF" strokeWidth="2" strokeLinecap="round" />
      <path d="M13 19.5v-2.6M13 13.6v-2M13 8.4V7" stroke="#F5B700" strokeWidth="1.8" strokeLinecap="round" />
    </svg>
  );
}

/** Credits follow the corridor: Mapillary only for Mapillary imagery; uploaded videos blur people and vehicles. */
function Attribution({ corridor }: { corridor: Corridor | undefined }) {
  const video = corridor?.imagery.kind === "video_gpx";
  const credits = [...(corridor?.attribution ?? []), "Basemap © OpenFreeMap, © OpenMapTiles"];
  return (
    <>
      <p>Open demo: your reviews stay in this browser session and never change the results.</p>
      <p>
        {credits.join(" · ")} · {video ? "People and vehicles are blurred." : "Faces and number plates are blurred."}
      </p>
    </>
  );
}

/** The sidebar on wide screens; on phones the same sections become a bottom tab bar with a "More" menu. */
export function Sidebar({ tab, corridor }: { tab: Tab; corridor: Corridor | undefined }) {
  const [findings] = useLoad<Finding[]>(
    () => (corridor ? api.findings(corridor.id) : Promise.resolve([] as Finding[])),
    [corridor?.id],
  );
  const decisions = useDecisions();
  const open = (findings ?? []).filter((f) => REVIEWABLE.includes(f.finding_type) && !decisions.has(f.finding_id)).length;
  const item = (t: (typeof TABS)[number], short = false) => (
    <a key={t.id} href={`#/${t.id}`} className={t.id === tab ? "nav-item on" : "nav-item"}
      aria-current={t.id === tab ? "page" : undefined}>
      <Icon name={t.icon} size={short ? 20 : 16} />
      <span>{short ? t.short ?? t.name : t.name}</span>
      {t.id === "review" && findings && <span className={open ? "count hot" : "count"} aria-label={`${open} waiting for review`}>{open}</span>}
    </a>
  );
  const has = Boolean(corridor);
  const shown = TABS.filter((t) => has || !NEEDS_CORRIDOR.has(t.id));
  const primary = has ? shown.filter((t) => t.primary) : shown.filter((t) => t.id === "home" || t.id === "add");
  const more = shown.filter((t) => !primary.includes(t));
  return (
    <>
      <aside className="sidebar" aria-label="Sections">
        <div className="brand">
          <Logo />
          <div>
            <strong>Raasta</strong>
            <span>Proof of concept</span>
          </div>
        </div>
        <nav aria-label="Main">{primary.map((t) => item(t))}</nav>
        <div className="nav-label">More</div>
        <nav aria-label="More">{more.map((t) => item(t))}</nav>
        <div className="sidebar-foot"><Attribution corridor={corridor} /></div>
      </aside>

      <nav className="tabbar" aria-label="Sections">
        {primary.map((t) => item(t, true))}
        <details className="tabbar-more" onClick={(e) => {
          // close the menu once a link in it is chosen
          if ((e.target as Element).closest("a")) (e.currentTarget as HTMLDetailsElement).open = false;
        }}>
          <summary className={more.some((t) => t.id === tab) ? "nav-item on" : "nav-item"}>
            <Icon name="more" size={20} />
            <span>More</span>
          </summary>
          <div className="tabbar-menu">
            {more.map((t) => item(t))}
            <div className="sidebar-foot"><Attribution corridor={corridor} /></div>
          </div>
        </details>
      </nav>
    </>
  );
}

export function TopBar({ title, corridors, corridorId, onCorridor, corridor }: {
  title: string;
  corridors: Corridor[] | null;
  corridorId: string | null;
  onCorridor: (id: string) => void;
  corridor: Corridor | undefined;
}) {
  const [dark, toggleTheme] = useTheme();
  return (
    <header className="topbar">
      <a href="#/home" className="topbar-brand" aria-label="Raasta start screen"><Logo size={24} /><strong>Raasta</strong></a>
      <nav className="crumbs" aria-label="Location">
        <span className="muted">{corridor?.name ?? "No result open"}</span>
        <span className="muted" aria-hidden="true">/</span>
        <span aria-current="page">{title}</span>
      </nav>
      <div className="topbar-right">
        {corridor?.imagery.first_capture && (
          <span className="muted small hide-sm">
            Imagery from <span className="num">{corridor.imagery.first_capture.slice(0, 10)}</span> · <span className="num">{corridor.imagery.frames.toLocaleString("en-IN")}</span> frames
          </span>
        )}
        {corridors && (
          <label className="corridor-pick">
            <span className="sr-only">Corridor</span>
            <select value={corridorId ?? ""} onChange={(e) => onCorridor(e.target.value)} aria-label="Corridor">
              {!corridorId && <option value="" disabled>Open a previous result…</option>}
              {corridors.filter((c) => c.id !== "synthetic").map((c) => (
                <option key={c.id} value={c.id}>{c.name}</option>
              ))}
            </select>
          </label>
        )}
        <button type="button" className="btn btn-ghost btn-icon" onClick={toggleTheme}
          aria-label={dark ? "Switch to light mode" : "Switch to dark mode"} title={dark ? "Light mode" : "Dark mode"}>
          <Icon name={dark ? "sun" : "moon"} />
        </button>
      </div>
    </header>
  );
}
