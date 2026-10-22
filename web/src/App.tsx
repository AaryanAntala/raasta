import { useEffect, useState } from "react";
import { api, type Corridor } from "./api";
import { ErrorNote, Loading, useLoad } from "./components/Status";
import { NEEDS_CORRIDOR, Sidebar, TopBar, TABS, parseRoute, type Tab } from "./components/Shell";
import CorridorView from "./views/CorridorView";
import ReviewView from "./views/ReviewView";
import PlanView from "./views/PlanView";
import ReportsView from "./views/ReportsView";
import StripView from "./views/StripView";
import ResurveyView from "./views/ResurveyView";
import SectionsView from "./views/SectionsView";
import AboutView from "./views/AboutView";
import BridgeView from "./views/BridgeView";
import MonitoringView from "./views/MonitoringView";
import TunnelView from "./views/TunnelView";
import VerificationView from "./views/VerificationView";
import AddCorridorView from "./views/AddCorridorView";
import ChangesView from "./views/ChangesView";
import HomeView from "./views/HomeView";
import RegisterView from "./views/RegisterView";

export default function App() {
  const [reload, setReload] = useState(0);
  const [corridors, error] = useLoad(api.corridors, [reload]);
  const [corridorId, setCorridorId] = useState<string | null>(null);
  const [{ tab, segment }, setRoute] = useState(() => parseRoute(window.location.hash));

  useEffect(() => {
    const onHash = () => setRoute(parseRoute(window.location.hash));
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);
  const go = (t: Tab, seg?: string) => {
    window.location.hash = seg ? `/${t}/${seg}` : `/${t}`;
  };
  const corridor: Corridor | undefined = corridors?.find((c) => c.id === corridorId);
  const title = TABS.find((t) => t.id === tab)?.name ?? "";
  const open = (id: string) => {
    setCorridorId(id);
    go("corridor");
  };

  return (
    <div className="shell">
      <Sidebar tab={tab} corridor={corridor} />
      <div className="workspace">
        <TopBar title={title} corridors={corridors} corridorId={corridorId} onCorridor={open} corridor={corridor} />
        <main className={tab === "corridor" ? "content fill" : "content"} id="main">
          {tab === "bridge" ? <BridgeView /> : tab === "verify" ? <VerificationView /> : tab === "monitor" ? <MonitoringView /> : tab === "tunnel" ? <TunnelView /> : tab === "add" ? (
            <AddCorridorView onAdded={(id) => {
              setCorridorId(id);
              setReload((n) => n + 1);
              go("corridor");
            }} />
          ) : tab === "home" || (!corridor && NEEDS_CORRIDOR.has(tab)) ? (
            <HomeView corridors={corridors} error={error} onOpen={open} />
          ) : tab === "about" ? <AboutView corridor={corridor} /> : error ? <ErrorNote error={error} /> : !corridor ? <Loading what="the result" /> : (
            <>
              {tab === "corridor" && <CorridorView corridor={corridor} segmentId={segment} onSegment={(s) => go("corridor", s)} />}
              {tab === "register" && <RegisterView corridor={corridor} onSegment={(s) => go("corridor", s)} />}
              {tab === "sections" && <SectionsView corridor={corridor} />}
              {tab === "review" && <ReviewView corridor={corridor} />}
              {tab === "plan" && <PlanView corridor={corridor} />}
              {tab === "reports" && <ReportsView corridor={corridor} />}
              {tab === "strip" && <StripView corridor={corridor} onSegment={(s) => go("corridor", s)} />}
              {tab === "survey" && <ResurveyView corridor={corridor} onSegment={(s) => go("corridor", s)} />}
              {tab === "changes" && <ChangesView corridor={corridor} />}
            </>
          )}
        </main>
      </div>
    </div>
  );
}
