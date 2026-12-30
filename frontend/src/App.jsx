import { Suspense, lazy, useCallback, useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { getDatasetSummary, getEvaluations, getHealth, getHistory, getPresetsAndSpecs } from "./api.js";
import GlassTopNav from "./components/GlassTopNav.tsx";
import LandingHero from "./components/LandingHero.tsx";
import PresentationModal from "./components/PresentationModal.jsx";
import Sidebar, { NAV_ITEMS } from "./components/Sidebar.jsx";

// Lazy-loaded pages so heavy Three.js scenes load only when visited (Section 18)
const CommandCentrePage = lazy(() => import("./pages/CommandCentrePage.jsx"));
const AnalyzerPage = lazy(() => import("./pages/AnalyzerPage.jsx"));
const DigitalTwinPage = lazy(() => import("./pages/DigitalTwinPage.jsx"));
const WhatIfPage = lazy(() => import("./pages/WhatIfPage.jsx"));
const DatasetIntelligencePage = lazy(() => import("./pages/DatasetIntelligencePage.jsx"));
const ConceptLearningPage = lazy(() => import("./pages/ConceptLearningPage.jsx"));
const RegressionLabPage = lazy(() => import("./pages/RegressionLabPage.jsx"));
const ClassificationPage = lazy(() => import("./pages/ClassificationPage.jsx"));
const AnomalyRadarPage = lazy(() => import("./pages/AnomalyRadarPage.jsx"));
const AssociationRulesPage = lazy(() => import("./pages/AssociationRulesPage.jsx"));
const ClusteringPage = lazy(() => import("./pages/ClusteringPage.jsx"));
const ModelPerformancePage = lazy(() => import("./pages/ModelPerformancePage.jsx"));
const BatchAnalysisPage = lazy(() => import("./pages/BatchAnalysisPage.jsx"));
const HistoryReportsPage = lazy(() => import("./pages/HistoryReportsPage.jsx"));
const SyllabusCoveragePage = lazy(() => import("./pages/SyllabusCoveragePage.jsx"));
const ProjectTeamPage = lazy(() => import("./pages/ProjectTeamPage.jsx"));

export default function App() {
  const [showLanding, setShowLanding] = useState(true);
  const [activePage, setActivePage] = useState("command");
  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [theme, setTheme] = useState("dark");
  const [interfaceMode, setInterfaceMode] = useState("research");
  const [presentationOpen, setPresentationOpen] = useState(false);
  const [reducedMotion, setReducedMotion] = useState(() =>
    typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches
  );
  const [force2D, setForce2D] = useState(false);

  const [health, setHealth] = useState(null);
  const [summary, setSummary] = useState(null);
  const [presetsMeta, setPresetsMeta] = useState(null);
  const [evaluations, setEvaluations] = useState(null);
  const [history, setHistory] = useState([]);
  const [sharedSample, setSharedSample] = useState({});
  const [selectedReportUid, setSelectedReportUid] = useState(null);
  const [bootError, setBootError] = useState(null);

  const refreshHistory = useCallback(() => {
    getHistory(50)
      .then((res) => setHistory(res.items || []))
      .catch(() => {});
  }, []);

  const refreshEvaluations = useCallback(() => {
    return Promise.all([getHealth(), getEvaluations()])
      .then(([h, e]) => {
        setHealth(h);
        setEvaluations(e);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    Promise.all([getHealth(), getDatasetSummary(), getPresetsAndSpecs(), getEvaluations(), getHistory(50)])
      .then(([h, s, p, e, hist]) => {
        setHealth(h);
        setSummary(s);
        setPresetsMeta(p);
        setEvaluations(e);
        setHistory(hist.items || []);
      })
      .catch((err) => setBootError(err.message));
  }, []);

  useEffect(() => {
    const root = document.documentElement;
    if (theme === "light") {
      root.classList.remove("dark");
      root.classList.add("light");
    } else {
      root.classList.remove("light");
      root.classList.add("dark");
    }
  }, [theme]);

  useEffect(() => {
    const root = document.documentElement;
    if (reducedMotion) root.classList.add("reduce-motion");
    else root.classList.remove("reduce-motion");
  }, [reducedMotion]);

  function handleChangeMode(nextMode) {
    setInterfaceMode(nextMode);
    if (nextMode === "intelligence") {
      const currentNav = NAV_ITEMS.find((n) => n.id === activePage);
      if (currentNav && !currentNav.intelligenceModeVisible) {
        setActivePage("command");
      }
    }
  }

  function handleInspectSampleFromAnomaly(sampleId) {
    const presets = presetsMeta?.presets || {};
    const matchKey = Object.keys(presets).find((k) => k.includes(`#${sampleId}`));
    if (matchKey) {
      const next = {};
      Object.entries(presets[matchKey]).forEach(([k, v]) => {
        next[k] = v === null || v === undefined ? "" : String(v);
      });
      setSharedSample(next);
    }
    setActivePage("analyzer");
  }

  function handleOpenReport(uid) {
    setSelectedReportUid(uid);
    setActivePage("history");
  }

  function handleEnterFromLanding(initialPage = "command") {
    setActivePage(initialPage);
    setShowLanding(false);
  }

  if (showLanding) {
    return (
      <LandingHero
        onEnterPlatform={handleEnterFromLanding}
        summary={summary}
        evaluations={evaluations}
        reducedMotion={reducedMotion}
        force2D={force2D}
      />
    );
  }

  const pageLoader = (
    <div className="glass-card rounded-2xl p-12 text-center text-sm opacity-75">
      Initializing 3D Spatial Intelligence View...
    </div>
  );

  return (
    <div className="min-h-screen flex">
      <Sidebar
        activePage={activePage}
        onSelectPage={setActivePage}
        collapsed={collapsed}
        onToggleCollapse={() => setCollapsed((c) => !c)}
        mobileOpen={mobileOpen}
        onCloseMobile={() => setMobileOpen(false)}
        interfaceMode={interfaceMode}
        modelVersion={health?.model_version}
      />

      <div className="flex-1 min-w-0 flex flex-col">
        <GlassTopNav
          activePage={activePage}
          onSelectPage={setActivePage}
          onOpenMobile={() => setMobileOpen(true)}
          theme={theme}
          onToggleTheme={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
          interfaceMode={interfaceMode}
          onChangeMode={handleChangeMode}
          onOpenPresentation={() => setPresentationOpen(true)}
          onShowLanding={() => setShowLanding(true)}
          health={health}
          reducedMotion={reducedMotion}
          onToggleReducedMotion={() => setReducedMotion((r) => !r)}
          force2D={force2D}
          onToggleForce2D={() => setForce2D((f) => !f)}
        />

        <main className="flex-1 p-4 sm:p-6 max-w-[1440px] w-full mx-auto">
          {bootError && (
            <div className="rounded-xl border border-red-500/40 bg-red-500/15 p-4 text-sm text-red-300">
              Failed to connect to JalRakshak FastAPI server: {bootError}
            </div>
          )}

          {!bootError && !summary && (
            <div className="p-12 text-center text-sm opacity-75">Loading Water Intelligence Command Centre...</div>
          )}

          {summary && presetsMeta && evaluations && (
            <AnimatePresence mode="wait">
              <motion.div
                key={activePage}
                initial={reducedMotion ? false : { opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0 }}
                exit={reducedMotion ? undefined : { opacity: 0, y: -6 }}
                transition={{ duration: 0.2 }}
              >
                <Suspense fallback={pageLoader}>
                  {activePage === "command" && (
                    <CommandCentrePage
                      summary={summary}
                      evaluations={evaluations}
                      health={health}
                      history={history}
                      presetsMeta={presetsMeta}
                      interfaceMode={interfaceMode}
                      reducedMotion={reducedMotion}
                      force2D={force2D}
                      onNavigatePage={setActivePage}
                    />
                  )}
                  {activePage === "analyzer" && (
                    <AnalyzerPage
                      presetsMeta={presetsMeta}
                      summary={summary}
                      sharedSample={sharedSample}
                      onSyncSharedSample={setSharedSample}
                      onAnalysisSaved={refreshHistory}
                      onOpenReport={handleOpenReport}
                      onNavigatePage={setActivePage}
                      reducedMotion={reducedMotion}
                      force2D={force2D}
                    />
                  )}
                  {activePage === "twin" && (
                    <DigitalTwinPage
                      presetsMeta={presetsMeta}
                      summary={summary}
                      sharedSample={sharedSample}
                      onSyncSharedSample={setSharedSample}
                      onNavigatePage={setActivePage}
                      reducedMotion={reducedMotion}
                      force2D={force2D}
                    />
                  )}
                  {activePage === "whatif" && (
                    <WhatIfPage
                      presetsMeta={presetsMeta}
                      summary={summary}
                      sharedSample={sharedSample}
                      onSyncSharedSample={setSharedSample}
                      reducedMotion={reducedMotion}
                      force2D={force2D}
                    />
                  )}
                  {activePage === "dataset" && <DatasetIntelligencePage summary={summary} />}
                  {activePage === "concept" && <ConceptLearningPage presetsMeta={presetsMeta} />}
                  {activePage === "regression" && (
                    <RegressionLabPage
                      evaluations={evaluations}
                      presetsMeta={presetsMeta}
                      reducedMotion={reducedMotion}
                      force2D={force2D}
                    />
                  )}
                  {activePage === "classification" && (
                    <ClassificationPage
                      evaluations={evaluations}
                      presetsMeta={presetsMeta}
                      reducedMotion={reducedMotion}
                      force2D={force2D}
                    />
                  )}
                  {activePage === "anomaly" && (
                    <AnomalyRadarPage
                      evaluations={evaluations}
                      presetsMeta={presetsMeta}
                      onInspectPresetById={handleInspectSampleFromAnomaly}
                      reducedMotion={reducedMotion}
                      force2D={force2D}
                    />
                  )}
                  {activePage === "apriori" && (
                    <AssociationRulesPage
                      evaluations={evaluations}
                      presetsMeta={presetsMeta}
                      reducedMotion={reducedMotion}
                      force2D={force2D}
                    />
                  )}
                  {activePage === "clusters" && (
                    <ClusteringPage
                      evaluations={evaluations}
                      presetsMeta={presetsMeta}
                      sharedSample={sharedSample}
                      reducedMotion={reducedMotion}
                      force2D={force2D}
                    />
                  )}
                  {activePage === "mlops" && (
                    <ModelPerformancePage
                      evaluations={evaluations}
                      presetsMeta={presetsMeta}
                      history={history}
                      onRefreshEvaluations={refreshEvaluations}
                      onNavigatePage={setActivePage}
                      reducedMotion={reducedMotion}
                      force2D={force2D}
                    />
                  )}
                  {activePage === "batch" && <BatchAnalysisPage presetsMeta={presetsMeta} />}
                  {activePage === "history" && (
                    <HistoryReportsPage
                      history={history}
                      selectedReportUid={selectedReportUid}
                      onRefreshHistory={refreshHistory}
                      onSelectReportUid={setSelectedReportUid}
                    />
                  )}
                  {activePage === "syllabus" && (
                    <SyllabusCoveragePage presetsMeta={presetsMeta} onNavigatePage={setActivePage} />
                  )}
                  {activePage === "team" && (
                    <ProjectTeamPage onOpenPresentation={() => setPresentationOpen(true)} presetsMeta={presetsMeta} />
                  )}
                </Suspense>
              </motion.div>
            </AnimatePresence>
          )}
        </main>
      </div>

      <PresentationModal
        open={presentationOpen}
        onClose={() => setPresentationOpen(false)}
        summary={summary}
        evaluations={evaluations}
        onNavigatePage={setActivePage}
        reducedMotion={reducedMotion}
        force2D={force2D}
      />
    </div>
  );
}
