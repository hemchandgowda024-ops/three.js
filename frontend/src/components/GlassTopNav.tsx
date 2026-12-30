import { useMemo, useState } from "react";
import {
  Activity,
  CheckCircle2,
  Menu,
  Moon,
  Presentation,
  Search,
  Settings,
  Sparkles,
  Sun,
  XCircle,
} from "lucide-react";
import { NAV_ITEMS } from "./Sidebar.jsx";
import { JalRakshakLogo } from "./UiPrimitives.jsx";

export default function GlassTopNav({
  activePage,
  onSelectPage,
  onOpenMobile,
  theme,
  onToggleTheme,
  interfaceMode,
  onChangeMode,
  onOpenPresentation,
  onShowLanding,
  health,
  reducedMotion,
  onToggleReducedMotion,
  force2D,
  onToggleForce2D,
}: {
  activePage: string;
  onSelectPage: (id: string) => void;
  onOpenMobile: () => void;
  theme: "dark" | "light";
  onToggleTheme: () => void;
  interfaceMode: "intelligence" | "research";
  onChangeMode: (m: "intelligence" | "research") => void;
  onOpenPresentation: () => void;
  onShowLanding: () => void;
  health: any;
  reducedMotion: boolean;
  onToggleReducedMotion: () => void;
  force2D: boolean;
  onToggleForce2D: () => void;
}) {
  const [query, setQuery] = useState("");
  const [showSearch, setShowSearch] = useState(false);
  const [showStatus, setShowStatus] = useState(false);
  const [showSettings, setShowSettings] = useState(false);

  const activeNav = NAV_ITEMS.find((n) => n.id === activePage) || NAV_ITEMS[0];
  const compEntries = Object.entries(health?.components || {});
  const onlineCount = compEntries.filter(([, c]: any) => c.available).length;

  const searchResults = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return NAV_ITEMS.slice(0, 6);
    return NAV_ITEMS.filter(
      (n) => n.label.toLowerCase().includes(q) || n.section.toLowerCase().includes(q)
    );
  }, [query]);

  return (
    <header className="no-print sticky top-3 z-30 mx-4 sm:mx-6 mt-3 rounded-2xl surface-panel border px-4 sm:px-5 py-2.5 flex flex-wrap items-center justify-between gap-3 shadow-lg">
      {/* Left: Mobile burger + Breadcrumbs */}
      <div className="flex items-center gap-3 min-w-0">
        <button
          type="button"
          onClick={onOpenMobile}
          aria-label="Open navigation menu"
          className="lg:hidden p-2 rounded-xl border border-slate-500/25 cursor-pointer"
        >
          <Menu className="w-4 h-4" />
        </button>
        <div className="lg:hidden">
          <JalRakshakLogo className="w-7 h-7" />
        </div>
        <div className="min-w-0">
          <div className="text-[11px] opacity-65 flex items-center gap-1.5 truncate">
            <span>JalRakshak AI</span>
            <span>/</span>
            <span>{activeNav.section}</span>
            <span>/</span>
            <span className="text-[#00E5FF] font-semibold">{activeNav.label}</span>
          </div>
          <h1 className="text-base sm:text-lg font-bold tracking-tight truncate">{activeNav.label}</h1>
        </div>
      </div>

      {/* Center: Global Search */}
      <div className="relative flex-1 max-w-xs hidden md:block">
        <div className="relative">
          <Search className="w-3.5 h-3.5 opacity-60 absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={query}
            onFocus={() => setShowSearch(true)}
            onBlur={() => setTimeout(() => setShowSearch(false), 180)}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search pages, ML models, syllabus..."
            className="themed-input w-full rounded-xl pl-8 pr-3 py-1.5 text-xs"
          />
        </div>
        {showSearch && (
          <div className="absolute left-0 right-0 mt-1.5 rounded-xl border border-cyan-500/30 bg-[#071B2E]/95 backdrop-blur-2xl shadow-2xl p-1.5 z-50">
            {searchResults.length ? (
              searchResults.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onMouseDown={() => {
                    onSelectPage(item.id);
                    setQuery("");
                    setShowSearch(false);
                  }}
                  className="w-full text-left px-3 py-2 rounded-lg text-xs hover:bg-cyan-500/15 flex items-center justify-between text-slate-100 cursor-pointer"
                >
                  <span className="font-semibold">{item.label}</span>
                  <span className="text-[10px] text-slate-400">{item.section}</span>
                </button>
              ))
            ) : (
              <div className="px-3 py-2 text-xs text-slate-400">No matching navigation item</div>
            )}
          </div>
        )}
      </div>

      {/* Right: 3 Operating Modes + Model Status + Theme + Settings */}
      <div className="flex items-center gap-2 flex-wrap">
        <div className="hidden sm:flex items-center rounded-xl border border-slate-500/25 p-0.5 text-[11px] font-semibold">
          <button
            type="button"
            onClick={() => onChangeMode("intelligence")}
            className={`px-2.5 py-1 rounded-lg transition cursor-pointer ${
              interfaceMode === "intelligence" ? "bg-[#00E5FF] text-[#030712] font-bold" : "opacity-75 hover:opacity-100"
            }`}
          >
            Intelligence
          </button>
          <button
            type="button"
            onClick={() => onChangeMode("research")}
            className={`px-2.5 py-1 rounded-lg transition cursor-pointer ${
              interfaceMode === "research" ? "bg-[#8B5CF6] text-white font-bold" : "opacity-75 hover:opacity-100"
            }`}
          >
            Research
          </button>
          <button
            type="button"
            onClick={onOpenPresentation}
            className="px-2.5 py-1 rounded-lg transition cursor-pointer text-[#00E5A0] hover:bg-[#00E5A0]/15 flex items-center gap-1"
          >
            <Presentation className="w-3 h-3" /> Presentation
          </button>
        </div>

        {/* Model Availability Popover */}
        <div className="relative">
          <button
            type="button"
            onClick={() => {
              setShowStatus((s) => !s);
              setShowSettings(false);
            }}
            className="rounded-xl border border-[#00E5A0]/40 bg-[#00E5A0]/10 px-2.5 py-1.5 text-[11px] font-semibold text-[#00E5A0] flex items-center gap-1.5 cursor-pointer"
          >
            <Activity className="w-3.5 h-3.5" />
            <span className="hidden xl:inline">{onlineCount}/{compEntries.length || 4} Online</span>
          </button>
          {showStatus && (
            <div className="absolute right-0 mt-2 w-72 rounded-2xl border border-cyan-500/30 bg-[#071B2E]/95 text-slate-100 backdrop-blur-2xl p-3 shadow-2xl z-50 space-y-2 text-xs">
              <div className="font-bold text-[#00E5FF]">Loaded Pipeline Status</div>
              {compEntries.map(([k, comp]: any) => (
                <div key={k} className="flex items-center justify-between gap-2 border-b border-slate-700/40 pb-1.5">
                  <span className="truncate">{comp.label}</span>
                  {comp.available ? (
                    <CheckCircle2 className="w-4 h-4 text-[#00E5A0] shrink-0" />
                  ) : (
                    <XCircle className="w-4 h-4 text-[#FF4757] shrink-0" />
                  )}
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Mobile Presentation button */}
        <button
          type="button"
          onClick={onOpenPresentation}
          aria-label="Enter Presentation Mode"
          className="sm:hidden rounded-xl bg-gradient-to-r from-[#00E5FF] to-[#00E5A0] px-2.5 py-1.5 text-xs font-bold text-[#030712] flex items-center gap-1 cursor-pointer"
        >
          <Presentation className="w-3.5 h-3.5" />
        </button>

        {/* Theme toggle */}
        <button
          type="button"
          onClick={onToggleTheme}
          aria-label="Toggle dark and light theme"
          className="p-2 rounded-xl border border-slate-500/25 hover:bg-slate-500/10 cursor-pointer"
        >
          {theme === "dark" ? <Sun className="w-4 h-4 text-amber-400" /> : <Moon className="w-4 h-4 text-sky-600" />}
        </button>

        {/* Settings popover */}
        <div className="relative">
          <button
            type="button"
            onClick={() => {
              setShowSettings((s) => !s);
              setShowStatus(false);
            }}
            aria-label="Interface settings"
            className="p-2 rounded-xl border border-slate-500/25 hover:bg-slate-500/10 cursor-pointer"
          >
            <Settings className="w-4 h-4" />
          </button>
          {showSettings && (
            <div className="absolute right-0 mt-2 w-64 rounded-2xl border border-cyan-500/30 bg-[#071B2E]/95 text-slate-100 backdrop-blur-2xl p-3.5 shadow-2xl z-50 space-y-3 text-xs">
              <div className="font-bold text-[#00E5FF]">Accessibility &amp; 3D Engine</div>
              <label className="flex items-center justify-between cursor-pointer">
                <span>Reduced Motion</span>
                <input type="checkbox" checked={reducedMotion} onChange={onToggleReducedMotion} />
              </label>
              <label className="flex items-center justify-between cursor-pointer">
                <span>2D SVG Fallback Mode</span>
                <input type="checkbox" checked={force2D} onChange={onToggleForce2D} />
              </label>
              <button
                type="button"
                onClick={() => {
                  setShowSettings(false);
                  onShowLanding();
                }}
                className="w-full rounded-xl border border-cyan-500/40 bg-cyan-500/15 py-2 font-semibold text-[#00E5FF] flex items-center justify-center gap-1.5 cursor-pointer"
              >
                <Sparkles className="w-3.5 h-3.5" /> Replay 3D Hero Intro
              </button>
            </div>
          )}
        </div>
      </div>
    </header>
  );
}
