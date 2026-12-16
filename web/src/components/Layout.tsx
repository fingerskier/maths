import { useEffect, useState } from 'react';
import { Link, NavLink, Outlet } from 'react-router';
import { useLiveQuery } from 'dexie-react-hooks';
import {
  BookOpen,
  Brain,
  Cloud,
  CloudOff,
  Compass,
  Moon,
  RotateCcw,
  Shuffle,
  Sun,
  TrendingUp,
} from 'lucide-react';
import { db, IS_CLOUD_CONFIGURED } from '../db/database';
import { getPreferences, setPreference } from '../db/studyActions';
import { isDueForReview } from '../lib/srs';

export function Layout() {
  const [theme, setTheme] = useState<'light' | 'dark'>('light');

  useEffect(() => {
    void getPreferences().then((prefs) => {
      setTheme(prefs.theme);
      document.documentElement.classList.toggle('dark', prefs.theme === 'dark');
    });
  }, []);

  const toggleTheme = async () => {
    const next = theme === 'light' ? 'dark' : 'light';
    setTheme(next);
    document.documentElement.classList.toggle('dark', next === 'dark');
    await setPreference('theme', next);
  };

  const dueCount = useLiveQuery(async () => {
    const now = Date.now();
    const [nodes, probs] = await Promise.all([
      db.nodeProgress.where('track').equals('mental').toArray(),
      db.problemStates.where('track').equals('by-hand').toArray(),
    ]);
    const dueNodes = nodes.filter((n) => isDueForReview(n, now)).length;
    const dueProbs = probs.filter((p) => isDueForReview(p, now)).length;
    return dueNodes + dueProbs;
  }, [], 0);

  const navCls = ({ isActive }: { isActive: boolean }) =>
    `inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm font-medium transition ${
      isActive
        ? 'bg-ink text-paper shadow-xs'
        : 'text-ink-muted hover:bg-surface-muted hover:text-ink'
    }`;

  return (
    <div className="min-h-screen bg-paper text-ink">
      <header className="sticky top-0 z-30 border-b border-border bg-paper/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <Link to="/" className="flex items-center gap-2.5">
            <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-ink font-serif text-base font-bold text-paper">
              ∑
            </span>
            <div className="leading-tight">
              <div className="font-serif text-base font-semibold tracking-tight text-ink">
                Maths Studio
              </div>
              <div className="text-[11px] text-ink-muted">By-Hand &amp; Mental Study</div>
            </div>
          </Link>

          <nav className="flex flex-wrap items-center gap-1">
            <NavLink to="/" end className={navCls}>
              <Compass className="h-4 w-4" />
              <span>Hub</span>
            </NavLink>
            <NavLink to="/by-hand" className={navCls}>
              <BookOpen className="h-4 w-4" />
              <span>By-Hand</span>
            </NavLink>
            <NavLink to="/mental" end className={navCls}>
              <Brain className="h-4 w-4" />
              <span>Mental</span>
            </NavLink>
            <NavLink to="/mental/strategy" className={navCls}>
              <Shuffle className="h-4 w-4" />
              <span className="hidden sm:inline">Strategy Mix</span>
              <span className="sm:hidden">Mix</span>
            </NavLink>
            <NavLink to="/review" className={navCls}>
              <RotateCcw className="h-4 w-4" />
              <span>Review</span>
              {dueCount > 0 && (
                <span className="ml-0.5 rounded-full bg-mental px-1.5 py-0.2 text-[11px] font-semibold text-white">
                  {dueCount}
                </span>
              )}
            </NavLink>
            <NavLink to="/progress" className={navCls}>
              <TrendingUp className="h-4 w-4" />
              <span className="hidden md:inline">Progress</span>
            </NavLink>
          </nav>

          <div className="flex items-center gap-2">
            <Link
              to="/progress"
              title={IS_CLOUD_CONFIGURED ? 'Dexie Cloud configured' : 'Local browser storage (Dexie)'}
              className="hidden items-center gap-1.5 rounded-full border border-border bg-surface px-2.5 py-1 text-xs text-ink-muted transition hover:text-ink sm:inline-flex"
            >
              {IS_CLOUD_CONFIGURED ? (
                <>
                  <Cloud className="h-3.5 w-3.5 text-success" />
                  <span>Cloud Ready</span>
                </>
              ) : (
                <>
                  <CloudOff className="h-3.5 w-3.5 text-ink-muted" />
                  <span>Local</span>
                </>
              )}
            </Link>
            <button
              type="button"
              onClick={toggleTheme}
              aria-label="Toggle color theme"
              className="flex h-8 w-8 items-center justify-center rounded-lg border border-border bg-surface text-ink-muted transition hover:text-ink"
            >
              {theme === 'light' ? <Moon className="h-4 w-4" /> : <Sun className="h-4 w-4" />}
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-4 py-6 sm:px-6 sm:py-8">
        <Outlet />
      </main>
    </div>
  );
}
