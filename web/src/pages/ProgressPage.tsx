import { useEffect, useRef, useState } from 'react';
import { useLiveQuery } from 'dexie-react-hooks';
import {
  Cloud,
  CloudOff,
  Download,
  LogIn,
  LogOut,
  Sliders,
  Upload,
} from 'lucide-react';
import { db, getCloudSyncSnapshot, IS_CLOUD_CONFIGURED } from '../db/database';
import {
  DEFAULT_PREFERENCES,
  exportStudyData,
  getPreferences,
  importStudyData,
  setPreference,
  type StudyBackupPayload,
  type StudyPreferences,
} from '../db/studyActions';
import { BY_HAND_LEVELS, BY_HAND_PROBLEMS } from '../data/byHand';
import { MENTAL_LAYERS, MENTAL_NODES } from '../data/mental';

export function ProgressPage() {
  const [prefs, setPrefs] = useState<StudyPreferences>(DEFAULT_PREFERENCES);
  const [cloudSnap, setCloudSnap] = useState(() => getCloudSyncSnapshot());
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    void getPreferences().then(setPrefs);
  }, []);

  useEffect(() => {
    if (!IS_CLOUD_CONFIGURED) return;
    const sub1 = db.cloud.currentUser.subscribe(() => setCloudSnap(getCloudSyncSnapshot()));
    const sub2 = db.cloud.syncState.subscribe(() => setCloudSnap(getCloudSyncSnapshot()));
    return () => {
      sub1.unsubscribe();
      sub2.unsubscribe();
    };
  }, []);

  const data = useLiveQuery(async () => {
    const [completions, nodeProgress, problemStates] = await Promise.all([
      db.completions.orderBy('completedAt').reverse().limit(40).toArray(),
      db.nodeProgress.toArray(),
      db.problemStates.toArray(),
    ]);
    return { completions, nodeProgress, problemStates };
  }, []);

  const completions = data?.completions ?? [];
  const nodeProgress = data?.nodeProgress ?? [];
  const problemStates = data?.problemStates ?? [];

  const masteryMap = new Map(nodeProgress.map((n) => [n.nodeId, n.mastery]));
  const problemStateMap = new Map(problemStates.map((p) => [p.problemId, p]));

  const updatePref = async <K extends keyof StudyPreferences>(
    key: K,
    value: StudyPreferences[K],
  ) => {
    setPrefs((prev) => ({ ...prev, [key]: value }));
    if (key === 'theme') {
      document.documentElement.classList.toggle('dark', value === 'dark');
    }
    await setPreference(key, value);
  };

  const handleExport = async () => {
    const payload = await exportStudyData();
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `maths-studio-backup-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
    setStatusMessage('Backup exported as JSON.');
  };

  const handleImport = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const text = await file.text();
      const parsed = JSON.parse(text) as StudyBackupPayload;
      const res = await importStudyData(parsed);
      setStatusMessage(
        `Imported ${res.importedCompletions} completions, ${res.importedNodes} node states, and ${res.importedProblems} problem states.`,
      );
    } catch (err) {
      setStatusMessage(
        `Import failed: ${err instanceof Error ? err.message : 'Invalid JSON file.'}`,
      );
    } finally {
      e.target.value = '';
    }
  };

  const handleCloudLogin = async () => {
    if (!IS_CLOUD_CONFIGURED) return;
    try {
      await db.cloud.login();
      setCloudSnap(getCloudSyncSnapshot());
    } catch (err) {
      setStatusMessage(`Cloud sign-in notice: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleCloudLogout = async () => {
    if (!IS_CLOUD_CONFIGURED) return;
    try {
      await db.cloud.logout();
      setCloudSnap(getCloudSyncSnapshot());
    } catch (err) {
      setStatusMessage(`Sign-out error: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  return (
    <div className="space-y-8">
      <section className="border-b border-border pb-6">
        <p className="text-xs font-semibold uppercase tracking-widest text-ink-muted">
          Analytics, Storage &amp; Sync
        </p>
        <h1 className="font-serif text-3xl font-semibold text-ink">Progress &amp; Dexie Storage</h1>
        <p className="mt-1 text-sm text-ink-muted">
          All completions, scratchpads, and spaced-repetition intervals live locally in IndexedDB
          via Dexie.js, with optional zero-backend Dexie Cloud sync.
        </p>
      </section>

      {statusMessage && (
        <div className="rounded-xl border border-accent/35 bg-accent-soft px-4 py-3 text-sm text-accent">
          {statusMessage}
        </div>
      )}

      {/* Mastery Breakdown: By-Hand & Mental side by side */}
      <section className="grid gap-6 md:grid-cols-2">
        <div className="space-y-3 rounded-2xl border border-border bg-surface p-5">
          <h2 className="font-serif text-lg font-semibold text-ink">By-Hand Curriculum (L0–L8)</h2>
          <div className="space-y-2.5">
            {BY_HAND_LEVELS.map((lvl) => {
              const probs = BY_HAND_PROBLEMS.filter((p) => p.level === lvl.level);
              const done = probs.filter(
                (p) => problemStateMap.get(p.id)?.status === 'completed',
              ).length;
              const pct = probs.length > 0 ? Math.round((done / probs.length) * 100) : 0;
              return (
                <div key={lvl.level} className="space-y-1">
                  <div className="flex justify-between text-xs">
                    <span className="font-medium text-ink">
                      L{lvl.level}: {lvl.shortTitle}
                    </span>
                    <span className="font-mono text-ink-muted">
                      {done}/{probs.length} ({pct}%)
                    </span>
                  </div>
                  <div className="h-1.5 overflow-hidden rounded-full bg-surface-muted">
                    <div className="h-full rounded-full bg-accent" style={{ width: `${pct}%` }} />
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        <div className="space-y-3 rounded-2xl border border-border bg-surface p-5">
          <h2 className="font-serif text-lg font-semibold text-ink">Mental Layers (L1–L6)</h2>
          <div className="space-y-2.5">
            {MENTAL_LAYERS.filter((l) => l.id <= 6).map((layer) => {
              const nodes = MENTAL_NODES.filter((n) => n.layer === layer.id);
              const avgMastery =
                nodes.length > 0
                  ? Math.round(
                      nodes.reduce((sum, n) => sum + (masteryMap.get(n.id) ?? 0), 0) / nodes.length,
                    )
                  : 0;
              return (
                <div key={layer.id} className="space-y-1">
                  <div className="flex justify-between text-xs">
                    <span className="font-medium text-ink">
                      L{layer.id}: {layer.title}
                    </span>
                    <span className="font-mono text-ink-muted">{avgMastery}% avg</span>
                  </div>
                  <div className="h-1.5 overflow-hidden rounded-full bg-surface-muted">
                    <div
                      className="h-full rounded-full bg-mental"
                      style={{ width: `${avgMastery}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </section>

      {/* Dexie Cloud & Backup + Preferences */}
      <section className="grid gap-6 md:grid-cols-2">
        <div className="space-y-4 rounded-2xl border border-border bg-surface p-5">
          <div className="flex items-center justify-between">
            <h2 className="flex items-center gap-2 font-serif text-lg font-semibold text-ink">
              {cloudSnap.configured ? (
                <Cloud className="h-5 w-5 text-success" />
              ) : (
                <CloudOff className="h-5 w-5 text-ink-muted" />
              )}
              <span>Dexie Storage &amp; Cloud Sync</span>
            </h2>
            <span className="rounded-full bg-surface-muted px-2.5 py-0.5 font-mono text-xs text-ink-muted">
              {cloudSnap.status}
            </span>
          </div>

          {cloudSnap.configured ? (
            <div className="space-y-3 text-sm">
              <p className="text-ink-muted">
                Connected to <code className="font-mono text-xs">{cloudSnap.url}</code>. Works
                offline-first; sign in to sync across browsers and devices.
              </p>
              {cloudSnap.isLoggedIn ? (
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl bg-success-soft p-3 text-xs text-success">
                  <span>Signed in as {cloudSnap.email ?? cloudSnap.userId}</span>
                  <button
                    type="button"
                    onClick={handleCloudLogout}
                    className="inline-flex items-center gap-1 rounded-lg bg-surface px-2.5 py-1 font-semibold text-ink"
                  >
                    <LogOut className="h-3.5 w-3.5" />
                    <span>Sign out</span>
                  </button>
                </div>
              ) : (
                <button
                  type="button"
                  onClick={handleCloudLogin}
                  className="inline-flex items-center gap-2 rounded-xl bg-accent px-4 py-2 text-xs font-semibold text-white"
                >
                  <LogIn className="h-4 w-4" />
                  <span>Sign in to Dexie Cloud</span>
                </button>
              )}
            </div>
          ) : (
            <p className="text-xs leading-relaxed text-ink-muted">
              Running in <strong>local-only IndexedDB mode</strong> (zero account needed). To enable
              multi-device sync on GitHub Pages, set the repository Actions variable{' '}
              <code className="rounded bg-surface-muted px-1 py-0.5 font-mono">
                DEXIE_CLOUD_URL
              </code>{' '}
              (mapped to{' '}
              <code className="rounded bg-surface-muted px-1 py-0.5 font-mono">
                VITE_DEXIE_CLOUD_URL
              </code>{' '}
              at build time) and whitelist your Pages origin in Dexie Cloud.
            </p>
          )}

          <div className="flex flex-wrap gap-2 border-t border-border pt-3">
            <button
              type="button"
              onClick={handleExport}
              className="inline-flex items-center gap-1.5 rounded-xl border border-border bg-surface-muted px-3.5 py-2 text-xs font-semibold text-ink transition hover:border-ink/30"
            >
              <Download className="h-3.5 w-3.5" />
              <span>Export JSON Backup</span>
            </button>
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex items-center gap-1.5 rounded-xl border border-border bg-surface-muted px-3.5 py-2 text-xs font-semibold text-ink transition hover:border-ink/30"
            >
              <Upload className="h-3.5 w-3.5" />
              <span>Import JSON Backup</span>
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept="application/json"
              onChange={handleImport}
              className="hidden"
            />
          </div>
        </div>

        <div className="space-y-4 rounded-2xl border border-border bg-surface p-5">
          <h2 className="flex items-center gap-2 font-serif text-lg font-semibold text-ink">
            <Sliders className="h-4 w-4 text-ink-muted" />
            <span>Study Preferences</span>
          </h2>

          <div className="space-y-3 text-sm">
            <label className="flex items-center justify-between gap-3">
              <span className="text-ink">Daily practice goal</span>
              <input
                type="number"
                min={1}
                max={100}
                value={prefs.dailyGoal}
                onChange={(e) => updatePref('dailyGoal', Math.max(1, Number(e.target.value) || 10))}
                className="w-20 rounded-lg border border-border bg-paper px-2.5 py-1 text-right font-mono text-sm"
              />
            </label>

            <label className="flex items-center justify-between gap-3">
              <span className="text-ink">Show live stopwatch while solving mental drills</span>
              <input
                type="checkbox"
                checked={prefs.showTimerWhileSolving}
                onChange={(e) => updatePref('showTimerWhileSolving', e.target.checked)}
                className="h-4 w-4 accent-mental"
              />
            </label>

            <label className="flex items-center justify-between gap-3">
              <span className="text-ink">Dark ink color theme</span>
              <input
                type="checkbox"
                checked={prefs.theme === 'dark'}
                onChange={(e) => updatePref('theme', e.target.checked ? 'dark' : 'light')}
                className="h-4 w-4 accent-accent"
              />
            </label>
          </div>
        </div>
      </section>

      {/* Recent Activity Log */}
      <section className="space-y-3">
        <h2 className="font-serif text-lg font-semibold text-ink">
          Recent Completions ({completions.length})
        </h2>
        {completions.length === 0 ? (
          <div className="rounded-2xl border border-border bg-surface p-6 text-center text-sm text-ink-muted">
            No completions recorded yet — solve a problem in By-Hand or Mental Maths to start your
            log.
          </div>
        ) : (
          <div className="overflow-x-auto rounded-2xl border border-border bg-surface">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-border bg-surface-muted/60 text-ink-muted">
                <tr>
                  <th className="px-4 py-2.5 font-semibold">Track</th>
                  <th className="px-4 py-2.5 font-semibold">Node / Problem</th>
                  <th className="px-4 py-2.5 font-semibold">Mode</th>
                  <th className="px-4 py-2.5 font-semibold">Hints</th>
                  <th className="px-4 py-2.5 font-semibold">Rating</th>
                  <th className="px-4 py-2.5 font-semibold">When</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border">
                {completions.map((c) => (
                  <tr key={c.id}>
                    <td className="px-4 py-2.5">
                      <span
                        className={`rounded-full px-2 py-0.5 text-[10px] font-semibold uppercase ${
                          c.track === 'mental'
                            ? 'bg-mental-soft text-mental'
                            : 'bg-accent-soft text-accent'
                        }`}
                      >
                        {c.track}
                      </span>
                    </td>
                    <td className="max-w-[260px] truncate px-4 py-2.5 font-medium text-ink">
                      {c.promptSnapshot ?? c.nodeId}
                    </td>
                    <td className="px-4 py-2.5 capitalize text-ink-muted">{c.mode}</td>
                    <td className="px-4 py-2.5 font-mono text-ink-muted">
                      {c.hintsUsed}/{c.totalHints}
                    </td>
                    <td className="px-4 py-2.5 font-mono text-ink">
                      {(['', 'Again', 'Hard', 'Good', 'Easy'] as const)[c.selfRating]}
                    </td>
                    <td className="px-4 py-2.5 text-ink-muted">
                      {new Date(c.completedAt).toLocaleString()}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
