import { useMemo, useState } from 'react';
import { Link } from 'react-router';
import { useLiveQuery } from 'dexie-react-hooks';
import { ArrowRight, BookOpen, GitBranch, Layers, Shuffle } from 'lucide-react';
import { db } from '../db/database';
import { MENTAL_LAYERS, MENTAL_NODES, MENTAL_NODE_MAP } from '../data/mental';
import { computeNodeReadiness, isDueForReview } from '../lib/srs';
import type { MentalCategory } from '../types/study';
import { ReadinessBadge } from '../components/ReadinessBadge';

const CATEGORIES: readonly ('All' | MentalCategory)[] = [
  'All',
  'Number Fluency',
  'Primitive Transformations',
  'Algebraic Structure',
  'Exact Arithmetic',
  'Number Theory',
  'Approximation & Calculus',
  'Exponentials & Logs',
  'Applied & Quantitative',
  'Verification',
];

export function MentalOverviewPage() {
  const [view, setView] = useState<'graph' | 'category'>('graph');
  const [selectedCategory, setSelectedCategory] = useState<'All' | MentalCategory>('All');
  const [hoveredId, setHoveredId] = useState<string | null>(null);

  const progressList = useLiveQuery(
    () => db.nodeProgress.where('track').equals('mental').toArray(),
    [],
    [],
  );

  const progressMap = useMemo(
    () => new Map(progressList.map((p) => [p.nodeId, p])),
    [progressList],
  );
  const masteryMap = useMemo(
    () => new Map(progressList.map((p) => [p.nodeId, p.mastery])),
    [progressList],
  );

  const hoveredNode = hoveredId ? MENTAL_NODE_MAP.get(hoveredId) : undefined;
  const prereqSet = useMemo(
    () => new Set(hoveredNode?.prerequisites ?? []),
    [hoveredNode],
  );
  const dependentSet = useMemo(() => {
    if (!hoveredId) return new Set<string>();
    return new Set(
      MENTAL_NODES.filter((n) => n.prerequisites.includes(hoveredId)).map((n) => n.id),
    );
  }, [hoveredId]);

  const [now] = useState(() => Date.now());

  const filteredNodes = useMemo(
    () =>
      selectedCategory === 'All'
        ? MENTAL_NODES
        : MENTAL_NODES.filter((n) => n.category === selectedCategory),
    [selectedCategory],
  );

  return (
    <div className="space-y-8">
      {/* Header */}
      <section className="flex flex-col justify-between gap-4 border-b border-border pb-6 md:flex-row md:items-end">
        <div className="space-y-1.5">
          <p className="text-xs font-semibold uppercase tracking-widest text-mental">
            Part II · Mental Mathematics
          </p>
          <h1 className="font-serif text-3xl font-semibold tracking-tight text-ink">
            Transform awkward problems into easy ones.
          </h1>
          <p className="max-w-2xl text-sm text-ink-muted">
            Every node focuses on the underlying mathematical structure — no branded systems, no
            locked progression. Hover any node to see its soft prerequisites and what it unlocks.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex rounded-xl border border-border bg-surface p-1">
            <button
              type="button"
              onClick={() => setView('graph')}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                view === 'graph' ? 'bg-ink text-paper' : 'text-ink-muted hover:text-ink'
              }`}
            >
              <GitBranch className="h-3.5 w-3.5" />
              <span>Dependency Map</span>
            </button>
            <button
              type="button"
              onClick={() => setView('category')}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                view === 'category' ? 'bg-ink text-paper' : 'text-ink-muted hover:text-ink'
              }`}
            >
              <Layers className="h-3.5 w-3.5" />
              <span>By Category</span>
            </button>
          </div>
        </div>
      </section>

      {/* Layer 7 Feature Banner: Strategy Selection */}
      <section className="flex flex-col items-start justify-between gap-4 rounded-2xl border border-mental/30 bg-mental-soft/70 p-5 sm:flex-row sm:items-center">
        <div className="space-y-1">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-mental">
            <Shuffle className="h-3.5 w-3.5" />
            <span>Layer 7 · Unlabeled Strategy Selection</span>
          </div>
          <h2 className="font-serif text-xl font-semibold text-ink">
            Practice recognizing the cleanest transformation on sight
          </h2>
          <p className="max-w-2xl text-sm text-ink-muted">
            Expressions arrive with no technique label attached. Choose your own mental pathway,
            verify your answer, and compare the sharpest structural moves afterward.
          </p>
        </div>
        <Link
          to="/mental/strategy"
          className="inline-flex shrink-0 items-center gap-2 rounded-xl bg-mental px-4 py-2.5 text-sm font-semibold text-white shadow-xs transition hover:opacity-90"
        >
          <span>Launch Strategy Mix</span>
          <ArrowRight className="h-4 w-4" />
        </Link>
      </section>

      {view === 'graph' ? (
        <div className="space-y-8">
          {MENTAL_LAYERS.filter((l) => l.id <= 6).map((layer) => {
            const nodes = MENTAL_NODES.filter((n) => n.layer === layer.id);
            return (
              <section key={layer.id} className="space-y-3">
                <div className="flex flex-wrap items-baseline justify-between gap-2">
                  <div>
                    <span className="font-mono text-xs font-semibold uppercase tracking-wider text-mental">
                      Layer {layer.id}
                    </span>
                    <h2 className="font-serif text-xl font-semibold text-ink">{layer.title}</h2>
                    <p className="text-xs text-ink-muted">{layer.description}</p>
                  </div>
                </div>

                <div className="grid gap-3.5 sm:grid-cols-2 lg:grid-cols-3">
                  {nodes.map((node) => {
                    const prog = progressMap.get(node.id);
                    const mastery = prog?.mastery ?? 0;
                    const due = isDueForReview(prog, now);
                    const readiness = computeNodeReadiness(node.id, node.prerequisites, masteryMap);

                    const isPrereq = prereqSet.has(node.id);
                    const isDependent = dependentSet.has(node.id);
                    const isDimmed = hoveredId !== null && hoveredId !== node.id && !isPrereq && !isDependent;

                    const highlightRing = isPrereq
                      ? 'border-warn ring-2 ring-warn/30'
                      : isDependent
                        ? 'border-success ring-2 ring-success/30'
                        : hoveredId === node.id
                          ? 'border-mental ring-2 ring-mental/25'
                          : 'border-border';

                    return (
                      <div
                        key={node.id}
                        onMouseEnter={() => setHoveredId(node.id)}
                        onMouseLeave={() => setHoveredId(null)}
                        className={`flex flex-col justify-between rounded-2xl border bg-surface p-4 transition ${highlightRing} ${
                          isDimmed ? 'opacity-55' : 'opacity-100'
                        }`}
                      >
                        <div className="space-y-2">
                          <div className="flex flex-wrap items-center justify-between gap-1.5">
                            <span className="text-[11px] font-medium text-ink-muted">
                              {node.category}
                            </span>
                            <div className="flex items-center gap-1.5">
                              {due && (
                                <span className="rounded-full bg-mental px-2 py-0.5 text-[10px] font-semibold text-white">
                                  Due
                                </span>
                              )}
                              <ReadinessBadge readiness={readiness} />
                            </div>
                          </div>

                          <h3 className="font-serif text-base font-semibold text-ink">
                            {node.title}
                          </h3>
                          <p className="text-xs leading-relaxed text-ink-muted">
                            {node.shortDescription}
                          </p>

                          {node.prerequisites.length > 0 && (
                            <div className="flex flex-wrap items-center gap-1 pt-1">
                              <span className="text-[10px] font-semibold uppercase tracking-wide text-ink-muted">
                                Builds on:
                              </span>
                              {node.prerequisites.map((pid) => {
                                const pNode = MENTAL_NODE_MAP.get(pid);
                                const pMastery = masteryMap.get(pid) ?? 0;
                                return (
                                  <span
                                    key={pid}
                                    className={`rounded-md px-1.5 py-0.5 text-[10px] font-medium ${
                                      pMastery >= 50
                                        ? 'bg-success-soft text-success'
                                        : 'bg-surface-muted text-ink-muted'
                                    }`}
                                  >
                                    {pNode?.title.split('(')[0].trim() ?? pid}
                                  </span>
                                );
                              })}
                            </div>
                          )}
                        </div>

                        <div className="mt-4 space-y-2.5 border-t border-border pt-3">
                          <div className="flex items-center justify-between text-xs text-ink-muted">
                            <span>Mastery</span>
                            <span className="font-mono font-semibold text-ink">
                              {mastery}% ({prog?.solvedCount ?? 0} solved)
                            </span>
                          </div>
                          <div className="h-1.5 overflow-hidden rounded-full bg-surface-muted">
                            <div
                              className="h-full rounded-full bg-mental transition-all"
                              style={{ width: `${mastery}%` }}
                            />
                          </div>

                          <div className="flex items-center gap-2 pt-1">
                            <Link
                              to={`/mental/node/${node.id}`}
                              className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-lg bg-ink px-3 py-1.5 text-xs font-semibold text-paper transition hover:opacity-90"
                            >
                              <span>Practice</span>
                              <ArrowRight className="h-3.5 w-3.5" />
                            </Link>
                            <Link
                              to={`/mental/node/${node.id}?tab=guide`}
                              className="inline-flex items-center justify-center gap-1 rounded-lg border border-border bg-surface-muted px-2.5 py-1.5 text-xs font-medium text-ink transition hover:border-ink/30"
                            >
                              <BookOpen className="h-3.5 w-3.5" />
                              <span>Guide</span>
                            </Link>
                          </div>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </section>
            );
          })}
        </div>
      ) : (
        <section className="space-y-5">
          <div className="flex flex-wrap gap-1.5">
            {CATEGORIES.map((cat) => (
              <button
                key={cat}
                type="button"
                onClick={() => setSelectedCategory(cat)}
                className={`rounded-full border px-3 py-1 text-xs font-medium transition ${
                  selectedCategory === cat
                    ? 'border-mental bg-mental text-white'
                    : 'border-border bg-surface text-ink-muted hover:text-ink'
                }`}
              >
                {cat}
              </button>
            ))}
          </div>

          <div className="grid gap-3.5 sm:grid-cols-2 lg:grid-cols-3">
            {filteredNodes.map((node) => {
              const prog = progressMap.get(node.id);
              const readiness = computeNodeReadiness(node.id, node.prerequisites, masteryMap);
              return (
                <Link
                  key={node.id}
                  to={`/mental/node/${node.id}`}
                  className="flex flex-col justify-between rounded-2xl border border-border bg-surface p-4 transition hover:border-mental/45 hover:shadow-xs"
                >
                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-[11px] text-mental">
                        Layer {node.layer} · {node.category}
                      </span>
                      <ReadinessBadge readiness={readiness} />
                    </div>
                    <h3 className="font-serif text-base font-semibold text-ink">{node.title}</h3>
                    <p className="text-xs text-ink-muted">{node.shortDescription}</p>
                  </div>
                  <div className="mt-4 flex items-center justify-between border-t border-border pt-2.5 text-xs text-ink-muted">
                    <span>Mastery: {prog?.mastery ?? 0}%</span>
                    <span className="font-medium text-mental">Practice →</span>
                  </div>
                </Link>
              );
            })}
          </div>
        </section>
      )}
    </div>
  );
}
