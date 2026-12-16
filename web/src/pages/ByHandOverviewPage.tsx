import { useMemo, useState } from 'react';
import { Link } from 'react-router';
import { useLiveQuery } from 'dexie-react-hooks';
import {
  ArrowRight,
  CheckCircle2,
  Circle,
  Clock,
  FileCode2,
  GitBranch,
  List,
  Sparkles,
} from 'lucide-react';
import { db } from '../db/database';
import {
  BY_HAND_LEVELS,
  BY_HAND_PROBLEMS,
  BY_HAND_TOPICS,
  BY_HAND_TOPIC_MAP,
  getProblemsByTopic,
  getTopicsByLevel,
} from '../data/byHand';
import { computeNodeReadiness, isDueForReview } from '../lib/srs';
import type { ByHandLevel } from '../types/study';
import { ReadinessBadge } from '../components/ReadinessBadge';

export function ByHandOverviewPage() {
  const [selectedLevel, setSelectedLevel] = useState<'all' | ByHandLevel>('all');
  const [view, setView] = useState<'map' | 'problems'>('map');
  const [hoveredTopicId, setHoveredTopicId] = useState<string | null>(null);

  const data = useLiveQuery(async () => {
    const [nodeProgress, problemStates] = await Promise.all([
      db.nodeProgress.where('track').equals('by-hand').toArray(),
      db.problemStates.where('track').equals('by-hand').toArray(),
    ]);
    return { nodeProgress, problemStates };
  }, []);

  const problemStateMap = useMemo(
    () => new Map((data?.problemStates ?? []).map((p) => [p.problemId, p])),
    [data?.problemStates],
  );

  // Derive topic mastery from both nodeProgress and completed ratio
  const topicMasteryMap = useMemo(() => {
    const map = new Map<string, number>();
    const nodeMap = new Map((data?.nodeProgress ?? []).map((n) => [n.nodeId, n.mastery]));
    for (const topic of BY_HAND_TOPICS) {
      const probs = getProblemsByTopic(topic.id);
      const completed = probs.filter((p) => problemStateMap.get(p.id)?.status === 'completed').length;
      const ratioMastery = probs.length > 0 ? Math.round((completed / probs.length) * 100) : 0;
      map.set(topic.id, Math.max(nodeMap.get(topic.id) ?? 0, ratioMastery));
    }
    return map;
  }, [data?.nodeProgress, problemStateMap]);

  const hoveredTopic = hoveredTopicId ? BY_HAND_TOPIC_MAP.get(hoveredTopicId) : undefined;
  const prereqSet = useMemo(() => new Set(hoveredTopic?.prerequisites ?? []), [hoveredTopic]);
  const dependentSet = useMemo(() => {
    if (!hoveredTopicId) return new Set<string>();
    return new Set(
      BY_HAND_TOPICS.filter((t) => t.prerequisites.includes(hoveredTopicId)).map((t) => t.id),
    );
  }, [hoveredTopicId]);

  const [now] = useState(() => Date.now());
  const visibleLevels =
    selectedLevel === 'all'
      ? BY_HAND_LEVELS
      : BY_HAND_LEVELS.filter((l) => l.level === selectedLevel);

  const filteredProblems =
    selectedLevel === 'all'
      ? BY_HAND_PROBLEMS
      : BY_HAND_PROBLEMS.filter((p) => p.level === selectedLevel);

  return (
    <div className="space-y-8">
      {/* Header */}
      <section className="flex flex-col justify-between gap-4 border-b border-border pb-6 md:flex-row md:items-end">
        <div className="space-y-1.5">
          <p className="text-xs font-semibold uppercase tracking-widest text-accent">
            Part I · By-Hand Mathematics
          </p>
          <h1 className="font-serif text-3xl font-semibold tracking-tight text-ink">
            Pen-and-Paper Curriculum (Levels 0–8)
          </h1>
          <p className="max-w-2xl text-sm text-ink-muted">
            Work on physical paper alongside progressive hints, auto-checked answers or proof
            rubrics, and persisted scratchpad notes. Aligned with all {BY_HAND_TOPICS.length} topics
            in{' '}
            <code className="rounded bg-surface-muted px-1 py-0.5 font-mono text-xs">
              coursework/
            </code>
            ; prerequisites guide rather than lock.
          </p>
        </div>

        <div className="inline-flex rounded-xl border border-border bg-surface p-1">
          <button
            type="button"
            onClick={() => setView('map')}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
              view === 'map' ? 'bg-ink text-paper' : 'text-ink-muted hover:text-ink'
            }`}
          >
            <GitBranch className="h-3.5 w-3.5" />
            <span>Levels &amp; Graph</span>
          </button>
          <button
            type="button"
            onClick={() => setView('problems')}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
              view === 'problems' ? 'bg-ink text-paper' : 'text-ink-muted hover:text-ink'
            }`}
          >
            <List className="h-3.5 w-3.5" />
            <span>Problem Index</span>
          </button>
        </div>
      </section>

      {/* Level filter pills */}
      <div className="flex flex-wrap gap-1.5">
        <button
          type="button"
          onClick={() => setSelectedLevel('all')}
          className={`rounded-full border px-3 py-1 text-xs font-medium transition ${
            selectedLevel === 'all'
              ? 'border-accent bg-accent text-white'
              : 'border-border bg-surface text-ink-muted hover:text-ink'
          }`}
        >
          All Levels ({BY_HAND_PROBLEMS.length})
        </button>
        {BY_HAND_LEVELS.map((lvl) => (
          <button
            key={lvl.level}
            type="button"
            onClick={() => setSelectedLevel(lvl.level)}
            className={`rounded-full border px-3 py-1 text-xs font-medium transition ${
              selectedLevel === lvl.level
                ? 'border-accent bg-accent text-white'
                : 'border-border bg-surface text-ink-muted hover:text-ink'
            }`}
          >
            L{lvl.level}: {lvl.shortTitle}
          </button>
        ))}
      </div>

      {view === 'map' ? (
        <div className="space-y-8">
          {visibleLevels.map((lvl) => {
            const topics = getTopicsByLevel(lvl.level);
            const levelProblems = BY_HAND_PROBLEMS.filter((p) => p.level === lvl.level);
            const completedInLevel = levelProblems.filter(
              (p) => problemStateMap.get(p.id)?.status === 'completed',
            ).length;
            const pct =
              levelProblems.length > 0
                ? Math.round((completedInLevel / levelProblems.length) * 100)
                : 0;

            return (
              <section key={lvl.level} className="space-y-3.5">
                <div className="flex flex-wrap items-end justify-between gap-2">
                  <div>
                    <span className="font-mono text-xs font-semibold uppercase tracking-wider text-accent">
                      Level {lvl.level}
                    </span>
                    <h2 className="font-serif text-xl font-semibold text-ink">{lvl.title}</h2>
                    <p className="text-xs text-ink-muted">{lvl.summary}</p>
                  </div>
                  <div className="flex items-center gap-3">
                    <span className="font-mono text-xs text-ink-muted">
                      {completedInLevel}/{levelProblems.length} solved ({pct}%)
                    </span>
                  </div>
                </div>

                <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
                  {topics.map((topic) => {
                    const probs = getProblemsByTopic(topic.id);
                    const readiness = computeNodeReadiness(
                      topic.id,
                      topic.prerequisites,
                      topicMasteryMap,
                    );
                    const isPrereq = prereqSet.has(topic.id);
                    const isDependent = dependentSet.has(topic.id);
                    const isDimmed =
                      hoveredTopicId !== null &&
                      hoveredTopicId !== topic.id &&
                      !isPrereq &&
                      !isDependent;

                    const highlightRing = isPrereq
                      ? 'border-warn ring-2 ring-warn/30'
                      : isDependent
                        ? 'border-success ring-2 ring-success/30'
                        : hoveredTopicId === topic.id
                          ? 'border-accent ring-2 ring-accent/25'
                          : 'border-border';

                    return (
                      <div
                        key={topic.id}
                        onMouseEnter={() => setHoveredTopicId(topic.id)}
                        onMouseLeave={() => setHoveredTopicId(null)}
                        className={`flex flex-col justify-between rounded-2xl border bg-surface p-4 transition ${highlightRing} ${
                          isDimmed ? 'opacity-55' : 'opacity-100'
                        }`}
                      >
                        <div className="space-y-2">
                          <div className="flex items-center justify-between gap-2">
                            <h3 className="font-serif text-base font-semibold text-ink">
                              {topic.title}
                            </h3>
                            <ReadinessBadge readiness={readiness} />
                          </div>
                          <p className="text-xs leading-relaxed text-ink-muted">{topic.summary}</p>

                          {topic.prerequisites.length > 0 && (
                            <div className="flex flex-wrap items-center gap-1 pt-0.5">
                              <span className="text-[10px] font-semibold uppercase tracking-wide text-ink-muted">
                                Prereqs:
                              </span>
                              {topic.prerequisites.map((pid) => {
                                const pTopic = BY_HAND_TOPIC_MAP.get(pid);
                                const pMastery = topicMasteryMap.get(pid) ?? 0;
                                return (
                                  <span
                                    key={pid}
                                    className={`rounded-md px-1.5 py-0.5 text-[10px] font-medium ${
                                      pMastery >= 50
                                        ? 'bg-success-soft text-success'
                                        : 'bg-surface-muted text-ink-muted'
                                    }`}
                                  >
                                    {pTopic?.title ?? pid}
                                  </span>
                                );
                              })}
                            </div>
                          )}
                        </div>

                        <div className="mt-4 space-y-1.5 border-t border-border pt-3">
                          {probs.map((prob) => {
                            const st = problemStateMap.get(prob.id);
                            const done = st?.status === 'completed';
                            const due = isDueForReview(st, now);
                            return (
                              <Link
                                key={prob.id}
                                to={`/by-hand/problem/${prob.id}`}
                                className="group flex items-center justify-between gap-2 rounded-lg px-2 py-1.5 text-xs transition hover:bg-surface-muted"
                              >
                                <div className="flex min-w-0 items-center gap-2">
                                  {done ? (
                                    <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-success" />
                                  ) : (
                                    <Circle className="h-3.5 w-3.5 shrink-0 text-ink-muted/60" />
                                  )}
                                  <span className="truncate font-medium text-ink group-hover:text-accent">
                                    {prob.title}
                                  </span>
                                </div>
                                <div className="flex shrink-0 items-center gap-1.5">
                                  {due && (
                                    <span className="rounded bg-mental px-1.5 py-0.5 text-[10px] font-semibold text-white">
                                      Due
                                    </span>
                                  )}
                                  {prob.generateVariant && (
                                    <span
                                      title="Supports fresh generated variants"
                                      className="text-accent"
                                    >
                                      <Sparkles className="h-3 w-3" />
                                    </span>
                                  )}
                                  <ArrowRight className="h-3 w-3 text-ink-muted opacity-0 transition group-hover:opacity-100" />
                                </div>
                              </Link>
                            );
                          })}

                          <div className="flex items-center gap-1 pt-2 font-mono text-[10px] text-ink-muted/80">
                            <FileCode2 className="h-3 w-3 shrink-0" />
                            <span className="truncate">{topic.courseworkPath}</span>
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
        <section className="overflow-hidden rounded-2xl border border-border bg-surface">
          <div className="divide-y divide-border">
            {filteredProblems.map((prob) => {
              const topic = BY_HAND_TOPIC_MAP.get(prob.topicId);
              const st = problemStateMap.get(prob.id);
              const done = st?.status === 'completed';
              return (
                <Link
                  key={prob.id}
                  to={`/by-hand/problem/${prob.id}`}
                  className="flex flex-wrap items-center justify-between gap-3 px-4 py-3.5 transition hover:bg-surface-muted/60"
                >
                  <div className="flex min-w-0 items-center gap-3">
                    {done ? (
                      <CheckCircle2 className="h-4 w-4 shrink-0 text-success" />
                    ) : (
                      <Circle className="h-4 w-4 shrink-0 text-ink-muted/50" />
                    )}
                    <div className="min-w-0">
                      <div className="font-medium text-ink">{prob.title}</div>
                      <div className="text-xs text-ink-muted">
                        Level {prob.level} · {topic?.title} ·{' '}
                        {prob.answer.kind === 'self-grade' ? 'Proof / Self-Graded' : 'Auto-Checked'}
                      </div>
                    </div>
                  </div>
                  <div className="flex items-center gap-2.5 text-xs text-ink-muted">
                    {st?.bestHintsUsed === 0 && (
                      <span className="rounded-full bg-success-soft px-2 py-0.5 font-medium text-success">
                        0 hints
                      </span>
                    )}
                    <span className="inline-flex items-center gap-1 font-mono">
                      <Clock className="h-3 w-3" />
                      {prob.estimatedMinutes}m
                    </span>
                    <span className="rounded-md bg-surface-muted px-2 py-0.5 capitalize">
                      {prob.difficulty}
                    </span>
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
