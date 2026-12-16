import { useState } from 'react';
import { Link } from 'react-router';
import { useLiveQuery } from 'dexie-react-hooks';
import {
  ArrowRight,
  BookOpen,
  Brain,
  CheckCircle2,
  Flame,
  RotateCcw,
  Shuffle,
  Sparkles,
} from 'lucide-react';
import { db } from '../db/database';
import { computeStudyStreak, getPreferences } from '../db/studyActions';
import { BY_HAND_LEVELS, BY_HAND_PROBLEMS, BY_HAND_TOPICS } from '../data/byHand';
import { MENTAL_NODES } from '../data/mental';
import { computeNodeReadiness, isDueForReview } from '../lib/srs';
import { ReadinessBadge } from '../components/ReadinessBadge';

export function HubPage() {
  const data = useLiveQuery(async () => {
    const [completions, nodeProgress, problemStates, prefs] = await Promise.all([
      db.completions.orderBy('completedAt').reverse().toArray(),
      db.nodeProgress.toArray(),
      db.problemStates.toArray(),
      getPreferences(),
    ]);
    return { completions, nodeProgress, problemStates, prefs };
  }, []);

  const completions = data?.completions ?? [];
  const nodeProgress = data?.nodeProgress ?? [];
  const problemStates = data?.problemStates ?? [];
  const dailyGoal = data?.prefs.dailyGoal ?? 10;

  const [now] = useState(() => Date.now());
  const [startOfTodayMs] = useState(() => {
    const d = new Date();
    d.setHours(0, 0, 0, 0);
    return d.getTime();
  });
  const todayCount = completions.filter((c) => c.completedAt >= startOfTodayMs).length;
  const streak = computeStudyStreak(completions, now);

  const successful = completions.filter((c) => c.selfRating >= 2 && c.outcome !== 'revealed');
  const hintFreeCount = successful.filter((c) => c.hintsUsed === 0).length;
  const hintFreePct =
    successful.length > 0 ? Math.round((hintFreeCount / successful.length) * 100) : null;

  const progressMap = new Map(nodeProgress.map((n) => [n.nodeId, n]));
  const masteryMap = new Map(nodeProgress.map((n) => [n.nodeId, n.mastery]));
  const problemStateMap = new Map(problemStates.map((p) => [p.problemId, p]));

  const dueMental = nodeProgress.filter((n) => n.track === 'mental' && isDueForReview(n, now));
  const dueByHand = problemStates.filter((p) => p.track === 'by-hand' && isDueForReview(p, now));
  const totalDue = dueMental.length + dueByHand.length;

  const completedByHandCount = problemStates.filter((p) => p.status === 'completed').length;
  const masteredMentalCount = MENTAL_NODES.filter(
    (n) => (masteryMap.get(n.id) ?? 0) >= 80,
  ).length;

  // Recommended next Mental nodes (soft prerequisites satisfied, not yet mastered)
  const suggestedMental = MENTAL_NODES.filter((node) => {
    const r = computeNodeReadiness(node.id, node.prerequisites, masteryMap);
    return r === 'recommended' || r === 'in-progress';
  }).slice(0, 3);

  // Recommended next By-Hand problems (uncompleted problems in recommended/in-progress topics)
  const suggestedByHand = BY_HAND_PROBLEMS.filter((prob) => {
    const state = problemStateMap.get(prob.id);
    if (state?.status === 'completed') return false;
    const topic = BY_HAND_TOPICS.find((t) => t.id === prob.topicId);
    if (!topic) return false;
    const r = computeNodeReadiness(topic.id, topic.prerequisites, masteryMap);
    return r === 'recommended' || r === 'in-progress';
  }).slice(0, 3);

  return (
    <div className="space-y-8">
      {/* Calm editorial header */}
      <section className="flex flex-col justify-between gap-4 border-b border-border pb-6 md:flex-row md:items-end">
        <div className="space-y-1.5">
          <p className="text-xs font-semibold uppercase tracking-widest text-ink-muted">
            Guided Self-Study Studio
          </p>
          <h1 className="font-serif text-3xl font-semibold tracking-tight text-ink sm:text-4xl">
            Build mathematical fluency by hand and in your head.
          </h1>
          <p className="max-w-2xl text-sm text-ink-muted">
            Work through pen-and-paper proofs and derivations across 9 curriculum levels, or train
            system-agnostic mental transformations with progressive hints and spaced review.
          </p>
        </div>

        <div className="flex flex-wrap gap-2">
          <Link
            to="/mental/strategy"
            className="inline-flex items-center gap-2 rounded-xl bg-mental px-4 py-2.5 text-sm font-semibold text-white shadow-xs transition hover:opacity-90"
          >
            <Shuffle className="h-4 w-4" />
            <span>Strategy Mix</span>
          </Link>
          {totalDue > 0 && (
            <Link
              to="/review"
              className="inline-flex items-center gap-2 rounded-xl border border-border bg-surface px-4 py-2.5 text-sm font-semibold text-ink transition hover:border-ink/30"
            >
              <RotateCcw className="h-4 w-4 text-accent" />
              <span>Review {totalDue} Due</span>
            </Link>
          )}
        </div>
      </section>

      {/* Metrics row */}
      <section className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <div className="rounded-2xl border border-border bg-surface p-4">
          <div className="text-xs font-medium text-ink-muted">Today&apos;s Practice</div>
          <div className="mt-1 flex items-baseline gap-1.5">
            <span className="font-mono text-2xl font-bold text-ink">{todayCount}</span>
            <span className="text-xs text-ink-muted">/ {dailyGoal} goal</span>
          </div>
          <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-surface-muted">
            <div
              className="h-full rounded-full bg-accent transition-all"
              style={{ width: `${Math.min(100, Math.round((todayCount / dailyGoal) * 100))}%` }}
            />
          </div>
        </div>

        <div className="rounded-2xl border border-border bg-surface p-4">
          <div className="flex items-center justify-between text-xs font-medium text-ink-muted">
            <span>Study Streak</span>
            <Flame className="h-3.5 w-3.5 text-mental" />
          </div>
          <div className="mt-1 font-mono text-2xl font-bold text-ink">
            {streak} <span className="text-sm font-normal text-ink-muted">day{streak === 1 ? '' : 's'}</span>
          </div>
          <div className="mt-2 text-xs text-ink-muted">{completions.length} total sessions logged</div>
        </div>

        <div className="rounded-2xl border border-border bg-surface p-4">
          <div className="flex items-center justify-between text-xs font-medium text-ink-muted">
            <span>Due Reviews</span>
            <RotateCcw className="h-3.5 w-3.5 text-accent" />
          </div>
          <div className="mt-1 font-mono text-2xl font-bold text-ink">{totalDue}</div>
          <div className="mt-2 text-xs text-ink-muted">
            {dueByHand.length} by-hand · {dueMental.length} mental
          </div>
        </div>

        <div className="rounded-2xl border border-border bg-surface p-4">
          <div className="flex items-center justify-between text-xs font-medium text-ink-muted">
            <span>Hint-Free Solves</span>
            <CheckCircle2 className="h-3.5 w-3.5 text-success" />
          </div>
          <div className="mt-1 font-mono text-2xl font-bold text-ink">
            {hintFreePct !== null ? `${hintFreePct}%` : '—'}
          </div>
          <div className="mt-2 text-xs text-ink-muted">
            {successful.length > 0 ? `${hintFreeCount} of ${successful.length} solved unassisted` : 'Start a problem to track'}
          </div>
        </div>
      </section>

      {/* Two primary track cards */}
      <section className="grid gap-5 md:grid-cols-2">
        <div className="flex flex-col justify-between rounded-2xl border border-border bg-surface p-6 shadow-xs">
          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 rounded-full bg-accent-soft px-3 py-1 text-xs font-semibold text-accent">
                <BookOpen className="h-3.5 w-3.5" />
                Part I · By-Hand Mathematics
              </span>
              <span className="font-mono text-xs text-ink-muted">
                {completedByHandCount} / {BY_HAND_PROBLEMS.length} completed
              </span>
            </div>
            <h2 className="font-serif text-2xl font-semibold text-ink">
              Pen-and-Paper Curriculum (Levels 0–8)
            </h2>
            <p className="text-sm leading-relaxed text-ink-muted">
              Aligned with all {BY_HAND_LEVELS.length} coursework levels and {BY_HAND_TOPICS.length}{' '}
              topics — from logic proofs, number theory, and linear systems through calculus,
              optimization, probability, numerical analysis, and applied domains.
            </p>
            <ul className="space-y-1 text-xs text-ink-muted">
              <li>• Auto-checked numeric, fraction, vector, and symbolic answers</li>
              <li>• Proof rubrics, persisted scratchpad notes, and progressive hints</li>
              <li>• Fresh parametric variants on core drillable mechanics</li>
            </ul>
          </div>
          <div className="mt-6 flex items-center gap-3">
            <Link
              to="/by-hand"
              className="inline-flex items-center gap-2 rounded-xl bg-accent px-4 py-2.5 text-sm font-semibold text-white transition hover:opacity-90"
            >
              <span>Explore By-Hand Map</span>
              <ArrowRight className="h-4 w-4" />
            </Link>
          </div>
        </div>

        <div className="flex flex-col justify-between rounded-2xl border border-border bg-surface p-6 shadow-xs">
          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 rounded-full bg-mental-soft px-3 py-1 text-xs font-semibold text-mental">
                <Brain className="h-3.5 w-3.5" />
                Part II · Mental Mathematics
              </span>
              <span className="font-mono text-xs text-ink-muted">
                {masteredMentalCount} / {MENTAL_NODES.length} mastered
              </span>
            </div>
            <h2 className="font-serif text-2xl font-semibold text-ink">
              Structural Transformations &amp; Strategy
            </h2>
            <p className="text-sm leading-relaxed text-ink-muted">
              Seven progressive layers — from number fluency and primitive transformations through
              algebraic structure, mental calculus, exponentials, Fermi estimation, and unlabeled
              strategy recognition — taught purely by mathematical structure.
            </p>
            <ul className="space-y-1 text-xs text-ink-muted">
              <li>• System-agnostic guides with working-memory tips &amp; sanity checks</li>
              <li>• Infinite procedural problem generators across 3 difficulty tiers</li>
              <li>• Unlabeled Strategy Selection drills to train instant pattern recognition</li>
            </ul>
          </div>
          <div className="mt-6 flex flex-wrap items-center gap-2.5">
            <Link
              to="/mental"
              className="inline-flex items-center gap-2 rounded-xl bg-mental px-4 py-2.5 text-sm font-semibold text-white transition hover:opacity-90"
            >
              <span>Open Mental Map</span>
              <ArrowRight className="h-4 w-4" />
            </Link>
            <Link
              to="/mental/strategy"
              className="inline-flex items-center gap-2 rounded-xl border border-border bg-surface-muted px-4 py-2.5 text-sm font-semibold text-ink transition hover:border-ink/30"
            >
              <Sparkles className="h-4 w-4 text-mental" />
              <span>Unlabeled Mix</span>
            </Link>
          </div>
        </div>
      </section>

      {/* Recommended Next Steps */}
      <section className="grid gap-6 md:grid-cols-2">
        <div className="space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="font-serif text-lg font-semibold text-ink">Recommended By-Hand Next</h3>
            <Link to="/by-hand" className="text-xs font-medium text-accent hover:underline">
              All {BY_HAND_PROBLEMS.length} problems →
            </Link>
          </div>
          <div className="space-y-2.5">
            {suggestedByHand.map((prob) => {
              const topic = BY_HAND_TOPICS.find((t) => t.id === prob.topicId);
              return (
                <Link
                  key={prob.id}
                  to={`/by-hand/problem/${prob.id}`}
                  className="block rounded-xl border border-border bg-surface p-4 transition hover:border-accent/40 hover:shadow-xs"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-medium text-accent">
                      Level {prob.level} · {topic?.title}
                    </span>
                    <span className="font-mono text-xs text-ink-muted">~{prob.estimatedMinutes}m</span>
                  </div>
                  <div className="mt-1 font-medium text-ink">{prob.title}</div>
                </Link>
              );
            })}
          </div>
        </div>

        <div className="space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="font-serif text-lg font-semibold text-ink">Recommended Mental Next</h3>
            <Link to="/mental" className="text-xs font-medium text-mental hover:underline">
              All {MENTAL_NODES.length} nodes →
            </Link>
          </div>
          <div className="space-y-2.5">
            {suggestedMental.map((node) => {
              const prog = progressMap.get(node.id);
              const readiness = computeNodeReadiness(node.id, node.prerequisites, masteryMap);
              return (
                <Link
                  key={node.id}
                  to={`/mental/node/${node.id}`}
                  className="block rounded-xl border border-border bg-surface p-4 transition hover:border-mental/40 hover:shadow-xs"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-medium text-mental">
                      Layer {node.layer} · {node.category}
                    </span>
                    <ReadinessBadge readiness={readiness} />
                  </div>
                  <div className="mt-1 font-medium text-ink">{node.title}</div>
                  <div className="mt-1 flex items-center justify-between text-xs text-ink-muted">
                    <span className="truncate">{node.shortDescription}</span>
                    <span className="ml-2 shrink-0 font-mono">{prog?.mastery ?? 0}%</span>
                  </div>
                </Link>
              );
            })}
          </div>
        </div>
      </section>
    </div>
  );
}
