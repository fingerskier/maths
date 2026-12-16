import { useState } from 'react';
import { Link } from 'react-router';
import { useLiveQuery } from 'dexie-react-hooks';
import { ArrowRight, BookOpen, Brain, CalendarClock, CheckCircle2, RotateCcw } from 'lucide-react';
import { db } from '../db/database';
import { getByHandProblem, getByHandTopic } from '../data/byHand';
import { getMentalNode } from '../data/mental';
import { isDueForReview } from '../lib/srs';

interface DueItem {
  id: string;
  track: 'by-hand' | 'mental';
  title: string;
  subtitle: string;
  mastery: number;
  nextReviewAt: number;
  to: string;
}

export function ReviewPage() {
  const data = useLiveQuery(async () => {
    const [nodes, probs] = await Promise.all([
      db.nodeProgress.where('track').equals('mental').toArray(),
      db.problemStates.where('track').equals('by-hand').toArray(),
    ]);
    return { nodes, probs };
  }, []);

  const [now] = useState(() => Date.now());
  const dueItems: DueItem[] = [];
  const upcomingItems: DueItem[] = [];

  for (const n of data?.nodes ?? []) {
    const meta = getMentalNode(n.nodeId);
    if (!meta || n.repetitions === 0) continue;
    const item: DueItem = {
      id: n.nodeId,
      track: 'mental',
      title: meta.title,
      subtitle: `Layer ${meta.layer} · ${meta.category}`,
      mastery: n.mastery,
      nextReviewAt: n.nextReviewAt,
      to: `/mental/node/${meta.id}?mode=review`,
    };
    if (isDueForReview(n, now)) dueItems.push(item);
    else upcomingItems.push(item);
  }

  for (const p of data?.probs ?? []) {
    const meta = getByHandProblem(p.problemId);
    if (!meta || p.repetitions === 0) continue;
    const topic = getByHandTopic(meta.topicId);
    const item: DueItem = {
      id: p.problemId,
      track: 'by-hand',
      title: meta.title,
      subtitle: `Level ${meta.level} · ${topic?.title ?? ''}`,
      mastery: p.mastery,
      nextReviewAt: p.nextReviewAt,
      to: `/by-hand/problem/${meta.id}?mode=review`,
    };
    if (isDueForReview(p, now)) dueItems.push(item);
    else upcomingItems.push(item);
  }

  dueItems.sort((a, b) => a.nextReviewAt - b.nextReviewAt);
  upcomingItems.sort((a, b) => a.nextReviewAt - b.nextReviewAt);

  const formatRelative = (ts: number) => {
    const diffHours = Math.round((ts - now) / (1000 * 60 * 60));
    if (diffHours <= -24) return `${Math.abs(Math.round(diffHours / 24))}d overdue`;
    if (diffHours < 0) return `${Math.abs(diffHours)}h overdue`;
    if (diffHours < 24) return `in ${Math.max(1, diffHours)}h`;
    return `in ${Math.round(diffHours / 24)}d`;
  };

  return (
    <div className="mx-auto max-w-4xl space-y-8">
      <section className="flex flex-wrap items-end justify-between gap-4 border-b border-border pb-6">
        <div className="space-y-1.5">
          <p className="text-xs font-semibold uppercase tracking-widest text-ink-muted">
            Spaced Repetition Queue
          </p>
          <h1 className="font-serif text-3xl font-semibold text-ink">Due for Review</h1>
          <p className="text-sm text-ink-muted">
            Completed by-hand problems and practiced mental transformations resurface right before
            memory fades, weighted by hint independence.
          </p>
        </div>

        {dueItems.length > 0 && (
          <Link
            to={dueItems[0].to}
            className="inline-flex items-center gap-2 rounded-xl bg-ink px-4 py-2.5 text-sm font-semibold text-paper transition hover:opacity-90"
          >
            <RotateCcw className="h-4 w-4" />
            <span>Start Next Review</span>
          </Link>
        )}
      </section>

      {dueItems.length === 0 ? (
        <div className="rounded-2xl border border-border bg-surface p-8 text-center">
          <CheckCircle2 className="mx-auto h-10 w-10 text-success" />
          <h2 className="mt-3 font-serif text-xl font-semibold text-ink">All caught up!</h2>
          <p className="mx-auto mt-1 max-w-md text-sm text-ink-muted">
            No items are due right now. Practice a new mental transformation, try an unlabeled
            Strategy Mix, or work a fresh pen-and-paper problem to grow your review queue.
          </p>
          <div className="mt-5 flex flex-wrap justify-center gap-2.5">
            <Link
              to="/mental/strategy"
              className="rounded-xl bg-mental px-4 py-2 text-sm font-semibold text-white"
            >
              Strategy Mix
            </Link>
            <Link
              to="/by-hand"
              className="rounded-xl bg-accent px-4 py-2 text-sm font-semibold text-white"
            >
              By-Hand Map
            </Link>
          </div>
        </div>
      ) : (
        <section className="space-y-3">
          {dueItems.map((item) => (
            <Link
              key={`${item.track}-${item.id}`}
              to={item.to}
              className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-border bg-surface p-4 transition hover:border-ink/30 hover:shadow-xs"
            >
              <div className="flex items-center gap-3">
                <span
                  className={`flex h-9 w-9 items-center justify-center rounded-xl ${
                    item.track === 'mental'
                      ? 'bg-mental-soft text-mental'
                      : 'bg-accent-soft text-accent'
                  }`}
                >
                  {item.track === 'mental' ? (
                    <Brain className="h-4 w-4" />
                  ) : (
                    <BookOpen className="h-4 w-4" />
                  )}
                </span>
                <div>
                  <div className="font-medium text-ink">{item.title}</div>
                  <div className="text-xs text-ink-muted">{item.subtitle}</div>
                </div>
              </div>
              <div className="flex items-center gap-3">
                <span className="rounded-full bg-mental-soft px-2.5 py-0.5 font-mono text-xs font-medium text-mental">
                  {formatRelative(item.nextReviewAt)}
                </span>
                <span className="font-mono text-xs text-ink-muted">{item.mastery}%</span>
                <ArrowRight className="h-4 w-4 text-ink-muted" />
              </div>
            </Link>
          ))}
        </section>
      )}

      {upcomingItems.length > 0 && (
        <section className="space-y-3">
          <div className="flex items-center gap-2 text-sm font-semibold text-ink">
            <CalendarClock className="h-4 w-4 text-ink-muted" />
            <span>Scheduled Upcoming ({upcomingItems.length})</span>
          </div>
          <div className="divide-y divide-border overflow-hidden rounded-2xl border border-border bg-surface">
            {upcomingItems.slice(0, 12).map((item) => (
              <Link
                key={`${item.track}-${item.id}`}
                to={item.to}
                className="flex items-center justify-between gap-3 px-4 py-3 text-sm transition hover:bg-surface-muted/50"
              >
                <div className="min-w-0">
                  <div className="truncate font-medium text-ink">{item.title}</div>
                  <div className="text-xs text-ink-muted">{item.subtitle}</div>
                </div>
                <div className="flex shrink-0 items-center gap-3 font-mono text-xs text-ink-muted">
                  <span>{formatRelative(item.nextReviewAt)}</span>
                  <span>{item.mastery}%</span>
                </div>
              </Link>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
