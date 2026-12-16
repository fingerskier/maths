import { describe, expect, it } from 'vitest';
import { computeNextSrs, computeNodeReadiness, isDueForReview } from './srs';

describe('srs', () => {
  it('progresses intervals cleanly on Good/Easy and resets on Again', () => {
    const t0 = 1_700_000_000_000;
    const s1 = computeNextSrs(undefined, 3, 0, 3, t0);
    expect(s1.repetitions).toBe(1);
    expect(s1.intervalDays).toBe(1);
    expect(s1.mastery).toBeGreaterThan(0);

    const s2 = computeNextSrs(s1, 3, 0, 3, t0);
    expect(s2.repetitions).toBe(2);
    expect(s2.intervalDays).toBe(6);

    const s3 = computeNextSrs(s2, 1, 2, 3, t0);
    expect(s3.repetitions).toBe(0);
    expect(s3.intervalDays).toBe(0.25);
  });

  it('rewards hint-free solves with higher mastery than heavy-hint solves', () => {
    const t0 = 1_700_000_000_000;
    const free = computeNextSrs(undefined, 4, 0, 3, t0);
    const hinted = computeNextSrs(undefined, 4, 3, 3, t0);
    expect(free.mastery).toBeGreaterThan(hinted.mastery);
    expect(free.intervalDays).toBeGreaterThan(hinted.intervalDays);
  });

  it('computes soft prerequisite readiness accurately', () => {
    const mastery = new Map<string, number>([
      ['a', 85],
      ['b', 20],
    ]);
    expect(computeNodeReadiness('a', [], mastery)).toBe('mastered');
    expect(computeNodeReadiness('b', ['a'], mastery)).toBe('in-progress');
    expect(computeNodeReadiness('c', ['a'], mastery)).toBe('recommended');
    expect(computeNodeReadiness('d', ['a', 'b'], mastery)).toBe('ready');
    expect(computeNodeReadiness('e', ['z'], mastery)).toBe('ahead');
  });

  it('flags items as due once nextReviewAt has passed', () => {
    expect(isDueForReview({ repetitions: 1, nextReviewAt: 1000 }, 2000)).toBe(true);
    expect(isDueForReview({ repetitions: 1, nextReviewAt: 3000 }, 2000)).toBe(false);
    expect(isDueForReview({ repetitions: 0, nextReviewAt: 1000 }, 2000)).toBe(false);
  });
});
