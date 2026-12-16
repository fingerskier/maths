import type { SrsRating } from '../types/study';

export interface SrsState {
  intervalDays: number;
  easeFactor: number;
  repetitions: number;
  nextReviewAt: number;
  mastery: number; // 0..100
}

const DAY_MS = 24 * 60 * 60 * 1000;

export function initialSrsState(now = Date.now()): SrsState {
  return {
    intervalDays: 0,
    easeFactor: 2.5,
    repetitions: 0,
    nextReviewAt: now,
    mastery: 0,
  };
}

/**
 * SM-2–inspired scheduling that also rewards hint-free mastery.
 * Rating: 1=Again, 2=Hard, 3=Good, 4=Easy.
 */
export function computeNextSrs(
  prev: SrsState | undefined,
  rating: SrsRating,
  hintsUsed: number,
  totalHints: number,
  now = Date.now(),
): SrsState {
  const current = prev ?? initialSrsState(now);
  const hintFraction = totalHints > 0 ? Math.min(1, hintsUsed / totalHints) : 0;

  let { intervalDays, easeFactor, repetitions, mastery } = current;

  if (rating === 1) {
    repetitions = 0;
    intervalDays = 0.25; // revisit in 6 hours
    easeFactor = Math.max(1.3, easeFactor - 0.2);
    mastery = Math.max(5, Math.round(mastery * 0.72));
  } else {
    const ratingQuality = rating === 2 ? 3 : rating === 3 ? 4 : 5;
    // Slight ease adjustment based on SM-2 formula
    const efDelta = 0.1 - (5 - ratingQuality) * (0.08 + (5 - ratingQuality) * 0.02);
    easeFactor = Math.max(1.3, Math.min(3.0, Number((easeFactor + efDelta).toFixed(2))));

    if (repetitions === 0) {
      intervalDays = rating === 2 ? 1 : rating === 4 ? 4 : 1;
    } else if (repetitions === 1) {
      intervalDays = rating === 2 ? 3 : rating === 4 ? 8 : 6;
    } else {
      const ratingMult = rating === 2 ? 0.8 : rating === 4 ? 1.25 : 1.0;
      intervalDays = Math.max(1, Math.round(intervalDays * easeFactor * ratingMult));
    }

    // If heavy hints were needed, dampen interval growth so recall gets reinforced sooner
    if (hintFraction > 0) {
      const penalty = 1 - hintFraction * 0.45;
      intervalDays = Math.max(1, Number((intervalDays * penalty).toFixed(1)));
    }

    repetitions += 1;

    // Mastery grows fastest on unassisted solves
    const baseGain = rating === 2 ? 14 : rating === 3 ? 24 : 32;
    const adjustedGain = Math.round(baseGain * (1 - hintFraction * 0.6));
    const masteryCap = hintsUsed === 0 ? 100 : Math.max(60, Math.round(92 - hintFraction * 30));
    mastery = Math.min(masteryCap, Math.max(mastery, Math.min(100, mastery + adjustedGain)));
  }

  return {
    intervalDays,
    easeFactor,
    repetitions,
    nextReviewAt: now + Math.round(intervalDays * DAY_MS),
    mastery,
  };
}

export function isDueForReview(
  state: Pick<SrsState, 'nextReviewAt' | 'repetitions'> | undefined,
  now = Date.now(),
): boolean {
  if (!state || state.repetitions === 0) return false;
  return state.nextReviewAt <= now;
}

export type NodeReadiness = 'mastered' | 'in-progress' | 'recommended' | 'ready' | 'ahead';

export function computeNodeReadiness(
  nodeId: string,
  prerequisites: readonly string[],
  masteryById: ReadonlyMap<string, number>,
): NodeReadiness {
  const selfMastery = masteryById.get(nodeId) ?? 0;
  if (selfMastery >= 80) return 'mastered';
  if (selfMastery > 0) return 'in-progress';

  if (prerequisites.length === 0) {
    return 'recommended';
  }

  const prereqMasteries = prerequisites.map((id) => masteryById.get(id) ?? 0);
  const allStrong = prereqMasteries.every((m) => m >= 50);
  const anyStarted = prereqMasteries.some((m) => m > 0);

  if (allStrong) return 'recommended';
  if (anyStarted) return 'ready';
  return 'ahead';
}

export function formatInterval(days: number): string {
  if (days < 1) {
    const hours = Math.max(1, Math.round(days * 24));
    return `${hours}h`;
  }
  if (days < 30) {
    const rounded = Math.round(days);
    return `${rounded}d`;
  }
  const months = (days / 30).toFixed(1).replace(/\.0$/, '');
  return `${months}mo`;
}
