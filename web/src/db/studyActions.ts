import {
  db,
  type CompletionRecord,
  type MathsStudyDB,
  type NodeProgressRecord,
  type ProblemStateRecord,
  type SettingRecord,
} from './database';
import { computeNextSrs } from '../lib/srs';
import { uid } from '../lib/rng';
import type { CompletionOutcome, SrsRating, StudyMode, Track } from '../types/study';

export interface StudyPreferences {
  theme: 'light' | 'dark';
  timerEnabled: boolean;
  showTimerWhileSolving: boolean;
  dailyGoal: number;
}

export const DEFAULT_PREFERENCES: StudyPreferences = {
  theme: 'light',
  timerEnabled: true,
  showTimerWhileSolving: false,
  dailyGoal: 10,
};

export interface RecordCompletionInput {
  problemId: string;
  track: Track;
  nodeId: string;
  mode: StudyMode;
  outcome: CompletionOutcome;
  hintsUsed: number;
  totalHints: number;
  elapsedMs: number;
  selfRating: SrsRating;
  promptSnapshot?: string;
  userAnswer?: string;
  now?: number;
}

export async function recordCompletion(
  input: RecordCompletionInput,
  database: MathsStudyDB = db,
): Promise<{ completion: CompletionRecord; nodeProgress: NodeProgressRecord }> {
  const now = input.now ?? Date.now();
  const completion: CompletionRecord = {
    id: uid('cmp'),
    problemId: input.problemId,
    track: input.track,
    nodeId: input.nodeId,
    mode: input.mode,
    outcome: input.outcome,
    hintsUsed: input.hintsUsed,
    totalHints: input.totalHints,
    elapsedMs: Math.max(0, Math.round(input.elapsedMs)),
    selfRating: input.selfRating,
    completedAt: now,
    promptSnapshot: input.promptSnapshot,
    userAnswer: input.userAnswer,
  };

  let updatedNode!: NodeProgressRecord;

  await database.transaction(
    'rw',
    database.completions,
    database.nodeProgress,
    database.problemStates,
    async () => {
      await database.completions.put(completion);

      const prevNode = await database.nodeProgress.get(input.nodeId);
      const nextNodeSrs = computeNextSrs(
        prevNode
          ? {
              intervalDays: prevNode.intervalDays,
              easeFactor: prevNode.easeFactor,
              repetitions: prevNode.repetitions,
              nextReviewAt: prevNode.nextReviewAt,
              mastery: prevNode.mastery,
            }
          : undefined,
        input.selfRating,
        input.hintsUsed,
        input.totalHints,
        now,
      );

      const isSuccessful = input.selfRating >= 2 && input.outcome !== 'revealed';
      updatedNode = {
        nodeId: input.nodeId,
        track: input.track,
        mastery: nextNodeSrs.mastery,
        solvedCount: (prevNode?.solvedCount ?? 0) + (isSuccessful ? 1 : 0),
        hintFreeCount:
          (prevNode?.hintFreeCount ?? 0) + (isSuccessful && input.hintsUsed === 0 ? 1 : 0),
        intervalDays: nextNodeSrs.intervalDays,
        easeFactor: nextNodeSrs.easeFactor,
        repetitions: nextNodeSrs.repetitions,
        nextReviewAt: nextNodeSrs.nextReviewAt,
        lastPracticedAt: now,
        updatedAt: now,
      };
      await database.nodeProgress.put(updatedNode);

      if (input.track === 'by-hand') {
        const prevProblem = await database.problemStates.get(input.problemId);
        const nextProbSrs = computeNextSrs(
          prevProblem
            ? {
                intervalDays: prevProblem.intervalDays,
                easeFactor: prevProblem.easeFactor,
                repetitions: prevProblem.repetitions,
                nextReviewAt: prevProblem.nextReviewAt,
                mastery: prevProblem.mastery,
              }
            : undefined,
          input.selfRating,
          input.hintsUsed,
          input.totalHints,
          now,
        );

        const prevBest = prevProblem?.bestHintsUsed ?? null;
        const bestHintsUsed =
          isSuccessful
            ? prevBest === null
              ? input.hintsUsed
              : Math.min(prevBest, input.hintsUsed)
            : prevBest;

        const nextProblem: ProblemStateRecord = {
          problemId: input.problemId,
          track: 'by-hand',
          nodeId: input.nodeId,
          status: input.selfRating >= 2 ? 'completed' : 'in-progress',
          hintsUsed: input.hintsUsed,
          bestHintsUsed,
          attempts: (prevProblem?.attempts ?? 0) + 1,
          lastOutcome: input.outcome,
          scratchpad: prevProblem?.scratchpad ?? '',
          intervalDays: nextProbSrs.intervalDays,
          easeFactor: nextProbSrs.easeFactor,
          repetitions: nextProbSrs.repetitions,
          nextReviewAt: nextProbSrs.nextReviewAt,
          mastery: nextProbSrs.mastery,
          lastAttemptAt: now,
        };
        await database.problemStates.put(nextProblem);
      }
    },
  );

  return { completion, nodeProgress: updatedNode };
}

export async function saveProblemScratchpad(
  problemId: string,
  nodeId: string,
  scratchpad: string,
  database: MathsStudyDB = db,
): Promise<void> {
  const existing = await database.problemStates.get(problemId);
  const now = Date.now();
  if (existing) {
    await database.problemStates.put({
      ...existing,
      scratchpad,
      status: existing.status === 'unseen' ? 'in-progress' : existing.status,
      lastAttemptAt: now,
    });
  } else {
    await database.problemStates.put({
      problemId,
      track: 'by-hand',
      nodeId,
      status: 'in-progress',
      hintsUsed: 0,
      bestHintsUsed: null,
      attempts: 0,
      lastOutcome: null,
      scratchpad,
      intervalDays: 0,
      easeFactor: 2.5,
      repetitions: 0,
      nextReviewAt: now,
      mastery: 0,
      lastAttemptAt: now,
    });
  }
}

export async function getPreferences(database: MathsStudyDB = db): Promise<StudyPreferences> {
  const rows = await database.settings.toArray();
  const map = new Map(rows.map((r) => [r.key, r.value]));
  return {
    theme: map.get('theme') === 'dark' ? 'dark' : 'light',
    timerEnabled: map.get('timerEnabled') !== 'false',
    showTimerWhileSolving: map.get('showTimerWhileSolving') === 'true',
    dailyGoal: Math.max(1, Number(map.get('dailyGoal') ?? DEFAULT_PREFERENCES.dailyGoal) || 10),
  };
}

export async function setPreference<K extends keyof StudyPreferences>(
  key: K,
  value: StudyPreferences[K],
  database: MathsStudyDB = db,
): Promise<void> {
  await database.settings.put({ key, value: String(value) });
}

export function computeStudyStreak(completions: readonly CompletionRecord[], now = Date.now()): number {
  if (completions.length === 0) return 0;
  const toDayKey = (ts: number) => {
    const d = new Date(ts);
    return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
  };
  const days = new Set(completions.map((c) => toDayKey(c.completedAt)));

  let streak = 0;
  const cursor = new Date(now);
  cursor.setHours(12, 0, 0, 0);

  // If nothing completed today yet, start checking from yesterday
  if (!days.has(toDayKey(cursor.getTime()))) {
    cursor.setDate(cursor.getDate() - 1);
  }

  while (days.has(toDayKey(cursor.getTime()))) {
    streak++;
    cursor.setDate(cursor.getDate() - 1);
  }

  return streak;
}

export interface StudyBackupPayload {
  version: 1;
  exportedAt: string;
  completions: CompletionRecord[];
  nodeProgress: NodeProgressRecord[];
  problemStates: ProblemStateRecord[];
  settings: SettingRecord[];
}

export async function exportStudyData(database: MathsStudyDB = db): Promise<StudyBackupPayload> {
  const [completions, nodeProgress, problemStates, settings] = await Promise.all([
    database.completions.toArray(),
    database.nodeProgress.toArray(),
    database.problemStates.toArray(),
    database.settings.toArray(),
  ]);
  return {
    version: 1,
    exportedAt: new Date().toISOString(),
    completions,
    nodeProgress,
    problemStates,
    settings,
  };
}

export async function importStudyData(
  payload: StudyBackupPayload,
  database: MathsStudyDB = db,
): Promise<{ importedCompletions: number; importedNodes: number; importedProblems: number }> {
  if (!payload || payload.version !== 1 || !Array.isArray(payload.completions)) {
    throw new Error('Invalid backup file format.');
  }

  await database.transaction(
    'rw',
    database.completions,
    database.nodeProgress,
    database.problemStates,
    database.settings,
    async () => {
      if (payload.completions.length > 0) await database.completions.bulkPut(payload.completions);
      if (Array.isArray(payload.nodeProgress) && payload.nodeProgress.length > 0) {
        await database.nodeProgress.bulkPut(payload.nodeProgress);
      }
      if (Array.isArray(payload.problemStates) && payload.problemStates.length > 0) {
        await database.problemStates.bulkPut(payload.problemStates);
      }
      if (Array.isArray(payload.settings) && payload.settings.length > 0) {
        await database.settings.bulkPut(payload.settings);
      }
    },
  );

  return {
    importedCompletions: payload.completions.length,
    importedNodes: payload.nodeProgress?.length ?? 0,
    importedProblems: payload.problemStates?.length ?? 0,
  };
}
