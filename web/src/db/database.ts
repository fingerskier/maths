import Dexie, { type EntityTable } from 'dexie';
import dexieCloud from 'dexie-cloud-addon';
import type { CompletionOutcome, SrsRating, StudyMode, Track } from '../types/study';

export interface CompletionRecord {
  id: string;
  problemId: string;
  track: Track;
  nodeId: string;
  mode: StudyMode;
  outcome: CompletionOutcome;
  hintsUsed: number;
  totalHints: number;
  elapsedMs: number;
  selfRating: SrsRating;
  completedAt: number;
  promptSnapshot?: string;
  userAnswer?: string;
}

export interface NodeProgressRecord {
  nodeId: string;
  track: Track;
  mastery: number;
  solvedCount: number;
  hintFreeCount: number;
  intervalDays: number;
  easeFactor: number;
  repetitions: number;
  nextReviewAt: number;
  lastPracticedAt: number;
  updatedAt: number;
}

export interface ProblemStateRecord {
  problemId: string;
  track: Track;
  nodeId: string;
  status: 'unseen' | 'in-progress' | 'completed';
  hintsUsed: number;
  bestHintsUsed: number | null;
  attempts: number;
  lastOutcome: CompletionOutcome | null;
  scratchpad: string;
  intervalDays: number;
  easeFactor: number;
  repetitions: number;
  nextReviewAt: number;
  mastery: number;
  lastAttemptAt: number;
}

export interface SettingRecord {
  key: string;
  value: string;
}

export class MathsStudyDB extends Dexie {
  completions!: EntityTable<CompletionRecord, 'id'>;
  nodeProgress!: EntityTable<NodeProgressRecord, 'nodeId'>;
  problemStates!: EntityTable<ProblemStateRecord, 'problemId'>;
  settings!: EntityTable<SettingRecord, 'key'>;

  constructor(name = 'MathsStudyStudioDB', enableCloudAddon = true) {
    super(name, enableCloudAddon ? { addons: [dexieCloud] } : undefined);

    const completionsSchema = enableCloudAddon
      ? '@id, problemId, track, nodeId, completedAt, mode'
      : 'id, problemId, track, nodeId, completedAt, mode';

    this.version(1).stores({
      completions: completionsSchema,
      nodeProgress: 'nodeId, track, nextReviewAt, mastery, updatedAt',
      problemStates: 'problemId, track, nodeId, status, nextReviewAt, lastAttemptAt',
      settings: 'key',
    });
  }
}

export const CLOUD_URL = (import.meta.env.VITE_DEXIE_CLOUD_URL ?? '').trim();
export const IS_CLOUD_CONFIGURED = CLOUD_URL.length > 0;

export const db = new MathsStudyDB('MathsStudyStudioDB', IS_CLOUD_CONFIGURED);

if (IS_CLOUD_CONFIGURED) {
  db.cloud.configure({
    databaseUrl: CLOUD_URL,
    requireAuth: false,
    tryUseServiceWorker: false,
  });
}

export interface CloudSyncSnapshot {
  configured: boolean;
  url: string;
  status: string;
  userId?: string;
  email?: string;
  isLoggedIn: boolean;
}

export function getCloudSyncSnapshot(): CloudSyncSnapshot {
  if (!IS_CLOUD_CONFIGURED) {
    return {
      configured: false,
      url: '',
      status: 'local-only',
      isLoggedIn: false,
    };
  }
  const user = db.cloud.currentUser.value;
  const syncState = db.cloud.syncState.value;
  return {
    configured: true,
    url: CLOUD_URL,
    status: syncState?.phase ?? 'initial',
    userId: user?.userId,
    email: user?.email,
    isLoggedIn: Boolean(user?.isLoggedIn),
  };
}
