import { afterEach, describe, expect, it } from 'vitest';
import { MathsStudyDB } from './database';
import {
  computeStudyStreak,
  exportStudyData,
  importStudyData,
  recordCompletion,
  saveProblemScratchpad,
} from './studyActions';

describe('Dexie persistence & studyActions', () => {
  const dbs: MathsStudyDB[] = [];

  const createTestDb = () => {
    const instance = new MathsStudyDB(`TestMathsDB_${Math.random().toString(36).slice(2)}`, false);
    dbs.push(instance);
    return instance;
  };

  afterEach(async () => {
    while (dbs.length > 0) {
      const instance = dbs.pop()!;
      await instance.delete();
    }
  });

  it('records mental and by-hand completions, updates SRS, and preserves scratchpads', async () => {
    const testDb = createTestDb();
    const t0 = new Date('2026-12-16T12:00:00Z').getTime();

    await saveProblemScratchpad('bh-0-alg-poly-div', 'bh-basic-algebra', 'Checked P(1)=0 on p.14', testDb);
    const saved = await testDb.problemStates.get('bh-0-alg-poly-div');
    expect(saved?.scratchpad).toBe('Checked P(1)=0 on p.14');

    const res = await recordCompletion(
      {
        problemId: 'bh-0-alg-poly-div',
        track: 'by-hand',
        nodeId: 'bh-basic-algebra',
        mode: 'guided',
        outcome: 'solved',
        hintsUsed: 0,
        totalHints: 3,
        elapsedMs: 120_000,
        selfRating: 3,
        now: t0,
      },
      testDb,
    );

    expect(res.nodeProgress.solvedCount).toBe(1);
    expect(res.nodeProgress.hintFreeCount).toBe(1);
    const probAfter = await testDb.problemStates.get('bh-0-alg-poly-div');
    expect(probAfter?.status).toBe('completed');
    expect(probAfter?.scratchpad).toBe('Checked P(1)=0 on p.14');
    expect(probAfter?.bestHintsUsed).toBe(0);

    // Export and import into a clean DB
    const backup = await exportStudyData(testDb);
    const cloneDb = createTestDb();
    const importStats = await importStudyData(backup, cloneDb);
    expect(importStats.importedCompletions).toBe(1);
    expect(importStats.importedProblems).toBe(1);
  });

  it('computes multi-day study streaks accurately', () => {
    const day = 24 * 60 * 60 * 1000;
    const now = new Date('2026-12-16T15:00:00Z').getTime();
    const base = {
      id: 'c',
      problemId: 'p',
      track: 'mental' as const,
      nodeId: 'm-complements',
      mode: 'guided' as const,
      outcome: 'solved' as const,
      hintsUsed: 0,
      totalHints: 3,
      elapsedMs: 5000,
      selfRating: 3 as const,
    };

    const streak = computeStudyStreak(
      [
        { ...base, id: '1', completedAt: now },
        { ...base, id: '2', completedAt: now - day },
        { ...base, id: '3', completedAt: now - 2 * day },
        { ...base, id: '4', completedAt: now - 5 * day },
      ],
      now,
    );
    expect(streak).toBe(3);
  });
});
