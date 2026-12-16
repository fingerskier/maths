import { describe, expect, it } from 'vitest';
import {
  generateStrategyMixProblem,
  MENTAL_NODES,
  MENTAL_NODE_MAP,
} from './mental';
import {
  BY_HAND_LEVELS,
  BY_HAND_PROBLEMS,
  BY_HAND_TOPICS,
  BY_HAND_TOPIC_MAP,
  getProblemsByTopic,
} from './byHand';
import { createRng } from '../lib/rng';
import { checkAnswer } from '../lib/mathEval';
import type { Difficulty } from '../types/study';

const FORBIDDEN_SYSTEM_NAMES = [
  'vedic',
  'trachtenberg',
  'soroban',
  'anzan',
  'arthur benjamin',
  'mathemagics',
  'russian peasant',
  'egyptian multiplication',
  'handley',
  'doerfler',
  'mahajan',
];

function assertAcyclic(nodes: readonly { id: string; prerequisites: readonly string[] }[]) {
  const byId = new Map(nodes.map((n) => [n.id, n]));
  const state = new Map<string, 0 | 1 | 2>();

  const dfs = (id: string) => {
    state.set(id, 1);
    const node = byId.get(id);
    expect(node).toBeDefined();
    for (const pre of node!.prerequisites) {
      expect(byId.has(pre)).toBe(true);
      const st = state.get(pre) ?? 0;
      expect(st).not.toBe(1); // no cycle
      if (st === 0) dfs(pre);
    }
    state.set(id, 2);
  };

  for (const n of nodes) {
    if ((state.get(n.id) ?? 0) === 0) dfs(n.id);
  }
}

describe('Mental Maths curriculum & generators', () => {
  it('forms a valid acyclic prerequisite graph across all 21 nodes', () => {
    expect(MENTAL_NODES.length).toBeGreaterThanOrEqual(20);
    assertAcyclic(MENTAL_NODES);
  });

  it('contains zero branded school/system names in any guide or generated problem', () => {
    const rng = createRng(1337);
    const diffs: Difficulty[] = ['warmup', 'standard', 'stretch'];

    for (const node of MENTAL_NODES) {
      const guideText = JSON.stringify({
        title: node.title,
        shortDescription: node.shortDescription,
        guide: node.guide,
      }).toLowerCase();

      for (const forbidden of FORBIDDEN_SYSTEM_NAMES) {
        expect(guideText).not.toContain(forbidden);
      }

      for (const diff of diffs) {
        for (let i = 0; i < 3; i++) {
          const prob = node.generate(diff, rng);
          expect(prob.hints.length).toBeGreaterThanOrEqual(2);
          expect(prob.solutionSteps.length).toBeGreaterThanOrEqual(1);

          const probText = JSON.stringify(prob).toLowerCase();
          for (const forbidden of FORBIDDEN_SYSTEM_NAMES) {
            expect(probText).not.toContain(forbidden);
          }

          // Verify generated reference answer passes checkAnswer!
          if (prob.answer.kind === 'number') {
            expect(checkAnswer(String(prob.answer.value), prob.answer).correct).toBe(true);
          } else if (prob.answer.kind === 'exact') {
            expect(checkAnswer(prob.answer.accepted[0], prob.answer).correct).toBe(true);
          }
        }
      }
    }
  });

  it('generates valid Strategy Selection mix problems across requested layers', () => {
    const rng = createRng(9001);
    for (let i = 0; i < 15; i++) {
      const prob = generateStrategyMixProblem('standard', rng, [2, 3, 5]);
      const node = MENTAL_NODE_MAP.get(prob.nodeId);
      expect(node).toBeDefined();
      expect([2, 3, 5]).toContain(node!.layer);
    }
  });
});

describe('By-Hand curriculum (Levels 0–8)', () => {
  it('covers all 9 levels and all 28 coursework topics with valid DAG prerequisites', () => {
    expect(BY_HAND_LEVELS.length).toBe(9);
    expect(BY_HAND_TOPICS.length).toBe(28);
    assertAcyclic(BY_HAND_TOPICS);

    for (const topic of BY_HAND_TOPICS) {
      expect(getProblemsByTopic(topic.id).length).toBeGreaterThanOrEqual(1);
    }
  });

  it('verifies every curated problem and parametric variant against mathEval', () => {
    const rng = createRng(777);
    for (const prob of BY_HAND_PROBLEMS) {
      expect(BY_HAND_TOPIC_MAP.has(prob.topicId)).toBe(true);
      expect(prob.hints.length).toBeGreaterThanOrEqual(2);
      expect(prob.solutionSteps.length).toBeGreaterThanOrEqual(1);

      if (prob.answer.kind === 'number') {
        expect(checkAnswer(String(prob.answer.value), prob.answer).correct).toBe(true);
      } else if (prob.answer.kind === 'symbolic') {
        expect(checkAnswer(prob.answer.expression, prob.answer).correct).toBe(true);
      } else if (prob.answer.kind === 'vector') {
        expect(checkAnswer(`(${prob.answer.values.join(', ')})`, prob.answer).correct).toBe(true);
      } else if (prob.answer.kind === 'set') {
        expect(checkAnswer(prob.answer.values.join(', '), prob.answer).correct).toBe(true);
      }

      if (prob.generateVariant) {
        for (let k = 0; k < 3; k++) {
          const variant = prob.generateVariant(rng);
          if (variant.answer.kind === 'number') {
            expect(checkAnswer(String(variant.answer.value), variant.answer).correct).toBe(true);
          } else if (variant.answer.kind === 'vector') {
            expect(checkAnswer(`(${variant.answer.values.join(', ')})`, variant.answer).correct).toBe(true);
          }
        }
      }
    }
  });
});
