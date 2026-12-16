import type { ByHandLevel, ByHandProblem, ByHandTopic } from '../../types/study';
import { BY_HAND_LEVELS, BY_HAND_TOPICS } from './topics';
import { FOUNDATIONS_AND_DISCRETE_PROBLEMS } from './problemsFoundations';
import { ANALYSIS_OPT_PROB_PROBLEMS } from './problemsAnalysisOpt';
import { ADVANCED_BY_HAND_PROBLEMS } from './problemsAdvanced';

export { BY_HAND_LEVELS, BY_HAND_TOPICS };

export const BY_HAND_PROBLEMS: readonly ByHandProblem[] = [
  ...FOUNDATIONS_AND_DISCRETE_PROBLEMS,
  ...ANALYSIS_OPT_PROB_PROBLEMS,
  ...ADVANCED_BY_HAND_PROBLEMS,
];

export const BY_HAND_TOPIC_MAP: ReadonlyMap<string, ByHandTopic> = new Map(
  BY_HAND_TOPICS.map((t) => [t.id, t]),
);

export const BY_HAND_PROBLEM_MAP: ReadonlyMap<string, ByHandProblem> = new Map(
  BY_HAND_PROBLEMS.map((p) => [p.id, p]),
);

export function getTopicsByLevel(level: ByHandLevel): ByHandTopic[] {
  return BY_HAND_TOPICS.filter((t) => t.level === level);
}

export function getProblemsByTopic(topicId: string): ByHandProblem[] {
  return BY_HAND_PROBLEMS.filter((p) => p.topicId === topicId);
}

export function getByHandProblem(id: string): ByHandProblem | undefined {
  return BY_HAND_PROBLEM_MAP.get(id);
}

export function getByHandTopic(id: string): ByHandTopic | undefined {
  return BY_HAND_TOPIC_MAP.get(id);
}
