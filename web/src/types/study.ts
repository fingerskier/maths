export type Track = 'by-hand' | 'mental';

export type Difficulty = 'warmup' | 'standard' | 'stretch';

/** 1 = Again, 2 = Hard, 3 = Good, 4 = Easy */
export type SrsRating = 1 | 2 | 3 | 4;

export type StudyMode = 'guided' | 'strategy' | 'review';

export type CompletionOutcome = 'solved' | 'self-checked' | 'revealed';

export type AnswerSpec =
  | {
      kind: 'number';
      value: number;
      /** Absolute tolerance (defaults to 1e-6 for exact numbers) */
      tolerance?: number;
      /** Relative tolerance, e.g. 0.1 means within 10% (great for estimation/Fermi) */
      relativeTolerance?: number;
      /** Order-of-magnitude tolerance in factors, e.g. 3 means within factor of 3 */
      factorTolerance?: number;
      display: string;
      unit?: string;
      placeholder?: string;
    }
  | {
      kind: 'symbolic';
      expression: string;
      variables: string[];
      domain?: Record<string, [number, number]>;
      display: string;
      placeholder?: string;
    }
  | {
      kind: 'set';
      values: number[];
      tolerance?: number;
      display: string;
      placeholder?: string;
    }
  | {
      kind: 'vector';
      values: number[];
      tolerance?: number;
      display: string;
      placeholder?: string;
    }
  | {
      kind: 'exact';
      accepted: string[];
      display: string;
      placeholder?: string;
    }
  | {
      kind: 'self-grade';
      display: string;
      rubric: string[];
    };

export interface HintStep {
  title: string;
  body: string;
}

export interface SolutionStep {
  label?: string;
  content: string;
}

export type MentalLayerId = 1 | 2 | 3 | 4 | 5 | 6 | 7;

export type MentalCategory =
  | 'Number Fluency'
  | 'Primitive Transformations'
  | 'Algebraic Structure'
  | 'Exact Arithmetic'
  | 'Number Theory'
  | 'Approximation & Calculus'
  | 'Exponentials & Logs'
  | 'Applied & Quantitative'
  | 'Verification';

export interface MentalWorkedExample {
  problem: string;
  steps: string[];
  answer: string;
}

export interface MentalTechniqueGuide {
  pattern: string;
  transformation: string;
  whyItWorks: string;
  mentalFlow: string[];
  workingMemory: string;
  pitfalls: string[];
  verification: string;
  workedExamples: MentalWorkedExample[];
}

export interface GeneratedMentalProblem {
  instanceId: string;
  nodeId: string;
  difficulty: Difficulty;
  prompt: string;
  contextNote?: string;
  answer: AnswerSpec;
  hints: HintStep[];
  solutionSteps: SolutionStep[];
  alternativePaths?: { label: string; steps: string[] }[];
  verificationCheck: string;
  patternReveal: string;
}

export interface MentalNode {
  id: string;
  layer: MentalLayerId;
  category: MentalCategory;
  title: string;
  shortDescription: string;
  prerequisites: string[];
  guide: MentalTechniqueGuide;
  supportsStrategyMix: boolean;
  generate: (difficulty: Difficulty, rng: () => number) => GeneratedMentalProblem;
}

export type ByHandLevel = 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8;

export interface ByHandLevelInfo {
  level: ByHandLevel;
  title: string;
  shortTitle: string;
  summary: string;
}

export interface ByHandTopic {
  id: string;
  level: ByHandLevel;
  slug: string;
  title: string;
  summary: string;
  prerequisites: string[];
  courseworkPath: string;
}

export interface ByHandProblem {
  id: string;
  topicId: string;
  level: ByHandLevel;
  title: string;
  difficulty: Difficulty;
  estimatedMinutes: number;
  statement: string;
  answer: AnswerSpec;
  hints: HintStep[];
  solutionSteps: SolutionStep[];
  keyTakeaway: string;
  courseworkRef?: string;
  /** Optional parametric generator for endless fresh by-hand practice variants */
  generateVariant?: (rng: () => number) => Omit<ByHandProblem, 'generateVariant'>;
}
