import type { MentalLayerId } from '../../types/study';

export interface MentalLayerInfo {
  id: MentalLayerId;
  title: string;
  subtitle: string;
  description: string;
}

export const MENTAL_LAYERS: readonly MentalLayerInfo[] = [
  {
    id: 1,
    title: 'Memorized Fluency',
    subtitle: 'Instant anchors that free working memory',
    description:
      'Build effortless retrieval for complements, squares, cubes, powers of two, and clean fraction–decimal–percent bridges.',
  },
  {
    id: 2,
    title: 'Primitive Transformations',
    subtitle: 'Turn awkward operands into cognitively cheap ones',
    description:
      'Master the core moves behind almost all mental arithmetic: rounding with compensation, decomposition, doubling/halving, and factored division.',
  },
  {
    id: 3,
    title: 'Algebraic Structure',
    subtitle: 'Spot identities before computing a single digit',
    description:
      'Recognize midpoint symmetry, anchor squares, near-base deviations, and commutative percentage switches.',
  },
  {
    id: 4,
    title: 'Exact Procedures & Number Theory',
    subtitle: 'Systematic mental flows and modular shortcuts',
    description:
      'Carry one running total left-to-right, combine cross-terms cleanly, deduce exact roots, and exploit remainders and divisibility.',
  },
  {
    id: 5,
    title: 'Approximation, Calculus & Exponentials',
    subtitle: 'Fast quantitative precision beyond arithmetic',
    description:
      'Use first-order tangent approximations for roots and logs, bridge binary and decimal magnitudes, and estimate compounding mentally.',
  },
  {
    id: 6,
    title: 'Applied Intuition & Verification',
    subtitle: 'Reason quantitatively without reaching for a tool',
    description:
      'Decompose Fermi estimates, apply scaling laws, compute rates and odds, and catch errors instantly with independent checks.',
  },
  {
    id: 7,
    title: 'Strategy Selection',
    subtitle: 'Recognize the cleanest transformation on sight',
    description:
      'Unlabeled mixed practice: examine an expression cold, pick your own mental pathway, and compare structural alternatives afterward.',
  },
] as const;
