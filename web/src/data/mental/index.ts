import type { Difficulty, GeneratedMentalProblem, MentalLayerId, MentalNode } from '../../types/study';
import { pick, type Rng } from '../../lib/rng';
import { MENTAL_LAYERS } from './layers';
import { MENTAL_CORE_NODES } from './nodesCore';
import { MENTAL_STRUCTURE_NODES } from './nodesStructure';
import { MENTAL_ADVANCED_NODES } from './nodesAdvanced';

export { MENTAL_LAYERS };

export const MENTAL_NODES: readonly MentalNode[] = [
  ...MENTAL_CORE_NODES,
  ...MENTAL_STRUCTURE_NODES,
  ...MENTAL_ADVANCED_NODES,
];

export const MENTAL_NODE_MAP: ReadonlyMap<string, MentalNode> = new Map(
  MENTAL_NODES.map((n) => [n.id, n]),
);

export function getMentalNode(id: string): MentalNode | undefined {
  return MENTAL_NODE_MAP.get(id);
}

export function getMentalNodesByLayer(layer: MentalLayerId): MentalNode[] {
  return MENTAL_NODES.filter((n) => n.layer === layer);
}

/**
 * Generates an unlabeled Strategy Selection problem drawn from the chosen layers.
 * The UI intentionally hides the source technique/category until the user solves or reveals hints.
 */
export function generateStrategyMixProblem(
  difficulty: Difficulty,
  rng: Rng,
  allowedLayers: readonly MentalLayerId[] = [1, 2, 3, 4, 5, 6],
  excludeNodeId?: string,
): GeneratedMentalProblem {
  const layerSet = new Set(allowedLayers);
  let pool = MENTAL_NODES.filter((n) => n.supportsStrategyMix && layerSet.has(n.layer));
  if (pool.length === 0) {
    pool = MENTAL_NODES.filter((n) => n.supportsStrategyMix);
  }
  if (excludeNodeId && pool.length > 1) {
    const filtered = pool.filter((n) => n.id !== excludeNodeId);
    if (filtered.length > 0) pool = filtered;
  }
  const chosen = pick(rng, pool);
  return chosen.generate(difficulty, rng);
}
