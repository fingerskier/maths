import { describe, expect, it } from 'vitest';
import { checkAnswer, evaluateExpression } from './mathEval';

describe('mathEval', () => {
  it('evaluates arithmetic, fractions, powers, and implicit multiplication', () => {
    expect(evaluateExpression('3/4')).toBeCloseTo(0.75);
    expect(evaluateExpression('1,024 + 76')).toBe(1100);
    expect(evaluateExpression('2^10')).toBe(1024);
    expect(evaluateExpression('-3^2')).toBe(-9);
    expect(evaluateExpression('sqrt(2)/2')).toBeCloseTo(Math.SQRT1_2);
    expect(evaluateExpression('2x^2 - 3xy + 1', { x: 2, y: 3 })).toBe(8 - 18 + 1);
    expect(evaluateExpression('4*exp(-t)*sin(x)', { x: Math.PI / 2, t: 0 })).toBeCloseTo(4);
  });

  it('checks numeric answers with exact, relative, and factor tolerances', () => {
    expect(checkAnswer('17/12', { kind: 'number', value: 17 / 12, display: '17/12' }).correct).toBe(true);
    expect(checkAnswer('1.4167', { kind: 'number', value: 17 / 12, relativeTolerance: 0.01, display: '17/12' }).correct).toBe(true);
    expect(checkAnswer('75%', { kind: 'number', value: 0.75, display: '3/4' }).correct).toBe(true);
    expect(checkAnswer('-4%', { kind: 'number', value: -4, unit: '%', display: '-4%' }).correct).toBe(true);
    expect(
      checkAnswer('2e9', { kind: 'number', value: 2.9e9, factorTolerance: 3, display: '2.9e9' }).correct,
    ).toBe(true);
    expect(
      checkAnswer('1e7', { kind: 'number', value: 2.9e9, factorTolerance: 3, display: '2.9e9' }).correct,
    ).toBe(false);
  });

  it('verifies symbolic algebraic equivalence safely', () => {
    const spec = {
      kind: 'symbolic' as const,
      expression: 'x^2 - x - 6',
      variables: ['x'],
      display: 'x^2 - x - 6',
    };
    expect(checkAnswer('(x - 3)(x + 2)', spec).correct).toBe(true);
    expect(checkAnswer('x^2 + x - 6', spec).correct).toBe(false);

    const odeSpec = {
      kind: 'symbolic' as const,
      expression: '2*exp(2*t) + exp(3*t)',
      variables: ['t'],
      domain: { t: [0.1, 2] as [number, number] },
      display: '2e^{2t} + e^{3t}',
    };
    expect(checkAnswer('e^(3t) + 2e^(2t)', odeSpec).correct).toBe(true);
  });

  it('checks vectors and unordered sets', () => {
    expect(
      checkAnswer('(3/2, 1/2)', { kind: 'vector', values: [1.5, 0.5], display: '(3/2, 1/2)' }).correct,
    ).toBe(true);
    expect(
      checkAnswer('(1/2, 3/2)', { kind: 'vector', values: [1.5, 0.5], display: '(3/2, 1/2)' }).correct,
    ).toBe(false);
    expect(
      checkAnswer('2, 1', { kind: 'set', values: [1, 2], display: '{1, 2}' }).correct,
    ).toBe(true);
  });
});
