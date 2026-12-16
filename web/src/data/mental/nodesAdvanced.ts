import type { Difficulty, GeneratedMentalProblem, MentalNode } from '../../types/study';
import { digitalRoot, pick, randInt, type Rng, uid } from '../../lib/rng';

function makeLinearApproxProblem(difficulty: Difficulty, rng: Rng): GeneratedMentalProblem {
  const kind = rng();

  if (kind < 0.5) {
    // Square root approximation via tangent line: sqrt(a^2 + delta) ~ a + delta / (2a)
    const a =
      difficulty === 'warmup'
        ? randInt(rng, 4, 10)
        : difficulty === 'standard'
          ? randInt(rng, 6, 15)
          : randInt(rng, 9, 25);
    const maxDelta = difficulty === 'warmup' ? Math.max(2, Math.floor(a * 0.45)) : Math.max(3, Math.floor(a * 0.75));
    let delta = randInt(rng, -maxDelta, maxDelta);
    if (delta === 0) delta = 2;
    const n = a * a + delta;
    const exact = Math.sqrt(n);
    const linear = a + delta / (2 * a);
    const sign = delta > 0 ? '+' : '-';

    return {
      instanceId: uid('mlinsqrt'),
      nodeId: 'm-linear-approx',
      difficulty,
      prompt: `Estimate $\\sqrt{${n}}$ mentally (within $1.5\\%$).`,
      contextNote: 'Approximate within 1.5% (decimal answer)',
      answer: {
        kind: 'number',
        value: exact,
        relativeTolerance: 0.015,
        display: `${exact.toFixed(3)} (linear: ${linear.toFixed(3)})`,
      },
      hints: [
        {
          title: 'Anchor to the closest perfect square',
          body: `The closest square is $${a}^2 = ${a * a}$, so write $${n} = ${a}^2 ${sign} ${Math.abs(delta)}$.`,
        },
        {
          title: 'Use the tangent-line slope of $\\sqrt{x}$',
          body: `Since $\\frac{d}{dx}\\sqrt{x} = \\frac{1}{2\\sqrt{x}}$, use $\\sqrt{a^2 + \\delta} \\approx a + \\frac{\\delta}{2a} = ${a} ${sign} \\frac{${Math.abs(delta)}}{${2 * a}}$.`,
        },
        {
          title: 'Convert the small fraction to a decimal',
          body: `$\\frac{${Math.abs(delta)}}{${2 * a}} \\approx ${(Math.abs(delta) / (2 * a)).toFixed(3)}$, giving $${linear.toFixed(3)}$.`,
        },
      ],
      solutionSteps: [
        { label: 'Anchor', content: `$${n} = ${a}^2 ${sign} ${Math.abs(delta)}$ with $a = ${a}$, $\\delta = ${delta}$.` },
        {
          label: 'First-order correction',
          content: `$\\sqrt{${n}} \\approx ${a} ${sign} \\frac{${Math.abs(delta)}}{2(${a})} = ${a} ${sign} ${(Math.abs(delta) / (2 * a)).toFixed(3)} = ${linear.toFixed(3)}$.`,
        },
        {
          label: 'Exact value & concavity note',
          content: `Because $\\sqrt{x}$ is concave down, the tangent line always slightly overestimates: true value is $${exact.toFixed(4)}$.`,
        },
      ],
      verificationCheck: `Square your estimate mentally: $(${linear.toFixed(2)})^2 \\approx ${a * a} ${sign} ${Math.abs(delta)} + (${(delta / (2 * a)).toFixed(2)})^2$.`,
      patternReveal: `First-order linear approximation $\\sqrt{a^2 + \\delta} \\approx a + \\frac{\\delta}{2a}$ gives 3-digit root precision in one mental division.`,
    };
  }

  if (kind < 0.8) {
    // Binomial / small-perturbation power: (1 + eps)^n ~ 1 + n*eps (and optional 2nd order term)
    const pct = difficulty === 'warmup' ? pick(rng, [1, 2, 3, 4]) : pick(rng, [2, 3, 4, 5, 6]);
    const signChoice = rng() < 0.7 ? 1 : -1;
    const eps = (signChoice * pct) / 100;
    const n = difficulty === 'warmup' ? randInt(rng, 2, 5) : difficulty === 'standard' ? randInt(rng, 3, 7) : randInt(rng, 4, 10);
    const base = Number((1 + eps).toFixed(2));
    const exact = Math.pow(base, n);
    const firstOrder = 1 + n * eps;
    const secondOrder = firstOrder + ((n * (n - 1)) / 2) * eps * eps;
    const tol = difficulty === 'stretch' ? 0.015 : 0.04;

    return {
      instanceId: uid('mlinbin'),
      nodeId: 'm-linear-approx',
      difficulty,
      prompt: `Estimate $${base}^{${n}}$ mentally (within $${Math.round(tol * 100)}\\%$).`,
      contextNote: `Approximate within ${Math.round(tol * 100)}%`,
      answer: {
        kind: 'number',
        value: exact,
        relativeTolerance: tol,
        display: `${exact.toFixed(4)} (1st order: ${firstOrder.toFixed(3)}, 2nd: ${secondOrder.toFixed(4)})`,
      },
      hints: [
        {
          title: 'Write as a small perturbation from $1$',
          body: `$${base}^{${n}} = (1 ${eps >= 0 ? '+' : '-'} ${Math.abs(eps)})^{${n}}$.`,
        },
        {
          title: 'Apply first-order binomial approximation',
          body: `For small $|\\varepsilon|$, $(1 + \\varepsilon)^n \\approx 1 + n\\varepsilon = 1 ${n * eps >= 0 ? '+' : '-'} ${Math.abs(n * eps).toFixed(2)} = ${firstOrder.toFixed(2)}$.`,
        },
        {
          title: 'Optional quadratic refinement',
          body: `Add the curvature term $+\\frac{n(n-1)}{2}\\varepsilon^2 = +${(((n * (n - 1)) / 2) * eps * eps).toFixed(4)}$ to get $${secondOrder.toFixed(4)}$.`,
        },
      ],
      solutionSteps: [
        {
          label: 'Linear term',
          content: `$1 + ${n}(${eps}) = ${firstOrder.toFixed(3)}$.`,
        },
        {
          label: 'Quadratic term (for extra precision)',
          content: `$\\binom{${n}}{2}(${eps})^2 = ${(n * (n - 1)) / 2} \\times ${(eps * eps).toFixed(4)} \\approx ${(((n * (n - 1)) / 2) * eps * eps).toFixed(4)} \\implies ${secondOrder.toFixed(4)}$.`,
        },
        { label: 'Exact value', content: `$${base}^{${n}} \\approx ${exact.toFixed(4)}$.` },
      ],
      verificationCheck: `Since $(1+\\varepsilon)^n$ is convex for $n > 1$, the true value is always slightly above the linear approximation $1 + n\\varepsilon$.`,
      patternReveal: `For small perturbations $\\varepsilon$, $(1+\\varepsilon)^n \\approx 1 + n\\varepsilon + \\binom{n}{2}\\varepsilon^2$ replaces repeated multiplication with one product.`,
    };
  }

  // Natural log near 1: ln(1 + eps) ~ eps - eps^2 / 2
  const pct = difficulty === 'warmup' ? pick(rng, [5, 8, 10, 12]) : pick(rng, [15, 20, 25, -10, -15]);
  const eps = pct / 100;
  const x = Number((1 + eps).toFixed(2));
  const exact = Math.log(x);
  const quad = eps - (eps * eps) / 2;

  return {
    instanceId: uid('mlinln'),
    nodeId: 'm-linear-approx',
    difficulty,
    prompt: `Estimate $\\ln(${x})$ mentally (within $10\\%$).`,
    contextNote: 'Approximate within 10%',
    answer: {
      kind: 'number',
      value: exact,
      relativeTolerance: 0.1,
      tolerance: 0.015,
      display: `${exact.toFixed(4)} (quadratic: ${quad.toFixed(4)})`,
    },
    hints: [
      {
        title: 'Center at $x = 1$',
        body: `Write $${x} = 1 ${eps >= 0 ? '+' : '-'} ${Math.abs(eps)}$ and recall $\\ln(1) = 0$ with slope $1$ at $x=1$.`,
      },
      {
        title: 'First- and second-order Taylor terms',
        body: `$\\ln(1 + \\varepsilon) \\approx \\varepsilon - \\frac{\\varepsilon^2}{2} = ${eps} - \\frac{${(eps * eps).toFixed(4)}}{2}$.`,
      },
      {
        title: 'Evaluate',
        body: `$${eps} - ${((eps * eps) / 2).toFixed(4)} = ${quad.toFixed(4)}$.`,
      },
    ],
    solutionSteps: [
      {
        label: 'Series expansion',
        content: `$\\ln(1 + ${eps}) \\approx ${eps} - \\frac{(${eps})^2}{2} = ${quad.toFixed(4)}$ (exact: $${exact.toFixed(4)}$).`,
      },
    ],
    verificationCheck: `$\\ln(1+\\varepsilon)$ is concave down, so it always sits strictly below $\\varepsilon$.`,
    patternReveal: `Because $\\ln(1+\\varepsilon) \\approx \\varepsilon - \\frac{1}{2}\\varepsilon^2$, mental logarithms near $1$ require almost zero effort.`,
  };
}

function makeExpGrowthProblem(difficulty: Difficulty, rng: Rng): GeneratedMentalProblem {
  const roll = rng();

  if (roll < 0.4) {
    // Rule of 72 doubling time
    const rate =
      difficulty === 'warmup'
        ? pick(rng, [3, 4, 6, 8, 9, 12])
        : difficulty === 'standard'
          ? pick(rng, [5, 7, 10, 15, 18])
          : pick(rng, [3.5, 4.5, 6.5, 14, 24]);
    const exactYears = Math.log(2) / Math.log(1 + rate / 100);
    const rule72 = 72 / rate;

    return {
      instanceId: uid('mr72'),
      nodeId: 'm-exp-growth',
      difficulty,
      prompt: `At $${rate}\\%$ annual compound growth, roughly how many years does it take for a quantity to **double**?`,
      contextNote: 'Estimate within 8% (in years)',
      answer: {
        kind: 'number',
        value: exactYears,
        relativeTolerance: 0.08,
        unit: 'years',
        display: `${exactYears.toFixed(1)} years (Rule of 72 gives ${rule72.toFixed(1)})`,
      },
      hints: [
        {
          title: 'Use $\\ln(2) \\approx 0.693$',
          body: `Continuous doubling satisfies $r t = \\ln 2 \\approx 0.693$; for discrete compounding, $72$ divides cleanly and compensates slightly for discrete steps.`,
        },
        {
          title: 'Divide $72$ by the percentage rate',
          body: `$t \\approx \\frac{72}{${rate}}$.`,
        },
        {
          title: 'Compute the quotient',
          body: `$72 \\div ${rate} = ${rule72.toFixed(1)}$ years.`,
        },
      ],
      solutionSteps: [
        {
          label: 'Rule of 72',
          content: `$t \\approx \\frac{72}{${rate}} = ${rule72.toFixed(1)}$ years.`,
        },
        {
          label: 'Exact formula',
          content: `$\\frac{\\ln 2}{\\ln(1 + ${rate / 100})} = ${exactYears.toFixed(2)}$ years.`,
        },
      ],
      verificationCheck: `Rough check: simple interest at $${rate}\\%$ would take $\\frac{100}{${rate}} = ${(100 / rate).toFixed(1)}$ years; compounding must be noticeably faster.`,
      patternReveal: `Because $\\ln(2) \\approx 0.693$, dividing $70$–$72$ by the percentage rate gives instant doubling (and halving) times.`,
    };
  }

  if (roll < 0.75) {
    // Powers-of-two to decimal bridge: 2^k ~ ?
    const exp =
      difficulty === 'warmup'
        ? pick(rng, [20, 30, 21, 22, 31, 32])
        : difficulty === 'standard'
          ? pick(rng, [23, 24, 25, 26, 33, 34, 40])
          : pick(rng, [27, 28, 35, 36, 42, 50]);
    const exact = 2 ** exp;
    const tens = Math.floor(exp / 10);
    const rem = exp % 10;
    const approx = 2 ** rem * 10 ** (3 * tens);
    const correctionPct = Math.round(tens * 2.4);

    return {
      instanceId: uid('mbinbridge'),
      nodeId: 'm-exp-growth',
      difficulty,
      prompt: `Estimate $2^{${exp}}$ in decimal (scientific notation like \`4e6\` or \`4.2e9\` works great!).`,
      contextNote: 'Estimate within 15%',
      answer: {
        kind: 'number',
        value: exact,
        relativeTolerance: 0.15,
        display: `${exact.toExponential(2)} (quick bridge: ${2 ** rem} × 10^${3 * tens})`,
      },
      hints: [
        {
          title: 'Use the binary-decimal bridge $2^{10} \\approx 10^3$',
          body: `Split the exponent into groups of $10$: $2^{${exp}} = 2^{${rem}} \\times (2^{10})^{${tens}}$.`,
        },
        {
          title: 'Replace each $2^{10}$ with $10^3$',
          body: `$2^{${rem}} = ${2 ** rem}$, so the leading estimate is $${2 ** rem} \\times 10^{${3 * tens}} = ${approx.toExponential(1)}$.`,
        },
        {
          title: 'Optional $+2.4\\%$ per decade refinement',
          body: `Each $2^{10} = 1024$ is $2.4\\%$ above $1000$, so add $\\approx ${correctionPct}\\%$ to refine toward $${exact.toExponential(2)}$.`,
        },
      ],
      solutionSteps: [
        {
          label: 'Decompose exponent',
          content: `$2^{${exp}} = 2^{${rem}} \\cdot (2^{10})^{${tens}} \\approx ${2 ** rem} \\times 10^{${3 * tens}}$.`,
        },
        {
          label: 'Refinement',
          content: `Multiplying by $1.024^{${tens}} \\approx ${(1.024 ** tens).toFixed(3)}$ gives $${exact.toExponential(3)}$.`,
        },
      ],
      verificationCheck: `Count digits: $\\log_{10}(2^{${exp}}) \\approx ${exp} \\times 0.301 = ${(exp * 0.301).toFixed(2)}$, so it has $${Math.floor(exp * Math.log10(2)) + 1}$ digits.`,
      patternReveal: `Remembering $2^{10} = 1024 \\approx 10^3$ (plus $2.4\\%$ per power of $2^{10}$) bridges binary and decimal instantly.`,
    };
  }

  // Base-10 logarithm estimation using log10(2) ~ 0.301, log10(3) ~ 0.477
  const targets =
    difficulty === 'warmup'
      ? [
          { n: 20, factor: '2 \\times 10', approx: 1.301 },
          { n: 40, factor: '2^2 \\times 10', approx: 1.602 },
          { n: 50, factor: '100 / 2', approx: 1.699 },
          { n: 800, factor: '2^3 \\times 10^2', approx: 2.903 },
        ]
      : difficulty === 'standard'
        ? [
            { n: 6, factor: '2 \\times 3', approx: 0.778 },
            { n: 12, factor: '2^2 \\times 3', approx: 1.079 },
            { n: 500, factor: '1000 / 2', approx: 2.699 },
            { n: 3000, factor: '3 \\times 10^3', approx: 3.477 },
          ]
        : [
            { n: 18, factor: '2 \\times 3^2', approx: 1.255 },
            { n: 250, factor: '1000 / 4', approx: 2.398 },
            { n: 72, factor: '2^3 \\times 3^2', approx: 1.857 },
            { n: 45, factor: '90 / 2 = 9 \\times 10 / 2', approx: 1.653 },
          ];
  const item = pick(rng, targets);
  const exact = Math.log10(item.n);

  return {
    instanceId: uid('mlog10'),
    nodeId: 'm-exp-growth',
    difficulty,
    prompt: `Estimate $\\log_{10}(${item.n})$ mentally (within $0.05$).`,
    contextNote: 'Use $\\log_{10} 2 \\approx 0.301$ and $\\log_{10} 3 \\approx 0.477$',
    answer: {
      kind: 'number',
      value: exact,
      tolerance: 0.05,
      display: exact.toFixed(3),
    },
    hints: [
      {
        title: 'Factor into $2$s, $3$s, and powers of $10$',
        body: `Rewrite $${item.n} = ${item.factor}$.`,
      },
      {
        title: 'Turn products/quotients into sums/differences',
        body: `Use $\\log_{10}(2) \\approx 0.301$, $\\log_{10}(3) \\approx 0.477$, and $\\log_{10}(5) = 1 - \\log_{10}(2) \\approx 0.699$.`,
      },
      {
        title: 'Sum the log values',
        body: `Combining the pieces gives $${item.approx.toFixed(3)}$.`,
      },
    ],
    solutionSteps: [
      {
        label: 'Prime/decade factorization',
        content: `$${item.n} = ${item.factor} \\implies \\log_{10}(${item.n}) \\approx ${exact.toFixed(3)}$.`,
      },
    ],
    verificationCheck: `Integer part check: since $${item.n}$ has $${String(item.n).length}$ digits, $\\log_{10}(${item.n})$ must lie between $${String(item.n).length - 1}$ and $${String(item.n).length}$.`,
    patternReveal: `Just two memorized logs ($\\log_{10} 2 \\approx 0.301$, $\\log_{10} 3 \\approx 0.477$) unlock logs of almost all smooth numbers.`,
  };
}

function makeOrderMagnitudeProblem(difficulty: Difficulty, rng: Rng): GeneratedMentalProblem {
  if (difficulty === 'warmup' || rng() < 0.5) {
    // Compensated rounding for multi-digit product
    const a = randInt(rng, 212, 889);
    const b = randInt(rng, 314, 786);
    const exact = a * b;
    const roundA = Math.round(a / 100) * 100 || 100;
    const roundB = Math.round(b / 100) * 100 || 100;
    const simpleEst = roundA * roundB;
    const errA = (roundA - a) / a;
    const errB = (roundB - b) / b;

    return {
      instanceId: uid('moomprod'),
      nodeId: 'm-order-magnitude',
      difficulty,
      prompt: `Estimate $${a} \\times ${b}$ mentally (within $5\\%$).`,
      contextNote: 'Approximate within 5%',
      answer: {
        kind: 'number',
        value: exact,
        relativeTolerance: 0.05,
        display: `${exact.toLocaleString('en-US')} (rounded anchor: ${simpleEst.toLocaleString('en-US')})`,
      },
      hints: [
        {
          title: 'Round to two significant digits (or opposite directions)',
          body: `Rounding $${a} \\to ${roundA}$ changes it by $${(errA * 100).toFixed(1)}\\%$; rounding $${b} \\to ${roundB}$ changes it by $${(errB * 100).toFixed(1)}\\%$.`,
        },
        {
          title: 'Compensate the combined percentage error',
          body: `The naive product $${roundA} \\times ${roundB} = ${simpleEst.toLocaleString('en-US')}$ is off by roughly $${((errA + errB) * 100).toFixed(1)}\\%$. Adjust in the opposite direction!`,
        },
        {
          title: 'Compute the adjusted estimate',
          body: `Subtracting roughly $${((errA + errB) * 100).toFixed(0)}\\%$ from $${simpleEst.toLocaleString('en-US')}$ lands very close to $${exact.toLocaleString('en-US')}$.`,
        },
      ],
      solutionSteps: [
        {
          label: 'Leading estimate',
          content: `$${roundA} \\times ${roundB} = ${simpleEst.toLocaleString('en-US')}$.`,
        },
        {
          label: 'Error compensation',
          content: `Relative rounding errors sum to $\\approx ${((errA + errB) * 100).toFixed(1)}\\%$. Adjusting gives $\\approx ${Math.round(simpleEst * (1 - errA - errB)).toLocaleString('en-US')}$ (exact: $${exact.toLocaleString('en-US')}$).`,
        },
      ],
      verificationCheck: `Count zeros: hundreds $\\times$ hundreds gives ten-thousands ($10^4$ to $10^5$ scale).`,
      patternReveal: `Round one factor up and the other down (or adjust by the sum of relative errors) so rounding errors cancel instead of stacking.`,
    };
  }

  // Scientific notation ratio
  const m1 = randInt(rng, 2, 9);
  const m2 = randInt(rng, 2, 9);
  const m3 = randInt(rng, 2, 8);
  const e1 = randInt(rng, 4, 9);
  const e2 = randInt(rng, -5, 5);
  const e3 = randInt(rng, 1, 6);
  const exact = ((m1 * 10 ** e1) * (m2 * 10 ** e2)) / (m3 * 10 ** e3);
  const mantissa = (m1 * m2) / m3;
  const expNet = e1 + e2 - e3;

  return {
    instanceId: uid('msci'),
    nodeId: 'm-order-magnitude',
    difficulty,
    prompt: `Estimate $\\dfrac{(${m1} \\times 10^{${e1}})(${m2} \\times 10^{${e2}})}{${m3} \\times 10^{${e3}}}$ (scientific notation like \`3.5e4\` accepted).`,
    contextNote: 'Estimate within 10%',
    answer: {
      kind: 'number',
      value: exact,
      relativeTolerance: 0.1,
      display: exact.toExponential(2),
    },
    hints: [
      {
        title: 'Separate mantissas from powers of 10',
        body: `Compute $\\frac{${m1} \\times ${m2}}{${m3}}$ and $10^{${e1} + (${e2}) - ${e3}}$ independently.`,
      },
      {
        title: 'Combine exponents first',
        body: `Net power of 10: $${e1} + (${e2}) - ${e3} = ${expNet}$.`,
      },
      {
        title: 'Evaluate the mantissa',
        body: `$\\frac{${m1 * m2}}{${m3}} \\approx ${mantissa.toFixed(2)}$, so the answer is $${mantissa.toFixed(2)} \\times 10^{${expNet}} = ${exact.toExponential(2)}$.`,
      },
    ],
    solutionSteps: [
      {
        label: 'Exponent arithmetic',
        content: `$10^{${e1} + (${e2}) - ${e3}} = 10^{${expNet}}$.`,
      },
      {
        label: 'Mantissa arithmetic',
        content: `$\\frac{${m1} \\times ${m2}}{${m3}} = ${mantissa.toFixed(2)} \\implies ${exact.toExponential(2)}$.`,
      },
    ],
    verificationCheck: `If the mantissa exceeds $10$, shift the decimal left by $1$ and add $+1$ to the exponent.`,
    patternReveal: `Decoupling mantissas from powers of $10$ turns multi-scale calculations into single-digit arithmetic plus integer addition.`,
  };
}

interface FermiCase {
  difficulty: Difficulty;
  prompt: string;
  reference: number;
  factorTolerance: number;
  unit: string;
  hints: [string, string, string];
  steps: { label: string; content: string }[];
  verification: string;
}

const FERMI_BANK: FermiCase[] = [
  {
    difficulty: 'warmup',
    prompt: 'Roughly how many **seconds** are in one year? (Use scientific notation like `3.1e7` or a plain number.)',
    reference: 3.15e7,
    factorTolerance: 1.5,
    unit: 'seconds',
    hints: [
      'Chain the unit conversions: $365 \\text{ days} \\times 24 \\text{ hr} \\times 3600 \\text{ s}$.',
      'Simplify $24 \\times 3600 = 86\\,400 \\approx 8.6 \\times 10^4$ seconds per day.',
      'Multiply $3.65 \\times 10^2 \\times 8.64 \\times 10^4 \\approx 3.15 \\times 10^7$ (memorize $\\pi \\times 10^7$!).',
    ],
    steps: [
      { label: 'Seconds per day', content: `$24 \\times 3600 = 86\\,400 \\approx 8.64 \\times 10^4$.` },
      { label: 'Multiply by days/year', content: `$365 \\times 8.64 \\times 10^4 \\approx 3.15 \\times 10^7$ s (conveniently $\\approx \\pi \\times 10^7$).` },
    ],
    verification: 'A useful mental constant: $1 \\text{ year} \\approx \\pi \\times 10^7$ seconds (within $0.4\\%$!).',
  },
  {
    difficulty: 'warmup',
    prompt: 'Roughly how many **heartbeats** does a human have in an 80-year lifetime? (Within a factor of 3; e.g. `3e9`.)',
    reference: 2.9e9,
    factorTolerance: 3,
    unit: 'beats',
    hints: [
      'Break into: $(\\text{beats per minute}) \\times (\\text{minutes per year}) \\times 80\\text{ years}$.',
      'Use $\\sim 70\\text{ bpm} \\approx 1.15\\text{ beats/s}$ and $1\\text{ year} \\approx 3 \\times 10^7\\text{ s}$.',
      '$1.15 \\times (3 \\times 10^7) \\times 80 \\approx 2.8 \\times 10^9$ beats.',
    ],
    steps: [
      { label: 'Rate', content: 'Average resting/active heart rate $\\approx 70\\text{ bpm} \\approx 1.15\\text{ s}^{-1}$.' },
      { label: 'Time', content: '$80\\text{ yr} \\times 3.15 \\times 10^7\\text{ s/yr} \\approx 2.5 \\times 10^9\\text{ s}$.' },
      { label: 'Product', content: '$1.15 \\times 2.5 \\times 10^9 \\approx 2.9 \\times 10^9$ heartbeats.' },
    ],
    verification: 'Order of magnitude check: about $1$ beat/sec for $\\sim 2.5$ billion seconds $\\Rightarrow$ a few billion beats.',
  },
  {
    difficulty: 'standard',
    prompt: 'If a water tank is scaled up by a factor of **$3$** in every linear dimension (length, width, height), by what factor does its **volume-to-surface-area ratio** increase, and what is the ratio of new volume to old volume? Enter the **volume scale factor**.',
    reference: 27,
    factorTolerance: 1.05,
    unit: '',
    hints: [
      'Length scales as $L$, area scales as $L^2$, and volume scales as $L^3$.',
      'Here the linear scale factor is $k = 3$.',
      'Volume scales as $k^3 = 3^3 = 27$ (while surface area scales as $3^2 = 9$, so volume/area scales by $3$).',
    ],
    steps: [
      { label: 'Square–cube scaling', content: 'Linear scale $k = 3 \\implies$ Area $\\propto 3^2 = 9$, Volume $\\propto 3^3 = 27$.' },
    ],
    verification: 'Check units: volume has dimension $L^3$, so scaling $L \\to 3L$ multiplies volume by $3^3 = 27$.',
  },
  {
    difficulty: 'standard',
    prompt: 'Estimate the **mass of air** (in kg) inside a typical living room ($5\\text{ m} \\times 4\\text{ m} \\times 2.5\\text{ m}$). (Within a factor of 2.)',
    reference: 60,
    factorTolerance: 2,
    unit: 'kg',
    hints: [
      'First compute room volume $V = 5 \\times 4 \\times 2.5$.',
      'Room volume is $50\\text{ m}^3$. Recall sea-level air density is $\\rho_{\\text{air}} \\approx 1.2\\text{ kg/m}^3$ (roughly $1/800$ of water).',
      'Multiply $50\\text{ m}^3 \\times 1.2\\text{ kg/m}^3 = 60\\text{ kg}$ — roughly the mass of a person!',
    ],
    steps: [
      { label: 'Volume', content: '$V = 5 \\times 4 \\times 2.5 = 50\\text{ m}^3$.' },
      { label: 'Density anchor', content: '$\\rho_{\\text{air}} \\approx 1.2\\text{ kg/m}^3$.' },
      { label: 'Mass', content: '$m = \\rho V \\approx 50 \\times 1.2 = 60\\text{ kg}$.' },
    ],
    verification: 'Dimensional check: $(\\text{kg}/\\text{m}^3) \\times \\text{m}^3 = \\text{kg}$.',
  },
  {
    difficulty: 'stretch',
    prompt: 'Roughly how many **piano tuners** work in a city of $3\\text{ million}$ people? (Classic decomposition — within a factor of 4.)',
    reference: 150,
    factorTolerance: 4,
    unit: 'tuners',
    hints: [
      'Estimate households: $3 \\times 10^6 / 2.5 \\approx 1.2 \\times 10^6$ households. What fraction owns a piano (~1 in 20)?',
      'Roughly $60\\,000$ pianos, tuned about once per year $\\implies 60\\,000$ tunings/year.',
      'One full-time tuner does ~2 tunings/day $\\times 250$ workdays $= 500$ tunings/year. Divide $60\\,000 / 500 = 120$–$150$ tuners.',
    ],
    steps: [
      { label: 'Number of pianos', content: '$\\frac{3 \\times 10^6}{2.5} \\text{ households} \\times \\frac{1}{20} \\approx 6 \\times 10^4$ pianos.' },
      { label: 'Annual demand', content: 'At $\\sim 1$ tuning/year/piano $\\implies \\sim 6 \\times 10^4$ tunings/year.' },
      { label: 'Capacity per tuner', content: '$2\\text{ tunings/day} \\times 200\\text{–}250\\text{ days} \\approx 400\\text{–}500$ tunings/yr $\\implies \\sim 120\\text{–}150$ tuners.' },
    ],
    verification: 'Check bounds: $10$ tuners would mean 6,000 pianos each/year (impossible); $10,000$ tuners would mean 6 pianos/year (cannot make a living).',
  },
  {
    difficulty: 'stretch',
    prompt: 'A spherical raindrop doubles in **radius** ($r \\to 2r$). Assuming terminal drag balances weight ($F_d \\propto r^2 v^2$ and $mg \\propto r^3$), by what factor does its **terminal speed $v$** change?',
    reference: Math.SQRT2,
    factorTolerance: 1.15,
    unit: '',
    hints: [
      'Set drag proportional to weight: $r^2 v^2 \\propto r^3$.',
      'Cancel $r^2$ from both sides: $v^2 \\propto r$, so $v \\propto \\sqrt{r}$.',
      'Doubling $r$ multiplies $v$ by $\\sqrt{2} \\approx 1.414$.',
    ],
    steps: [
      { label: 'Force balance scaling', content: '$r^2 v^2 \\propto r^3 \\implies v^2 \\propto r \\implies v \\propto r^{1/2}$.' },
      { label: 'Apply $r \\to 2r$', content: '$v_{\\text{new}} / v_{\\text{old}} = \\sqrt{2} \\approx 1.414$.' },
    ],
    verification: 'Larger drops fall faster because mass grows faster ($r^3$) than cross-sectional drag area ($r^2$).',
  },
];

function makeFermiProblem(difficulty: Difficulty, rng: Rng): GeneratedMentalProblem {
  const matching = FERMI_BANK.filter((f) => f.difficulty === difficulty);
  const item = pick(rng, matching.length > 0 ? matching : FERMI_BANK);
  return {
    instanceId: uid('mfermi'),
    nodeId: 'm-fermi',
    difficulty,
    prompt: item.prompt,
    contextNote:
      item.factorTolerance > 1.2
        ? `Order-of-magnitude target (within ${item.factorTolerance}×)`
        : 'Scaling law — numeric answer',
    answer: {
      kind: 'number',
      value: item.reference,
      factorTolerance: item.factorTolerance,
      unit: item.unit || undefined,
      display:
        item.reference >= 1e5
          ? `${item.reference.toExponential(2)} ${item.unit}`.trim()
          : `${Number(item.reference.toFixed(3))} ${item.unit}`.trim(),
    },
    hints: [
      { title: 'Decompose into knowable factors', body: item.hints[0] },
      { title: 'Plug in clean anchor numbers', body: item.hints[1] },
      { title: 'Combine magnitudes', body: item.hints[2] },
    ],
    solutionSteps: item.steps,
    verificationCheck: item.verification,
    patternReveal: `Fermi decomposition and scaling laws turn unfamiliar physical questions into chains of 1-digit mental estimates.`,
  };
}

function makeRatesFinanceProblem(difficulty: Difficulty, rng: Rng): GeneratedMentalProblem {
  const mode = rng();

  if (mode < 0.4) {
    // Speed-distance-time / harmonic mean round trip!
    if (difficulty === 'stretch') {
      const v1 = pick(rng, [30, 40, 60]);
      const v2 = pick(rng, [60, 80, 120]);
      const avg = (2 * v1 * v2) / (v1 + v2);
      return {
        instanceId: uid('mharm'),
        nodeId: 'm-rates-finance',
        difficulty,
        prompt: `You drive a stretch of road at $${v1}\\text{ km/h}$ and return along the exact same distance at $${v2}\\text{ km/h}$. What is your **average speed** for the entire round trip (in km/h)?`,
        contextNote: 'Careful — not the simple arithmetic mean!',
        answer: { kind: 'number', value: avg, tolerance: 0.05, unit: 'km/h', display: `${avg.toFixed(2)} km/h` },
        hints: [
          {
            title: 'Pick a convenient distance',
            body: `Choose a friendly one-way distance divisible by both speeds, like $d = ${v1 * v2}$ (or the LCM).`,
          },
          {
            title: 'Use total distance / total time (harmonic mean)',
            body: `Average speed for equal distances is $\\frac{2 v_1 v_2}{v_1 + v_2} = \\frac{2(${v1})(${v2})}{${v1} + ${v2}}$.`,
          },
          {
            title: 'Evaluate',
            body: `$\\frac{${2 * v1 * v2}}{${v1 + v2}} = ${avg.toFixed(2)}\\text{ km/h}$.`,
          },
        ],
        solutionSteps: [
          {
            label: 'Harmonic mean',
            content: `$v_{\\text{avg}} = \\frac{2 v_1 v_2}{v_1 + v_2} = \\frac{${2 * v1 * v2}}{${v1 + v2}} = ${avg.toFixed(2)}\\text{ km/h}$.`,
          },
        ],
        verificationCheck: `Because you spend MORE time at the slower speed, the true average ($${avg.toFixed(1)}$) must be strictly less than the arithmetic mean $${(v1 + v2) / 2}$.`,
        patternReveal: `Equal-distance rate averages always follow the harmonic mean $\\frac{2ab}{a+b}$, weighted toward the slower leg.`,
      };
    }

    const speed = difficulty === 'warmup' ? pick(rng, [60, 72, 90, 120]) : pick(rng, [45, 75, 80, 108]);
    const minutes = difficulty === 'warmup' ? pick(rng, [15, 20, 30, 45]) : pick(rng, [12, 24, 36, 40, 50]);
    const dist = (speed * minutes) / 60;
    return {
      instanceId: uid('msdt'),
      nodeId: 'm-rates-finance',
      difficulty,
      prompt: `Traveling at $${speed}\\text{ km/h}$ for $${minutes}\\text{ minutes}$, how many kilometers do you cover?`,
      contextNote: 'Exact answer (km)',
      answer: { kind: 'number', value: dist, unit: 'km', display: `${dist} km` },
      hints: [
        { title: 'Convert minutes to a clean fraction of an hour', body: `$${minutes}\\text{ min} = \\frac{${minutes}}{60}\\text{ hr}$.` },
        { title: 'Cancel before multiplying', body: `Simplify $\\frac{${speed} \\times ${minutes}}{60}$ by dividing out common factors first.` },
        { title: 'Compute', body: `$${speed} \\times \\frac{${minutes}}{60} = ${dist}\\text{ km}$.` },
      ],
      solutionSteps: [
        { label: 'Fraction of an hour', content: `$d = ${speed} \\times \\frac{${minutes}}{60} = ${dist}\\text{ km}$.` },
      ],
      verificationCheck: `At $${speed}\\text{ km/h}$ you travel $${(speed / 60).toFixed(2)}\\text{ km/min}$.`,
      patternReveal: `Converting minutes into clean fractions of $60$ ($12 = 1/5$, $15 = 1/4$, $20 = 1/3$) makes rate calculations instant.`,
    };
  }

  // Successive percentage changes (e.g. +20% then -20% is NOT 0%!)
  const p = difficulty === 'warmup' ? pick(rng, [10, 20, 25]) : pick(rng, [10, 15, 20, 25, 30]);
  const q = difficulty === 'warmup' ? -p : pick(rng, [-20, -10, 10, 20, -25]);
  const netPct = p + q + (p * q) / 100;
  const signP = p >= 0 ? `+${p}\\%` : `${p}\\%`;
  const signQ = q >= 0 ? `+${q}\\%` : `${q}\\%`;

  return {
    instanceId: uid('mpctnet'),
    nodeId: 'm-rates-finance',
    difficulty,
    prompt: `An item's price changes by $${signP}$ and then by $${signQ}$. What is the **net percentage change**? (Include a minus sign if negative, e.g. \`-4\`.)`,
    contextNote: 'Exact percentage number (e.g. -4 for -4%)',
    answer: { kind: 'number', value: netPct, unit: '%', display: `${netPct}%` },
    hints: [
      {
        title: 'Multiply the growth factors, don’t just add percentages',
        body: `$(1 + \\frac{p}{100})(1 + \\frac{q}{100}) = 1 + \\frac{p + q}{100} + \\frac{pq}{10\\,000}$.`,
      },
      {
        title: 'Use the exact shortcut $p + q + \\frac{pq}{100}$',
        body: `Linear part: $${p} + (${q}) = ${p + q}$. Interaction term: $\\frac{(${p})(${q})}{100} = ${(p * q) / 100}$.`,
      },
      {
        title: 'Sum the two pieces',
        body: `$${p + q} + (${(p * q) / 100}) = ${netPct}\\%$.`,
      },
    ],
    solutionSteps: [
      {
        label: 'Exact composition identity',
        content: `Net change $= p + q + \\frac{pq}{100} = ${p} + (${q}) + \\frac{(${p})(${q})}{100} = ${netPct}\\%$.`,
      },
    ],
    verificationCheck: `Test on $\\$100$: after $${signP}$ it is $\\$${100 + p}$, then after $${signQ}$ it is $\\$${100 + netPct}$.`,
    patternReveal: `Successive percentage changes compose as $p + q + \\frac{pq}{100}$ — an equal rise and fall always drops by $\\frac{p^2}{100}\\%$.`,
  };
}

function makeVerificationProblem(difficulty: Difficulty, rng: Rng): GeneratedMentalProblem {
  const a = difficulty === 'warmup' ? randInt(rng, 24, 89) : difficulty === 'standard' ? randInt(rng, 123, 489) : randInt(rng, 234, 897);
  const b = difficulty === 'warmup' ? randInt(rng, 17, 68) : difficulty === 'standard' ? randInt(rng, 34, 96) : randInt(rng, 127, 456);
  const trueProd = a * b;

  // Decide whether to plant a subtle single-digit error (catches via mod 9 or ones digit)
  const isCorrect = rng() < 0.35;
  let shown = trueProd;
  let defectType = 'none';
  if (!isCorrect) {
    const errRoll = rng();
    if (errRoll < 0.5) {
      // Plant a tens/hundreds digit slip that breaks mod-9 digital root!
      const bump = pick(rng, [10, -10, 20, 100, -100, 30]);
      shown = trueProd + bump;
      defectType = 'mod9';
    } else {
      // Plant a last-digit slip
      const bump = pick(rng, [1, 2, -1, 3]);
      shown = trueProd + bump;
      defectType = 'ones';
    }
  }

  const drA = digitalRoot(a);
  const drB = digitalRoot(b);
  const expectedDr = digitalRoot(drA * drB);
  const shownDr = digitalRoot(shown);

  return {
    instanceId: uid('mver'),
    nodeId: 'm-verification',
    difficulty,
    prompt: `A calculation claims that $${a} \\times ${b} = ${shown.toLocaleString('en-US')}$. Without multiplying it out completely, is this result **plausible** or **definitely wrong**? Type \`wrong\` or \`plausible\`.`,
    contextNote: 'Use ones-digit, magnitude, and casting-out-nines checks',
    answer: {
      kind: 'exact',
      accepted: isCorrect ? ['plausible', 'valid', 'correct', 'yes', 'ok'] : ['wrong', 'false', 'no', 'invalid', 'error'],
      display: isCorrect ? 'Plausible (passes all checks; exact)' : `Definitely wrong (exact is ${trueProd.toLocaleString('en-US')})`,
    },
    hints: [
      {
        title: 'Run the instant last-digit and magnitude checks first',
        body: `Ones digit must be $(${a % 10} \\times ${b % 10}) \\bmod 10 = ${(a * b) % 10}$; the claim ends in $${shown % 10}$.`,
      },
      {
        title: 'Run a mod-9 (digital root) check',
        body: `Digital roots: $\\text{dr}(${a}) = ${drA}$, $\\text{dr}(${b}) = ${drB}$, so product must have digital root $\\text{dr}(${drA} \\times ${drB}) = ${expectedDr}$.`,
      },
      {
        title: 'Compare with the claimed answer',
        body: `The claimed number $${shown.toLocaleString('en-US')}$ has digital root $${shownDr}$ (expected $${expectedDr}$).`,
      },
    ],
    solutionSteps: [
      {
        label: 'Last-digit check',
        content: `$(${a % 10} \\times ${b % 10}) \\bmod 10 = ${(a * b) % 10}$ vs claimed $${shown % 10}$ ${defectType === 'ones' ? '— **mismatch!**' : '— passes.'}`,
      },
      {
        label: 'Casting out nines',
        content: `$${drA} \\times ${drB} \\equiv ${expectedDr} \\pmod 9$ vs $\\text{dr}(${shown}) = ${shownDr}$ ${expectedDr !== shownDr ? '— **mismatch!**' : '— passes.'}`,
      },
      {
        label: 'Verdict',
        content: isCorrect
          ? `Passes magnitude, last-digit, and mod-9 checks (and exact value is indeed $${trueProd.toLocaleString('en-US')}$).`
          : `**Definitely wrong** — caught without full multiplication (exact value: $${trueProd.toLocaleString('en-US')}$).`,
      },
    ],
    verificationCheck: `Combining parity/ones-digit + magnitude + casting-out-nines catches >90% of arithmetic slips in under 3 seconds.`,
    patternReveal: `Independent invariants (ones digit, order of magnitude, mod 9) catch errors instantly without redoing the calculation.`,
  };
}

export const MENTAL_ADVANCED_NODES: MentalNode[] = [
  {
    id: 'm-linear-approx',
    layer: 5,
    category: 'Approximation & Calculus',
    title: 'Anchored Roots & Mental Calculus',
    shortDescription: 'Use first-order tangent lines to approximate square roots, powers, and logarithms to 2–3 digits mentally.',
    prerequisites: ['m-squares-cubes', 'm-factor-divide'],
    supportsStrategyMix: true,
    guide: {
      pattern: 'Non-exact roots ($\\sqrt{83}$), small-perturbation powers ($1.03^6$), or logs near $1$ ($\\ln 1.15$).',
      transformation: '$f(a + \\delta) \\approx f(a) + f\'(a)\\delta$ (especially $\\sqrt{a^2+\\delta} \\approx a + \\frac{\\delta}{2a}$ and $(1+\\varepsilon)^n \\approx 1 + n\\varepsilon$).',
      whyItWorks:
        'Smooth curves are locally straight! Replacing a nonlinear function with its tangent line at a memorized anchor turns calculus into a single mental division.',
      mentalFlow: [
        'Pick the nearest clean anchor where $f(a)$ and $f\'(a)$ are trivial.',
        'Compute the offset $\\delta = x - a$ and multiply by the local slope $f\'(a)$.',
        'Add one curvature term (or note concavity direction) if you want extra precision.',
      ],
      workingMemory: 'Hold the anchor integer while computing one small fraction.',
      pitfalls: [
        'Forgetting the factor of $2$ in the denominator of $\\sqrt{a^2 + \\delta} \\approx a + \\frac{\\delta}{2a}$.',
      ],
      verification: 'Check concavity: $\\sqrt{x}$ and $\\ln x$ bend downward (tangent overestimates); $(1+x)^n$ bends upward (tangent underestimates).',
      workedExamples: [
        {
          problem: '$\\sqrt{83}$',
          steps: ['Anchor at $9^2 = 81$, $\\delta = +2$', '$9 + \\frac{2}{2(9)} = 9 + \\frac{1}{9} \\approx 9.111$'],
          answer: '$9.11$ (exact $9.1104$)',
        },
      ],
    },
    generate: makeLinearApproxProblem,
  },
  {
    id: 'm-exp-growth',
    layer: 5,
    category: 'Exponentials & Logs',
    title: 'Rule of 72, Binary Bridges & Mental Logs',
    shortDescription: 'Estimate doubling times, large powers of two, and base-10 logarithms effortlessly.',
    prerequisites: ['m-squares-cubes', 'm-linear-approx'],
    supportsStrategyMix: true,
    guide: {
      pattern: 'Compounding/decay periods, $2^{24}$–$2^{50}$ in decimal, or $\\log_{10}$ of smooth numbers.',
      transformation: '$t_{\\text{double}} \\approx \\frac{72}{r\\%}$, $2^{10} = 1024 \\approx 10^3$, and $\\log_{10} 2 \\approx 0.301, \\log_{10} 3 \\approx 0.477$.',
      whyItWorks:
        'Exponentials convert multiplicative scaling into additive steps in log space; $2^{10} \\approx 10^3$ is accurate to $2.4\\%$ per decade.',
      mentalFlow: [
        'For doubling/halving times: divide $72$ by the percentage rate.',
        'For $2^n$: peel off multiples of $10$ into $10^3$ chunks, compute $2^{n \\bmod 10}$, and add $+2.4\\%$ per decade if needed.',
        'For $\\log_{10}$: factor into $2, 3, 5, 10$ and sum the known logs.',
      ],
      workingMemory: 'Small integers and 3-digit decimals.',
      pitfalls: [
        'Applying Rule of 72 blindly to huge rates ($>30\\%$) without adjusting toward $\\ln 2 / \\ln(1+r)$.',
      ],
      verification: 'Verify digit count: $\\log_{10}(N)$ lies between $(\\text{digits} - 1)$ and $(\\text{digits})$.',
      workedExamples: [
        {
          problem: '$2^{32}$',
          steps: ['$2^{32} = 2^2 \\times (2^{10})^3 \\approx 4 \\times 10^9$', 'Add $3 \\times 2.4\\% \\approx 7.4\\%$: $4.29 \\times 10^9$'],
          answer: '$\\approx 4.29 \\times 10^9$',
        },
      ],
    },
    generate: makeExpGrowthProblem,
  },
  {
    id: 'm-order-magnitude',
    layer: 5,
    category: 'Approximation & Calculus',
    title: 'Order-of-Magnitude & Compensated Rounding',
    shortDescription: 'Track scientific-notation powers cleanly and cancel rounding errors when estimating products.',
    prerequisites: ['m-compensate', 'm-exp-growth'],
    supportsStrategyMix: true,
    guide: {
      pattern: 'Multi-digit estimations ($643 \\times 387$) or multi-scale scientific notation ratios.',
      transformation: 'Decouple mantissa from $10^k$, and round paired factors in opposite relative directions.',
      whyItWorks:
        'In a product $ab$, small relative errors add: $(1+\\varepsilon_1)(1+\\varepsilon_2) \\approx 1 + \\varepsilon_1 + \\varepsilon_2$. Opposite-sign rounding cancels first-order error.',
      mentalFlow: [
        'Track the net power of $10$ separately from the leading digits.',
        'Round factors cleanly; if both rounded up, shave off the combined percentage overshoot.',
      ],
      workingMemory: 'One mantissa and one exponent integer.',
      pitfalls: [
        'Dropping a sign when subtracting a negative exponent in a denominator.',
      ],
      verification: 'Check upper and lower bounds by rounding both factors down vs both up.',
      workedExamples: [
        {
          problem: '$312 \\times 485$',
          steps: ['Round $312 \\to 300$ ($-4\\%$) and $485 \\to 500$ ($+3\\%$)', '$300 \\times 500 = 150\\,000$ (errors nearly cancel!)'],
          answer: '$\\approx 151\\,000$ (exact $151\\,320$)',
        },
      ],
    },
    generate: makeOrderMagnitudeProblem,
  },
  {
    id: 'm-fermi',
    layer: 6,
    category: 'Applied & Quantitative',
    title: 'Fermi Decomposition & Scaling Laws',
    shortDescription: 'Break unknown physical or real-world quantities into chains of knowable estimates and scaling exponents.',
    prerequisites: ['m-order-magnitude'],
    supportsStrategyMix: false,
    guide: {
      pattern: 'Back-of-the-envelope physical, everyday, or engineering quantities where exact data is unavailable.',
      transformation: 'Factor the target into 3–5 independent sub-estimates whose errors partially cancel (geometric mean of plausible bounds), or extract dimensional scaling $y \\propto x^\\alpha$.',
      whyItWorks:
        'Independent order-of-magnitude errors grow only like $\\sqrt{k}$ rather than $k$, while dimensional analysis and square–cube laws give exact scaling ratios without messy constants.',
      mentalFlow: [
        'Write down the units of the desired quantity first.',
        'Chain factors whose units cancel down to the target unit.',
        'For any uncertain factor, take the geometric mean $\\sqrt{\\text{low} \\cdot \\text{high}}$ of your lower and upper bounds.',
      ],
      workingMemory: 'Keep running powers of 10 separate from rough 1-digit mantissas.',
      pitfalls: [
        'Over-optimizing precision on one factor while another factor is uncertain by $3\\times$.',
        'Forgetting how area ($L^2$) and volume ($L^3$) diverge under rescaling.',
      ],
      verification: 'Always verify final dimensions/units and check absurd upper/lower sanity bounds.',
      workedExamples: [
        {
          problem: 'Mass of air in a $5 \\times 4 \\times 2.5\\text{ m}$ room',
          steps: ['Volume $= 50\\text{ m}^3$', 'Air density $\\approx 1.2\\text{ kg/m}^3$', '$50 \\times 1.2 = 60\\text{ kg}$'],
          answer: '$60\\text{ kg}$',
        },
      ],
    },
    generate: makeFermiProblem,
  },
  {
    id: 'm-rates-finance',
    layer: 6,
    category: 'Applied & Quantitative',
    title: 'Rates, Composition & Harmonic Averages',
    shortDescription: 'Navigate speed/distance/time, successive percentage shifts, and equal-distance rate averages without traps.',
    prerequisites: ['m-percent-switch', 'm-factor-divide'],
    supportsStrategyMix: true,
    guide: {
      pattern: 'Travel rates, successive percentage rises/drops, and round-trip average speeds.',
      transformation: 'Successive changes: $p + q + \\frac{pq}{100}$; equal-distance average speed: $\\frac{2v_1v_2}{v_1+v_2}$.',
      whyItWorks:
        'Percentages act multiplicatively rather than additively, and averaging rates over equal distances weights each speed by time spent ($t = d/v$), yielding the harmonic mean.',
      mentalFlow: [
        'Spot whether changes compound multiplicatively or average over equal distance vs equal time.',
        'Apply the exact two-term composition formula or convert minutes to clean fractions of an hour.',
      ],
      workingMemory: 'Two small terms at a time.',
      pitfalls: [
        'Thinking $+20\\%$ followed by $-20\\%$ returns to $0\\%$ (it drops by $4\\%$).',
        'Taking the arithmetic mean of round-trip speeds instead of the harmonic mean.',
      ],
      verification: 'Test on a concrete round number ($100$ dollars or $120$ km) to verify direction.',
      workedExamples: [
        {
          problem: '$+20\\%$ then $-20\\%$',
          steps: ['$20 + (-20) + \\frac{(20)(-20)}{100} = -4\\%$'],
          answer: '$-4\\%$',
        },
      ],
    },
    generate: makeRatesFinanceProblem,
  },
  {
    id: 'm-verification',
    layer: 6,
    category: 'Verification',
    title: 'Rapid Sanity Checks & Error Detection',
    shortDescription: 'Audit any calculation in seconds using ones-digit parity, magnitude bounds, and casting out nines.',
    prerequisites: ['m-divisibility-mod', 'm-order-magnitude'],
    supportsStrategyMix: false,
    guide: {
      pattern: 'Checking your own mental calculations or spotting errors in invoices, estimates, and intermediate steps.',
      transformation: 'Apply cheap independent invariants: $(a \\bmod 10)(b \\bmod 10) \\equiv ab \\pmod{10}$ and $\\text{dr}(a)\\text{dr}(b) \\equiv \\text{dr}(ab) \\pmod 9$.',
      whyItWorks:
        'A ring homomorphism ($\\mathbb{Z} \\to \\mathbb{Z}/9\\mathbb{Z}$ or $\\mathbb{Z}/10\\mathbb{Z}$) preserves sums and products — if the reduced check fails, the full answer is guaranteed wrong.',
      mentalFlow: [
        'Check leading magnitude first (right number of digits?).',
        'Check the ones digit / parity.',
        'Cast out nines (reduce both operands and the claimed answer to single-digit roots mod $9$).',
      ],
      workingMemory: 'Only single digits $0$–$9$.',
      pitfalls: [
        'Remembering that passing mod-9 is necessary, not 100% sufficient (transposing two adjacent digits leaves the digit sum unchanged — pair with magnitude and mod-11 if critical!).',
      ],
      verification: 'If any single invariant disagrees, the calculation is 100% guaranteed to contain an error.',
      workedExamples: [
        {
          problem: 'Check $47 \\times 38 = 1796$',
          steps: ['Ones digit: $7 \\times 8 = 56 \\to 6$ (passes)', 'Mod 9: $\\text{dr}(47)=2$, $\\text{dr}(38)=2 \\implies 4$; $\\text{dr}(1796)=5 \\neq 4$!'],
          answer: 'Definitely wrong (true product is $1786$)',
        },
      ],
    },
    generate: makeVerificationProblem,
  },
];
