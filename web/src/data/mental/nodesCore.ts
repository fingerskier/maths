import type { Difficulty, GeneratedMentalProblem, MentalNode } from '../../types/study';
import { digitalRoot, pick, randInt, type Rng, uid } from '../../lib/rng';

function makeComplementsProblem(difficulty: Difficulty, rng: Rng): GeneratedMentalProblem {
  const base = difficulty === 'warmup' ? 100 : difficulty === 'standard' ? 1000 : 10000;
  const min = difficulty === 'warmup' ? 12 : difficulty === 'standard' ? 113 : 1234;
  const max = base - 11;
  let sub = randInt(rng, min, max);
  if (sub % 10 === 0) sub += randInt(rng, 1, 9);

  // Occasionally add a slight overshoot like 1002 - 987
  const overshoot = difficulty !== 'warmup' && rng() < 0.35 ? randInt(rng, 2, 18) : 0;
  const top = base + overshoot;
  const answer = top - sub;

  const digits = String(sub).padStart(String(base).length - 1, '0').split('').map(Number);
  const compDigits = digits.map((d, idx) => (idx === digits.length - 1 ? 10 - d : 9 - d));
  const baseComp = base - sub;

  return {
    instanceId: uid('mcomp'),
    nodeId: 'm-complements',
    difficulty,
    prompt: `Compute $${top.toLocaleString('en-US')} - ${sub.toLocaleString('en-US')}$ mentally.`,
    contextNote: 'Exact answer',
    answer: { kind: 'number', value: answer, display: String(answer) },
    hints: [
      {
        title: 'Anchor to the clean power of 10',
        body:
          overshoot > 0
            ? `Treat $${top}$ as $${base} + ${overshoot}$. Find the distance from $${sub}$ up to $${base}$ first, then add $${overshoot}$.`
            : `Instead of borrowing right-to-left, ask what each digit needs to reach $9$ (and $10$ in the ones place).`,
      },
      {
        title: 'Read the complement left-to-right',
        body: `For $${base} - ${sub}$, pair each leading digit with $9$ and the final non-zero digit with $10$: digits $${compDigits.join(', ')}$ give $${baseComp}$.`,
      },
      {
        title: 'Finish the adjustment',
        body:
          overshoot > 0
            ? `Now add the extra $${overshoot}$: $${baseComp} + ${overshoot} = ${answer}$.`
            : `Read those complement digits directly as $${baseComp}$.`,
      },
    ],
    solutionSteps: [
      {
        label: 'Complement to base',
        content: `From $${sub}$ up to $${base}$: pair leading digits to $9$ and the ones digit to $10$ $\\Rightarrow ${baseComp}$.`,
      },
      ...(overshoot > 0
        ? [
            {
              label: 'Add overshoot',
              content: `Since $${top} = ${base} + ${overshoot}$, add $${baseComp} + ${overshoot} = ${answer}$.`,
            },
          ]
        : []),
    ],
    alternativePaths: [
      {
        label: 'Count up by friendly jumps',
        steps: [
          `Jump from $${sub}$ to the next ten ($+${10 - (sub % 10)}$), then up to $${base}$, then $+${overshoot}$ if needed.`,
        ],
      },
    ],
    verificationCheck: `Add back: $${sub} + ${answer} = ${top}$ (ones digits: $${sub % 10} + ${answer % 10} = ${(sub % 10) + (answer % 10)}$).`,
    patternReveal: `Subtraction from a power of $10$ (or just above one) turns borrowing into direct complementation.`,
  };
}

function makeSquaresCubesProblem(difficulty: Difficulty, rng: Rng): GeneratedMentalProblem {
  const modeRoll = rng();
  if (modeRoll < 0.45) {
    const n =
      difficulty === 'warmup'
        ? randInt(rng, 11, 20)
        : difficulty === 'standard'
          ? randInt(rng, 16, 32)
          : randInt(rng, 25, 45);
    const ans = n * n;
    const anchor = Math.round(n / 10) * 10;
    const d = n - anchor;
    return {
      instanceId: uid('msq'),
      nodeId: 'm-squares-cubes',
      difficulty,
      prompt: `Evaluate $${n}^2$ mentally.`,
      contextNote: 'Exact answer',
      answer: { kind: 'number', value: ans, display: String(ans) },
      hints: [
        {
          title: 'Anchor to a nearby multiple of 10',
          body: `Compare $${n}$ to $${anchor}$: the offset is $${d >= 0 ? `+${d}` : d}$.`,
        },
        {
          title: 'Apply the square expansion',
          body: `Use $(${anchor} ${d >= 0 ? '+' : '-'} ${Math.abs(d)})^2 = ${anchor}^2 ${d >= 0 ? '+' : '-'} 2(${anchor})(${Math.abs(d)}) + ${Math.abs(d)}^2$.`,
        },
        {
          title: 'Combine the three terms',
          body: `$${anchor * anchor} ${d >= 0 ? '+' : '-'} ${Math.abs(2 * anchor * d)} + ${d * d}$.`,
        },
      ],
      solutionSteps: [
        {
          label: 'Expand around anchor',
          content: `$${n}^2 = (${anchor} ${d >= 0 ? '+' : '-'} ${Math.abs(d)})^2 = ${anchor * anchor} ${d >= 0 ? '+' : '-'} ${Math.abs(2 * anchor * d)} + ${d * d} = ${ans}$.`,
        },
      ],
      alternativePaths: [
        {
          label: 'Step from a known neighbor',
          steps: [
            `Recall $(k+1)^2 = k^2 + 2k + 1$, so $${n}^2 = ${n - 1}^2 + ${n - 1} + ${n} = ${(n - 1) * (n - 1)} + ${2 * n - 1} = ${ans}$.`,
          ],
        },
      ],
      verificationCheck: `Last digit of $${n}^2$ matches $(${n % 10})^2 \\bmod 10 = ${(n * n) % 10}$; digital root of $${ans}$ is $${digitalRoot(ans)}$.`,
      patternReveal: `Memorized anchor squares plus $a^2 \\pm 2ad + d^2$ make nearby squares instant.`,
    };
  }

  if (modeRoll < 0.75) {
    const exp =
      difficulty === 'warmup'
        ? randInt(rng, 5, 10)
        : difficulty === 'standard'
          ? randInt(rng, 9, 14)
          : randInt(rng, 12, 16);
    const ans = 2 ** exp;
    const extra = exp - 10;
    return {
      instanceId: uid('mpow2'),
      nodeId: 'm-squares-cubes',
      difficulty,
      prompt: `Evaluate $2^{${exp}}$ mentally.`,
      contextNote: 'Exact answer',
      answer: { kind: 'number', value: ans, display: String(ans) },
      hints: [
        {
          title: 'Use $2^{10} = 1024$ as a landmark',
          body:
            exp >= 10
              ? `Split $2^{${exp}} = 2^{10} \\cdot 2^{${extra}} = 1024 \\times ${2 ** extra}$.`
              : `Step from $2^5 = 32$ or halve down from $2^{10} = 1024$.`,
        },
        {
          title: 'Multiply the clean pieces',
          body:
            exp >= 10
              ? `Compute $1000 \\times ${2 ** extra} + 24 \\times ${2 ** extra}$.`
              : `Double step-by-step from $2^5 = 32$ (${exp - 5} doublings).`,
        },
      ],
      solutionSteps: [
        {
          label: 'Landmark scaling',
          content:
            exp >= 10
              ? `$2^{${exp}} = 2^{${extra}} \\times 1024 = ${2 ** extra} \\times 1000 + ${2 ** extra} \\times 24 = ${2 ** extra * 1000} + ${2 ** extra * 24} = ${ans}$.`
              : `$2^{${exp}} = ${ans}$.`,
        },
      ],
      verificationCheck: `Last digits of $2^n$ cycle $2, 4, 8, 6$ every 4 steps: $${exp} \\bmod 4 = ${exp % 4}$, giving last digit $${ans % 10}$.`,
      patternReveal: `Anchoring to $2^{10} = 1024$ turns powers of two into tiny multiplications by $1000 + 24$.`,
    };
  }

  const c = difficulty === 'warmup' ? randInt(rng, 3, 8) : difficulty === 'standard' ? randInt(rng, 6, 12) : randInt(rng, 9, 15);
  const ans = c * c * c;
  return {
    instanceId: uid('mcube'),
    nodeId: 'm-squares-cubes',
    difficulty,
    prompt: `Evaluate $${c}^3$ mentally.`,
    contextNote: 'Exact answer',
    answer: { kind: 'number', value: ans, display: String(ans) },
    hints: [
      {
        title: 'Start from the known square',
        body: `First recall $${c}^2 = ${c * c}$, then multiply by $${c}$.`,
      },
      {
        title: 'Split the multiplication',
        body:
          c >= 10
            ? `$${c * c} \\times ${c} = ${c * c} \\times 10 + ${c * c} \\times ${c - 10} = ${c * c * 10} + ${c * c * (c - 10)}$.`
            : `Compute $${c * c} \\times ${c} = ${ans}$.`,
      },
    ],
    solutionSteps: [
      {
        label: 'Square then scale',
        content: `$${c}^2 = ${c * c}$, and $${c * c} \\times ${c} = ${ans}$.`,
      },
    ],
    verificationCheck: `Digital root check: $(${digitalRoot(c)})^3 \\equiv ${digitalRoot(ans)} \\pmod 9$.`,
    patternReveal: `Fluent small squares and cubes serve as instant landmarks for roots, scaling laws, and factoring.`,
  };
}

function makeEquivProblem(difficulty: Difficulty, rng: Rng): GeneratedMentalProblem {
  const pool: { pct: string; num: number; den: number; multRange: [number, number] }[] =
    difficulty === 'warmup'
      ? [
          { pct: '25%', num: 1, den: 4, multRange: [6, 24] },
          { pct: '75%', num: 3, den: 4, multRange: [4, 20] },
          { pct: '20%', num: 1, den: 5, multRange: [7, 25] },
          { pct: '50%', num: 1, den: 2, multRange: [15, 65] },
        ]
      : difficulty === 'standard'
        ? [
            { pct: '12.5%', num: 1, den: 8, multRange: [5, 22] },
            { pct: '37.5%', num: 3, den: 8, multRange: [4, 16] },
            { pct: '62.5%', num: 5, den: 8, multRange: [4, 16] },
            { pct: '33.33...% (1/3)', num: 1, den: 3, multRange: [12, 42] },
            { pct: '66.67% (2/3)', num: 2, den: 3, multRange: [9, 36] },
            { pct: '16.67% (1/6)', num: 1, den: 6, multRange: [8, 28] },
          ]
        : [
            { pct: '87.5%', num: 7, den: 8, multRange: [6, 24] },
            { pct: '83.33...% (5/6)', num: 5, den: 6, multRange: [6, 24] },
            { pct: '6.25%', num: 1, den: 16, multRange: [5, 18] },
            { pct: '14.2857...% (1/7)', num: 1, den: 7, multRange: [8, 26] },
            { pct: '8.33...% (1/12)', num: 1, den: 12, multRange: [7, 25] },
          ];

  const choice = pick(rng, pool);
  const k = randInt(rng, choice.multRange[0], choice.multRange[1]);
  const whole = choice.den * k;
  const ans = choice.num * k;

  return {
    instanceId: uid('meq'),
    nodeId: 'm-equiv',
    difficulty,
    prompt: `Find $${choice.pct.replace('%', '\\%')}$ of $${whole}$ mentally.`,
    contextNote: 'Exact answer',
    answer: { kind: 'number', value: ans, display: String(ans) },
    hints: [
      {
        title: 'Switch representation',
        body: `Don't multiply decimals — convert $${choice.pct.replace('%', '\\%')}$ into a simple fraction.`,
      },
      {
        title: 'Apply the fraction equivalence',
        body: `$${choice.pct.replace('%', '\\%')} = \\frac{${choice.num}}{${choice.den}}$. Divide $${whole}$ by $${choice.den}$ first.`,
      },
      {
        title: 'Scale by the numerator',
        body: `$${whole} \\div ${choice.den} = ${k}$, then $${k} \\times ${choice.num} = ${ans}$.`,
      },
    ],
    solutionSteps: [
      {
        label: 'Convert percent to fraction',
        content: `$${choice.pct.replace('%', '\\%')} = \\frac{${choice.num}}{${choice.den}}$.`,
      },
      {
        label: 'Divide then multiply',
        content: `$\\frac{${choice.num}}{${choice.den}} \\times ${whole} = ${choice.num} \\times (${whole} \\div ${choice.den}) = ${choice.num} \\times ${k} = ${ans}$.`,
      },
    ],
    alternativePaths:
      choice.num === choice.den - 1
        ? [
            {
              label: 'Subtract the complement fraction',
              steps: [
                `Since $\\frac{${choice.num}}{${choice.den}} = 1 - \\frac{1}{${choice.den}}$, compute $${whole} - ${k} = ${ans}$.`,
              ],
            },
          ]
        : undefined,
    verificationCheck: `Magnitude check: $\\frac{${choice.num}}{${choice.den}} \\approx ${((choice.num / choice.den) * 100).toFixed(0)}\\%$ of $${whole}$ is close to $${ans}$.`,
    patternReveal: `Recognizing fraction–decimal–percentage equivalences converts ugly decimal multiplication into clean division.`,
  };
}

function makeCompensateProblem(difficulty: Difficulty, rng: Rng): GeneratedMentalProblem {
  const isAdd = rng() < 0.55;
  if (isAdd) {
    const base =
      difficulty === 'warmup'
        ? pick(rng, [40, 50, 60, 70, 80, 90, 100])
        : difficulty === 'standard'
          ? pick(rng, [200, 300, 400, 500, 600, 700, 800])
          : pick(rng, [1000, 2000, 3000, 4000, 5000]);
    const gap = difficulty === 'warmup' ? randInt(rng, 1, 3) : randInt(rng, 2, 14);
    const a = base - gap;
    const b =
      difficulty === 'warmup'
        ? randInt(rng, 23, 88)
        : difficulty === 'standard'
          ? randInt(rng, 134, 687)
          : randInt(rng, 642, 3891);
    const ans = a + b;
    const shiftedB = b - gap;

    return {
      instanceId: uid('mcompadd'),
      nodeId: 'm-compensate',
      difficulty,
      prompt: `Compute $${a} + ${b}$ mentally.`,
      contextNote: 'Exact answer',
      answer: { kind: 'number', value: ans, display: String(ans) },
      hints: [
        {
          title: 'Spot the near-round number',
          body: `$${a}$ is only $${gap}$ away from $${base}$.`,
        },
        {
          title: 'Shift value between addends',
          body: `Move $${gap}$ from $${b}$ over to $${a}$: $(${a} + ${gap}) + (${b} - ${gap}) = ${base} + ${shiftedB}$.`,
        },
        {
          title: 'Read off the sum',
          body: `$${base} + ${shiftedB} = ${ans}$.`,
        },
      ],
      solutionSteps: [
        {
          label: 'Round and balance',
          content: `$${a} + ${b} = (${a} + ${gap}) + (${b} - ${gap}) = ${base} + ${shiftedB} = ${ans}$.`,
        },
      ],
      alternativePaths: [
        {
          label: 'Overshoot then subtract',
          steps: [`Compute $${base} + ${b} = ${base + b}$, then subtract $${gap}$ to get $${ans}$.`],
        },
      ],
      verificationCheck: `Ones digit check: $${a % 10} + ${b % 10} = ${(a % 10) + (b % 10)} \\equiv ${ans % 10} \\pmod{10}$.`,
      patternReveal: `When one addend sits just below a round number, transferring the small gap eliminates carries completely.`,
    };
  }

  // Multiplication by a near-round number (e.g. 49 * 37 or 98 * 43)
  const roundFactor =
    difficulty === 'warmup'
      ? pick(rng, [20, 30, 50, 100])
      : difficulty === 'standard'
        ? pick(rng, [50, 100, 200])
        : pick(rng, [100, 200, 500, 1000]);
  const delta = difficulty === 'warmup' ? pick(rng, [-1, 1]) : pick(rng, [-3, -2, -1, 1, 2, 3]);
  const a = roundFactor + delta;
  const b = difficulty === 'warmup' ? randInt(rng, 12, 34) : difficulty === 'standard' ? randInt(rng, 17, 68) : randInt(rng, 23, 87);
  const ans = a * b;
  const mainTerm = roundFactor * b;
  const corr = Math.abs(delta) * b;
  const sign = delta > 0 ? '+' : '-';

  return {
    instanceId: uid('mcompmul'),
    nodeId: 'm-compensate',
    difficulty,
    prompt: `Compute $${a} \\times ${b}$ mentally.`,
    contextNote: 'Exact answer',
    answer: { kind: 'number', value: ans, display: String(ans) },
    hints: [
      {
        title: 'Notice how close one factor is to a round benchmark',
        body: `$${a} = ${roundFactor} ${sign} ${Math.abs(delta)}$.`,
      },
      {
        title: 'Distribute across the small correction',
        body: `$${a} \\times ${b} = (${roundFactor} \\times ${b}) ${sign} (${Math.abs(delta)} \\times ${b})$.`,
      },
      {
        title: 'Combine the benchmark and correction',
        body: `$${mainTerm} ${sign} ${corr} = ${ans}$.`,
      },
    ],
    solutionSteps: [
      {
        label: 'Benchmark product',
        content: `$${roundFactor} \\times ${b} = ${mainTerm}$.`,
      },
      {
        label: 'Apply compensation',
        content: `$${mainTerm} ${sign} ${Math.abs(delta)} \\times ${b} = ${mainTerm} ${sign} ${corr} = ${ans}$.`,
      },
    ],
    verificationCheck: `Digital root check: $${digitalRoot(a)} \\times ${digitalRoot(b)} \\equiv ${digitalRoot(ans)} \\pmod 9$, and last digit is $(${a % 10} \\times ${b % 10}) \\bmod 10 = ${ans % 10}$.`,
    patternReveal: `Rounding a near-benchmark factor turns an awkward product into one easy scaling plus a tiny correction.`,
  };
}

function makeDecomposeProblem(difficulty: Difficulty, rng: Rng): GeneratedMentalProblem {
  const a =
    difficulty === 'warmup'
      ? randInt(rng, 12, 29)
      : difficulty === 'standard'
        ? randInt(rng, 22, 68)
        : randInt(rng, 34, 96);
  const b =
    difficulty === 'warmup'
      ? randInt(rng, 6, 14)
      : difficulty === 'standard'
        ? randInt(rng, 13, 39)
        : randInt(rng, 24, 78);

  const ans = a * b;
  const tens = Math.floor(a / 10) * 10;
  const ones = a % 10;
  const useSub = ones >= 7;
  const pivot = useSub ? tens + 10 : tens;
  const rem = useSub ? pivot - a : ones;
  const op = useSub ? '-' : '+';

  return {
    instanceId: uid('mdec'),
    nodeId: 'm-decompose',
    difficulty,
    prompt: `Compute $${a} \\times ${b}$ mentally.`,
    contextNote: 'Exact answer',
    answer: { kind: 'number', value: ans, display: String(ans) },
    hints: [
      {
        title: 'Choose a clean split',
        body: `Break $${a}$ into a round tens piece and a small digit: $${a} = ${pivot} ${op} ${rem}$.`,
      },
      {
        title: 'Multiply the round part first',
        body: `$${pivot} \\times ${b} = ${pivot * b}$, leaving $${op} ${rem} \\times ${b}$.`,
      },
      {
        title: 'Compute and combine the remainder',
        body: `$${rem} \\times ${b} = ${rem * b}$, so $${pivot * b} ${op} ${rem * b} = ${ans}$.`,
      },
    ],
    solutionSteps: [
      {
        label: 'Decompose',
        content: `Write $${a} = ${pivot} ${op} ${rem}$.`,
      },
      {
        label: 'Compute chunks',
        content: `$${pivot} \\times ${b} = ${pivot * b}$ and $${rem} \\times ${b} = ${rem * b}$.`,
      },
      {
        label: 'Recombine',
        content: `$${pivot * b} ${op} ${rem * b} = ${ans}$.`,
      },
    ],
    alternativePaths: [
      {
        label: 'Split the other factor instead',
        steps: [
          `Write $${b} = ${Math.floor(b / 10) * 10} + ${b % 10}$: $${a} \\times ${Math.floor(b / 10) * 10} + ${a} \\times ${b % 10} = ${a * Math.floor(b / 10) * 10} + ${a * (b % 10)} = ${ans}$.`,
        ],
      },
    ],
    verificationCheck: `Magnitude check: $\\approx ${pivot} \\times ${b} = ${pivot * b}$; mod-9 check: $${digitalRoot(a)} \\times ${digitalRoot(b)} \\equiv ${digitalRoot(ans)} \\pmod 9$.`,
    patternReveal: `Breaking one factor into a round anchor plus or minus a small remainder keeps working memory to just two numbers.`,
  };
}

function makeDoubleHalveProblem(difficulty: Difficulty, rng: Rng): GeneratedMentalProblem {
  const scenarios =
    difficulty === 'warmup'
      ? [
          { b: 25, multOf: 4, kMin: 3, kMax: 15 },
          { b: 5, multOf: 2, kMin: 11, kMax: 39 },
          { b: 15, multOf: 2, kMin: 6, kMax: 24 },
        ]
      : difficulty === 'standard'
        ? [
            { b: 25, multOf: 4, kMin: 7, kMax: 28 },
            { b: 35, multOf: 2, kMin: 6, kMax: 24 },
            { b: 45, multOf: 2, kMin: 6, kMax: 19 },
            { b: 125, multOf: 8, kMin: 2, kMax: 12 },
          ]
        : [
            { b: 125, multOf: 8, kMin: 5, kMax: 21 },
            { b: 75, multOf: 4, kMin: 5, kMax: 24 },
            { b: 35, multOf: 4, kMin: 5, kMax: 18 },
            { b: 55, multOf: 4, kMin: 4, kMax: 15 },
          ];

  const sc = pick(rng, scenarios);
  const k = randInt(rng, sc.kMin, sc.kMax);
  const a = k * sc.multOf;
  const b = sc.b;
  const ans = a * b;
  const transformedB = b * sc.multOf;

  return {
    instanceId: uid('mdh'),
    nodeId: 'm-double-halve',
    difficulty,
    prompt: `Compute $${a} \\times ${b}$ mentally.`,
    contextNote: 'Exact answer',
    answer: { kind: 'number', value: ans, display: String(ans) },
    hints: [
      {
        title: 'Look for hidden factors of 2 and 5',
        body: `$${b}$ ends in $5$, while $${a}$ is divisible by $${sc.multOf}$. Shift that factor of $${sc.multOf}$ over!`,
      },
      {
        title: 'Reassociate the product',
        body: `Rewrite $${a} \\times ${b} = ${k} \\times (${sc.multOf} \\times ${b}) = ${k} \\times ${transformedB}$.`,
      },
      {
        title: 'Finish the simplified product',
        body: `$${k} \\times ${transformedB} = ${ans}$.`,
      },
    ],
    solutionSteps: [
      {
        label: 'Halve & double (transfer factors of 2)',
        content: `Divide $${a}$ by $${sc.multOf}$ to get $${k}$, and multiply $${b}$ by $${sc.multOf}$ to get $${transformedB}$.`,
      },
      {
        label: 'Multiply clean pair',
        content: `$${a} \\times ${b} = ${k} \\times ${transformedB} = ${ans}$.`,
      },
    ],
    alternativePaths: [
      {
        label: 'Step one halving/doubling at a time',
        steps: [
          `Repeatedly halve the even number and double the 5-ending number until a clean multiple of $10$ or $100$ appears.`,
        ],
      },
    ],
    verificationCheck: `Since $${sc.multOf} \\times ${b} = ${transformedB}$, the product must end in $${ans % 100 === 0 ? '00' : '0'}$ and divide cleanly by $${k}$.`,
    patternReveal: `Pairing factors of $2$ with factors of $5$ collapses products into clean powers of $10$.`,
  };
}

function makeFactorDivideProblem(difficulty: Difficulty, rng: Rng): GeneratedMentalProblem {
  const mode = rng() < 0.6 ? 'factor' : 'scale';
  if (mode === 'factor') {
    const pairs: [number, number][] =
      difficulty === 'warmup'
        ? [
            [3, 5],
            [4, 5],
            [3, 4],
            [2, 7],
          ]
        : difficulty === 'standard'
          ? [
              [5, 7],
              [6, 7],
              [4, 9],
              [5, 9],
              [3, 8],
            ]
          : [
              [7, 8],
              [6, 9],
              [7, 9],
              [5, 12],
              [8, 9],
            ];
    const [f1, f2] = pick(rng, pairs);
    const divisor = f1 * f2;
    const quotient = difficulty === 'warmup' ? randInt(rng, 6, 18) : difficulty === 'standard' ? randInt(rng, 9, 28) : randInt(rng, 12, 36);
    const dividend = divisor * quotient;
    const mid = dividend / f1;

    return {
      instanceId: uid('mfdiv'),
      nodeId: 'm-factor-divide',
      difficulty,
      prompt: `Compute $${dividend.toLocaleString('en-US')} \\div ${divisor}$ mentally.`,
      contextNote: 'Exact answer',
      answer: { kind: 'number', value: quotient, display: String(quotient) },
      hints: [
        {
          title: 'Factor the divisor',
          body: `Instead of dividing by $${divisor}$ all at once, notice $${divisor} = ${f1} \\times ${f2}$.`,
        },
        {
          title: 'Divide in two easy stages',
          body: `First divide $${dividend} \\div ${f1} = ${mid}$.`,
        },
        {
          title: 'Second division',
          body: `Now divide $${mid} \\div ${f2} = ${quotient}$.`,
        },
      ],
      solutionSteps: [
        {
          label: 'Split divisor',
          content: `$${divisor} = ${f1} \\times ${f2}$, so $${dividend} \\div ${divisor} = (${dividend} \\div ${f1}) \\div ${f2}$.`,
        },
        {
          label: 'Sequential division',
          content: `$${dividend} \\div ${f1} = ${mid}$, then $${mid} \\div ${f2} = ${quotient}$.`,
        },
      ],
      alternativePaths: [
        {
          label: 'Reverse the division order',
          steps: [`Divide by $${f2}$ first ($${dividend} \\div ${f2} = ${dividend / f2}$), then divide by $${f1}$ to get $${quotient}$.`],
        },
      ],
      verificationCheck: `Inverse check: $${quotient} \\times ${divisor} = ${dividend}$.`,
      patternReveal: `Composite divisors split into small sequential single-digit divisions.`,
    };
  }

  // Scale numerator & denominator to divide by 10/100/1000 (e.g. n / 25 = 4n / 100)
  const scaleOptions =
    difficulty === 'warmup'
      ? [{ d: 5, s: 2, base: 10 }]
      : difficulty === 'standard'
        ? [
            { d: 25, s: 4, base: 100 },
            { d: 50, s: 2, base: 100 },
          ]
        : [
            { d: 125, s: 8, base: 1000 },
            { d: 25, s: 4, base: 100 },
          ];
  const sc = pick(rng, scaleOptions);
  const numerator =
    sc.d === 5
      ? randInt(rng, 21, 94) * 5
      : sc.d === 125
        ? randInt(rng, 3, 24) * 125
        : randInt(rng, 5, 48) * 25;
  const quotient = numerator / sc.d;
  const scaled = numerator * sc.s;

  return {
    instanceId: uid('msdiv'),
    nodeId: 'm-factor-divide',
    difficulty,
    prompt: `Compute $${numerator.toLocaleString('en-US')} \\div ${sc.d}$ mentally.`,
    contextNote: 'Exact answer',
    answer: { kind: 'number', value: quotient, display: String(quotient) },
    hints: [
      {
        title: 'Turn division into multiplication',
        body: `Multiply both numbers by $${sc.s}$ so the divisor becomes $${sc.base}$.`,
      },
      {
        title: 'Scale the numerator',
        body: `$${numerator} \\times ${sc.s} = ${scaled}$.`,
      },
      {
        title: 'Shift the decimal point',
        body: `$${scaled} \\div ${sc.base} = ${quotient}$.`,
      },
    ],
    solutionSteps: [
      {
        label: 'Normalize denominator',
        content: `$\\frac{${numerator}}{${sc.d}} = \\frac{${numerator} \\times ${sc.s}}{${sc.base}} = \\frac{${scaled}}{${sc.base}} = ${quotient}$.`,
      },
    ],
    verificationCheck: `Inverse check: $${quotient} \\times ${sc.d} = ${numerator}$.`,
    patternReveal: `Dividing by $5$, $25$, or $125$ is just multiplying by $2$, $4$, or $8$ and shifting the decimal point.`,
  };
}

export const MENTAL_CORE_NODES: MentalNode[] = [
  {
    id: 'm-complements',
    layer: 1,
    category: 'Number Fluency',
    title: 'Base Complements & Number Bonds',
    shortDescription: 'Subtract from powers of 10 without borrowing by reading digit complements left-to-right.',
    prerequisites: [],
    supportsStrategyMix: true,
    guide: {
      pattern: 'Any subtraction from $100, 1000, 10\\,000$ — or from a number sitting just above one (like $1002 - 987$).',
      transformation: '$10^k - n = (99\\ldots9 - n) + 1$, then add any overshoot above $10^k$.',
      whyItWorks:
        'Writing $1000 = 999 + 1$ guarantees no digit of $n$ can exceed $9$, eliminating carries/borrows completely. Adding $1$ at the end simply changes the last non-zero digit complement from $9$ to $10$.',
      mentalFlow: [
        'Subtract each leading digit from $9$, moving left-to-right.',
        'Subtract the final non-zero digit from $10$.',
        'If the starting number exceeded the power of 10 (e.g. $1004$), add that small overshoot at the end.',
      ],
      workingMemory: 'Near zero — you speak or visualize digits left-to-right without storing borrows.',
      pitfalls: [
        'Forgetting trailing zeros: in $1000 - 470$, apply "from 10" to the $7$, keeping the trailing $0$ ($530$).',
        'Subtracting the last digit from $9$ instead of $10$.',
      ],
      verification: 'Add your result back to the subtracted number — every column should sum cleanly to $9$ (and $10$ in the ones place).',
      workedExamples: [
        {
          problem: '$1000 - 638$',
          steps: ['Leading digits from 9: $9-6=3$, $9-3=6$', 'Last digit from 10: $10-8=2$'],
          answer: '$362$',
        },
        {
          problem: '$1002 - 987$',
          steps: ['Distance from $987$ to $1000$ is $13$', 'Add the overshoot $+2$: $13 + 2$'],
          answer: '$15$',
        },
      ],
    },
    generate: makeComplementsProblem,
  },
  {
    id: 'm-squares-cubes',
    layer: 1,
    category: 'Number Fluency',
    title: 'Squares, Cubes & Powers of Two',
    shortDescription: 'Build instant landmarks for squares, cubes, and binary powers that anchor harder calculations.',
    prerequisites: [],
    supportsStrategyMix: false,
    guide: {
      pattern: 'Direct squares ($11^2$–$45^2$), cubes ($3^3$–$15^3$), and powers of two ($2^5$–$2^{16}$).',
      transformation: 'Anchor to nearby multiples of $10$ via $(a \\pm d)^2$, or bridge binary via $2^{10} = 1024$.',
      whyItWorks:
        'Memorized numerical landmarks act like lookup tables for working memory: once $2^{10}=1024$ and squares to $25^2$ are automatic, nearby powers and roots take a single mental step.',
      mentalFlow: [
        'Pick the closest memorized landmark ($20^2, 25^2, 30^2$, or $2^{10}=1024$).',
        'Step from the landmark using a single additive or multiplicative adjustment.',
      ],
      workingMemory: 'Hold at most two chunks: the landmark value and the small offset.',
      pitfalls: [
        'Forgetting the factor of $2$ in the cross-term $2ad$ of $(a+d)^2$.',
        'Confusing $2^{12} = 4096$ with $2^{11} = 2048$.',
      ],
      verification: 'Check the last digit (squares only end in $0,1,4,5,6,9$; powers of $2$ cycle $2,4,8,6$).',
      workedExamples: [
        {
          problem: '$2^{13}$',
          steps: ['$2^{13} = 2^3 \\times 2^{10} = 8 \\times 1024$', '$8000 + 192$'],
          answer: '$8192$',
        },
      ],
    },
    generate: makeSquaresCubesProblem,
  },
  {
    id: 'm-equiv',
    layer: 1,
    category: 'Number Fluency',
    title: 'Fraction–Decimal–Percent Bridges',
    shortDescription: 'Switch seamlessly between decimals, percentages, and small fractions to avoid messy arithmetic.',
    prerequisites: [],
    supportsStrategyMix: true,
    guide: {
      pattern: 'Percentages like $12.5\\%, 37.5\\%, 62.5\\%, 75\\%, 83.\\overline{3}\\%, 6.25\\%$ or repeating decimals of $1/3, 1/6, 1/7, 1/8, 1/12$.',
      transformation: 'Replace the decimal/percent with $\\frac{p}{q}$, divide by $q$ first, then multiply by $p$.',
      whyItWorks:
        'Division by a small integer ($3, 4, 6, 8, 12$) shrinks the working number before multiplying, keeping mental numbers tiny.',
      mentalFlow: [
        'Recognize the exact fraction equivalent ($37.5\\% = 3/8$, $83.\\overline{3}\\% = 5/6$).',
        'Divide the target number by the denominator first.',
        'Multiply the small quotient by the numerator (or subtract $1/q$ from the whole when $p = q-1$).',
      ],
      workingMemory: 'Only one intermediate quotient needs to be remembered.',
      pitfalls: [
        'Multiplying by the numerator before dividing makes intermediate numbers unnecessarily large.',
        'Confusing $1/6 = 16.\\overline{6}\\%$ with $1/8 = 12.5\\%$.',
      ],
      verification: 'Estimate roughly (e.g., $62.5\\%$ is a bit more than half) to confirm the scale.',
      workedExamples: [
        {
          problem: '$75\\%$ of $48$',
          steps: ['Switch $75\\% \\to \\frac{3}{4}$', '$48 \\div 4 = 12$, then $12 \\times 3$'],
          answer: '$36$',
        },
      ],
    },
    generate: makeEquivProblem,
  },
  {
    id: 'm-compensate',
    layer: 2,
    category: 'Primitive Transformations',
    title: 'Round & Compensate',
    shortDescription: 'Shift an operand to a clean round number and apply a tiny balancing adjustment.',
    prerequisites: ['m-complements'],
    supportsStrategyMix: true,
    guide: {
      pattern: 'An operand sitting within $1$–$15$ of a round benchmark (e.g., $398 + 267$ or $49 \\times 37$).',
      transformation: '$a + b = (a+\\delta) + (b-\\delta)$ and $(R \\pm \\delta)b = Rb \\pm \\delta b$.',
      whyItWorks:
        'Addition is invariant under opposite shifts, and multiplication distributes cleanly over small deviations from round numbers.',
      mentalFlow: [
        'Spot whichever operand sits closest to a round multiple of $10, 50, 100,$ or $1000$.',
        'Compute with the round number first.',
        'Apply the opposite adjustment (for addition) or add/subtract the small error product (for multiplication).',
      ],
      workingMemory: 'Hold the round benchmark result while calculating one tiny correction.',
      pitfalls: [
        'Adjusting in the wrong direction — always ask whether rounding made your interim answer too big or too small.',
      ],
      verification: 'Check the ones digit and confirm whether the exact answer should be above or below the round estimate.',
      workedExamples: [
        {
          problem: '$398 + 267$',
          steps: ['Move $+2$ from $267$ to $398$', '$400 + 265$'],
          answer: '$665$',
        },
        {
          problem: '$49 \\times 37$',
          steps: ['Compute $50 \\times 37 = 1850$', 'Subtract $1 \\times 37$: $1850 - 37$'],
          answer: '$1813$',
        },
      ],
    },
    generate: makeCompensateProblem,
  },
  {
    id: 'm-decompose',
    layer: 2,
    category: 'Primitive Transformations',
    title: 'Split & Recombine (Decomposition)',
    shortDescription: 'Break one factor into a round piece and a small digit to multiply in two easy passes.',
    prerequisites: ['m-complements'],
    supportsStrategyMix: true,
    guide: {
      pattern: 'General products where neither factor is a special shortcut, like $28 \\times 37$ or $43 \\times 26$.',
      transformation: '$a \\times b = (a_1 \\pm a_2) \\times b = a_1 b \\pm a_2 b$.',
      whyItWorks:
        'The distributive law lets you choose whichever split creates the smallest single-digit remainder (using subtraction when the ones digit is $7, 8,$ or $9$).',
      mentalFlow: [
        'Pick the factor closest to a multiple of $10$ (e.g., $28 = 30 - 2$).',
        'Multiply the round part first and lock in that running total.',
        'Multiply the small remainder and add/subtract it from your running total.',
      ],
      workingMemory: 'Hold one running total while computing a single-digit product.',
      pitfalls: [
        'Splitting into addition when subtraction is cleaner (e.g. $29 = 30 - 1$ beats $20 + 9$).',
      ],
      verification: 'Check mod 9 (digital roots) and verify the last digit.',
      workedExamples: [
        {
          problem: '$28 \\times 37$',
          steps: ['Split $28 = 30 - 2$', '$30 \\times 37 = 1110$; $2 \\times 37 = 74$', '$1110 - 74$'],
          answer: '$1036$',
        },
      ],
    },
    generate: makeDecomposeProblem,
  },
  {
    id: 'm-double-halve',
    layer: 2,
    category: 'Primitive Transformations',
    title: 'Doubling, Halving & Reassociation',
    shortDescription: 'Transfer factors of 2 onto factors ending in 5 to collapse products into powers of 10.',
    prerequisites: ['m-squares-cubes'],
    supportsStrategyMix: true,
    guide: {
      pattern: 'One even factor (especially divisible by $4$ or $8$) multiplied by a number ending in $5$ ($5, 15, 25, 35, 75, 125$).',
      transformation: '$(2^k m) \\times b = m \\times (2^k b)$.',
      whyItWorks:
        'Associativity and commutativity of multiplication let you move powers of $2$ freely across factors so $2 \\times 5 = 10$, $4 \\times 25 = 100$, and $8 \\times 125 = 1000$.',
      mentalFlow: [
        'Spot a $5$-ending factor paired with an even factor.',
        'Halve the even number and double the $5$-ending number (repeat if still even and useful).',
        'Multiply the simplified pair directly.',
      ],
      workingMemory: 'Very light — the problem shrinks on every halving/doubling step.',
      pitfalls: [
        'Doubling both factors instead of halving one and doubling the other.',
      ],
      verification: 'Check trailing zeros and rough magnitude against the original factors.',
      workedExamples: [
        {
          problem: '$28 \\times 25$',
          steps: ['Halve & double: $14 \\times 50$', 'Again: $7 \\times 100$'],
          answer: '$700$',
        },
      ],
    },
    generate: makeDoubleHalveProblem,
  },
  {
    id: 'm-factor-divide',
    layer: 2,
    category: 'Primitive Transformations',
    title: 'Factored Division & Scaling',
    shortDescription: 'Split composite divisors into sequential tiny divisions, or scale divisors like 5, 25, 125 into powers of 10.',
    prerequisites: ['m-double-halve'],
    supportsStrategyMix: true,
    guide: {
      pattern: 'Division by composite numbers ($35, 42, 56, 72$) or powers of $5$ ($5, 25, 125$).',
      transformation: '$N \\div (pq) = (N \\div p) \\div q$, and $\\frac{N}{25} = \\frac{4N}{100}$.',
      whyItWorks:
        'Dividing sequentially by factors avoids long-division mental tables, and scaling numerator and denominator preserves the ratio while turning division into a decimal shift.',
      mentalFlow: [
        'Check if the divisor is $5, 25, 50,$ or $125$: if so, multiply the dividend by $2, 4, 2,$ or $8$ and shift the decimal.',
        'Otherwise factor the divisor into single digits ($35 = 7 \\times 5$) and divide in whichever order looks cleanest first.',
      ],
      workingMemory: 'Hold only one intermediate quotient between stages.',
      pitfalls: [
        'Misplacing the decimal point after scaling by $4$ or $8$ — always sanity-check the magnitude.',
      ],
      verification: 'Multiply your quotient back by the original divisor.',
      workedExamples: [
        {
          problem: '$840 \\div 35$',
          steps: ['Factor $35 = 7 \\times 5$', '$840 \\div 7 = 120$', '$120 \\div 5$'],
          answer: '$24$',
        },
      ],
    },
    generate: makeFactorDivideProblem,
  },
];
