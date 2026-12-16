import type { Difficulty, GeneratedMentalProblem, MentalNode } from '../../types/study';
import { digitalRoot, pick, randInt, type Rng, uid } from '../../lib/rng';

function makeDiffSquaresProblem(difficulty: Difficulty, rng: Rng): GeneratedMentalProblem {
  const mid =
    difficulty === 'warmup'
      ? pick(rng, [20, 30, 40, 50, 60])
      : difficulty === 'standard'
        ? pick(rng, [30, 40, 50, 60, 70, 80, 90, 100])
        : pick(rng, [45, 55, 65, 75, 85, 100, 120, 150]);
  const gap =
    difficulty === 'warmup'
      ? randInt(rng, 1, 4)
      : difficulty === 'standard'
        ? randInt(rng, 2, 7)
        : randInt(rng, 3, 12);

  const a = mid - gap;
  const b = mid + gap;
  const ans = a * b;

  return {
    instanceId: uid('mdsq'),
    nodeId: 'm-diff-squares',
    difficulty,
    prompt: `Compute $${a} \\times ${b}$ mentally.`,
    contextNote: 'Exact answer',
    answer: { kind: 'number', value: ans, display: String(ans) },
    hints: [
      {
        title: 'Look at the midpoint',
        body: `Notice that $${a}$ and $${b}$ sit at equal distance ($${gap}$) on opposite sides of $${mid}$.`,
      },
      {
        title: 'Apply difference of squares',
        body: `Rewrite $${a} \\times ${b} = (${mid} - ${gap})(${mid} + ${gap}) = ${mid}^2 - ${gap}^2$.`,
      },
      {
        title: 'Subtract the small square',
        body: `$${mid}^2 = ${mid * mid}$ and $${gap}^2 = ${gap * gap}$, so compute $${mid * mid} - ${gap * gap}$.`,
      },
    ],
    solutionSteps: [
      {
        label: 'Spot symmetry',
        content: `Midpoint is $${mid}$, half-gap is $${gap}$: $${a} = ${mid} - ${gap}$ and $${b} = ${mid} + ${gap}$.`,
      },
      {
        label: 'Difference of squares',
        content: `$${mid}^2 - ${gap}^2 = ${mid * mid} - ${gap * gap} = ${ans}$.`,
      },
    ],
    alternativePaths: [
      {
        label: 'Decompose from the smaller factor',
        steps: [`Split $${a}$ into tens and ones and distribute across $${b}$ to confirm $${ans}$.`],
      },
    ],
    verificationCheck: `Last digit check: $(${a % 10} \\times ${b % 10}) \\bmod 10 = ${ans % 10}$; digital root: $${digitalRoot(a)} \\times ${digitalRoot(b)} \\equiv ${digitalRoot(ans)} \\pmod 9$.`,
    patternReveal: `Two factors symmetric around a clean midpoint ($m \\pm d$) collapse immediately into $m^2 - d^2$.`,
  };
}

function makeAnchorSquareProblem(difficulty: Difficulty, rng: Rng): GeneratedMentalProblem {
  const n =
    difficulty === 'warmup'
      ? randInt(rng, 21, 59)
      : difficulty === 'standard'
        ? randInt(rng, 41, 98)
        : randInt(rng, 102, 198);

  const ans = n * n;
  const anchor = Math.round(n / 10) * 10;
  const d = Math.abs(n - anchor);
  const partner = n >= anchor ? n + d : n - d;

  // Special clean note if ending in 5
  const endsIn5 = n % 10 === 5;
  const tensPart = Math.floor(n / 10);

  return {
    instanceId: uid('manchsq'),
    nodeId: 'm-anchor-square',
    difficulty,
    prompt: `Compute $${n}^2$ mentally.`,
    contextNote: 'Exact answer',
    answer: { kind: 'number', value: ans, display: String(ans) },
    hints: [
      {
        title: 'Shift symmetrically to a round number',
        body: endsIn5
          ? `Because $${n}$ ends in $5$, shifting by $\\pm 5$ lands cleanly on $${n - 5}$ and $${n + 5}$ (or use $(10t+5)^2 = 100t(t+1)+25$).`
          : `Use the identity $n^2 = (n - d)(n + d) + d^2$ with $d = ${d}$ so one factor becomes $${anchor}$.`,
      },
      {
        title: 'Form the shifted product',
        body: `Compute $${anchor} \\times ${partner} + ${d}^2$.`,
      },
      {
        title: 'Add the tiny square',
        body: `$${anchor} \\times ${partner} = ${anchor * partner}$, then add $${d * d}$ to get $${ans}$.`,
      },
    ],
    solutionSteps: [
      {
        label: 'Apply shift identity',
        content: `$${n}^2 = (${anchor})(${partner}) + ${d}^2$ (distance $d = ${d}$ to the round anchor $${anchor}$).`,
      },
      {
        label: 'Multiply and add $d^2$',
        content: `$${anchor} \\times ${partner} = ${anchor * partner}$, and $${anchor * partner} + ${d * d} = ${ans}$.`,
      },
    ],
    alternativePaths: endsIn5
      ? [
          {
            label: 'Ends-in-5 shortcut',
            steps: [
              `Multiply $${tensPart} \\times ${tensPart + 1} = ${tensPart * (tensPart + 1)}$, then append $25$ $\\Rightarrow ${ans}$.`,
            ],
          },
        ]
      : [
          {
            label: 'Binomial expansion around anchor',
            steps: [
              `$(${anchor} ${n >= anchor ? '+' : '-'} ${d})^2 = ${anchor * anchor} ${n >= anchor ? '+' : '-'} ${2 * anchor * d} + ${d * d} = ${ans}$.`,
            ],
          },
        ],
    verificationCheck: `Mod-9 check: $(${digitalRoot(n)})^2 \\equiv ${digitalRoot(ans)} \\pmod 9$; ones digit $(${n % 10})^2 \\bmod 10 = ${ans % 10}$.`,
    patternReveal: `Rearranging $n^2 - d^2 = (n-d)(n+d)$ into $n^2 = (n-d)(n+d) + d^2$ turns any square into a single-digit multiplication plus a tiny square.`,
  };
}

function makePercentSwitchProblem(difficulty: Difficulty, rng: Rng): GeneratedMentalProblem {
  const mode = rng() < 0.55 ? 'reverse' : 'build';

  if (mode === 'reverse') {
    const cleanTargets =
      difficulty === 'warmup'
        ? [10, 20, 25, 50]
        : difficulty === 'standard'
          ? [25, 50, 75, 20, 40]
          : [12.5, 25, 75, 125, 150];
    const target = pick(rng, cleanTargets);
    const pct =
      difficulty === 'warmup'
        ? pick(rng, [8, 12, 16, 18, 24, 28, 32, 36])
        : difficulty === 'standard'
          ? pick(rng, [14, 16, 18, 28, 32, 36, 44, 48, 64])
          : pick(rng, [16, 24, 32, 48, 56, 64, 72, 84]);
    const ans = Number(((pct * target) / 100).toFixed(4));

    return {
      instanceId: uid('mpctrev'),
      nodeId: 'm-percent-switch',
      difficulty,
      prompt: `Compute $${pct}\\%$ of $${target}$ mentally.`,
      contextNote: 'Exact answer',
      answer: { kind: 'number', value: ans, display: String(ans) },
      hints: [
        {
          title: 'Use percentage commutativity',
          body: `Since $p\\%$ of $q$ is $\\frac{pq}{100}$, it equals $q\\%$ of $p$! Swap the roles.`,
        },
        {
          title: 'Rewrite the easier direction',
          body: `Instead of $${pct}\\%$ of $${target}$, compute $${target}\\%$ of $${pct}$.`,
        },
        {
          title: 'Evaluate the clean percentage',
          body: `$${target}\\%$ of $${pct} = ${ans}$.`,
        },
      ],
      solutionSteps: [
        {
          label: 'Reverse the percentage',
          content: `$${pct}\\% \\text{ of } ${target} = ${target}\\% \\text{ of } ${pct}$.`,
        },
        {
          label: 'Evaluate',
          content: `$\\frac{${target}}{100} \\times ${pct} = ${ans}$.`,
        },
      ],
      verificationCheck: `Rough check: $10\\%$ of $${target}$ is $${target / 10}$, so $${pct}\\%$ scales that by $${pct / 10}$.`,
      patternReveal: `Because $p\\%$ of $q = q\\%$ of $p$, flipping the order exposes whichever number has a cleaner fraction.`,
    };
  }

  // Compound percentage breakdown (e.g. 15% or 18% or 22.5% of an amount)
  const pctChoices =
    difficulty === 'warmup'
      ? [15, 11, 30, 9]
      : difficulty === 'standard'
        ? [12, 15, 18, 22, 35, 95]
        : [17, 19, 24, 38, 85, 115];
  const pct = pick(rng, pctChoices);
  const base =
    difficulty === 'warmup'
      ? pick(rng, [40, 60, 80, 120, 200, 300])
      : difficulty === 'standard'
        ? pick(rng, [60, 80, 140, 180, 240, 320, 450])
        : pick(rng, [120, 160, 240, 350, 420, 640]);
  const ans = Number(((pct * base) / 100).toFixed(4));
  const tenPct = base / 10;
  const onePct = base / 100;

  return {
    instanceId: uid('mpctbld'),
    nodeId: 'm-percent-switch',
    difficulty,
    prompt: `Compute $${pct}\\%$ of $${base}$ mentally.`,
    contextNote: 'Exact answer',
    answer: { kind: 'number', value: ans, display: String(ans) },
    hints: [
      {
        title: 'Build from $10\\%$, $5\\%$, and $1\\%$ anchors',
        body: `Start with $10\\%$ of $${base} = ${tenPct}$ and $1\\%$ of $${base} = ${onePct}$.`,
      },
      {
        title: 'Decompose the target percentage',
        body:
          pct >= 80 && pct < 100
            ? `Subtract from $100\\%$: $${pct}\\% = 100\\% - ${100 - pct}\\%$.`
            : `Split $${pct}\\%$ into clean benchmark chunks (multiples of $10\\%$, $5\\%$, and $\\pm 1\\%$).`,
      },
      {
        title: 'Combine the pieces',
        body: `$\\frac{${pct}}{100} \\times ${base} = ${ans}$.`,
      },
    ],
    solutionSteps: [
      {
        label: 'Benchmark slices',
        content: `$10\\%$ of $${base} = ${tenPct}$, $5\\% = ${tenPct / 2}$, $1\\% = ${onePct}$.`,
      },
      {
        label: 'Assemble exact result',
        content: `Combining the slices for $${pct}\\%$ gives $${ans}$.`,
      },
    ],
    verificationCheck: `Compare against $10\\% = ${tenPct}$: $${pct}\\%$ is $${(pct / 10).toFixed(1)}\\times$ larger $\\Rightarrow ${ans}$.`,
    patternReveal: `Any percentage decomposes into effortless $10\\%, 5\\%, 1\\%$ slices (or subtraction from $100\\%$).`,
  };
}

function makeNearBaseCrossProblem(difficulty: Difficulty, rng: Rng): GeneratedMentalProblem {
  const base =
    difficulty === 'warmup'
      ? 100
      : difficulty === 'standard'
        ? pick(rng, [100, 50, 200])
        : pick(rng, [100, 200, 500, 1000]);
  const maxDev = difficulty === 'warmup' ? 8 : difficulty === 'standard' ? 12 : 15;
  let da = randInt(rng, -maxDev, maxDev);
  let db = randInt(rng, -maxDev, maxDev);
  if (da === 0) da = 3;
  if (db === 0) db = -4;
  if (da === -db) db += 2;

  const a = base + da;
  const b = base + db;
  const ans = a * b;
  const crossSum = base + da + db;
  const prodDev = da * db;

  const fmtSign = (x: number) => (x >= 0 ? `+${x}` : `${x}`);

  return {
    instanceId: uid('mnbc'),
    nodeId: 'm-same-base-cross',
    difficulty,
    prompt: `Compute $${a} \\times ${b}$ mentally.`,
    contextNote: 'Exact answer',
    answer: { kind: 'number', value: ans, display: String(ans) },
    hints: [
      {
        title: 'Measure deviations from a shared base',
        body: `Both factors sit near $${base}$: $${a} = ${base} ${fmtSign(da)}$ and $${b} = ${base} ${fmtSign(db)}$.`,
      },
      {
        title: 'Use the algebraic identity $(B+u)(B+v) = B(B+u+v) + uv$',
        body: `First compute the shifted sum $${base} ${fmtSign(da)} ${fmtSign(db)} = ${crossSum}$, then scale by $${base}$ to get $${base * crossSum}$.`,
      },
      {
        title: 'Add the product of deviations',
        body: `Multiply the tiny deviations: $(${da})(${db}) = ${prodDev}$, then compute $${base * crossSum} ${prodDev >= 0 ? '+' : '-'} ${Math.abs(prodDev)}$.`,
      },
    ],
    solutionSteps: [
      {
        label: 'Deviation form',
        content: `Let $B = ${base}$, $u = ${da}$, $v = ${db}$.`,
      },
      {
        label: 'Main part',
        content: `$B(B + u + v) = ${base} \\times ${crossSum} = ${base * crossSum}$.`,
      },
      {
        label: 'Correction product',
        content: `$uv = (${da})(${db}) = ${prodDev}$, so total $= ${base * crossSum} ${prodDev >= 0 ? '+' : '-'} ${Math.abs(prodDev)} = ${ans}$.`,
      },
    ],
    verificationCheck: `Ones digit: $(${a % 10} \\times ${b % 10}) \\bmod 10 = ${ans % 10}$; digital root: $${digitalRoot(a)} \\times ${digitalRoot(b)} \\equiv ${digitalRoot(ans)} \\pmod 9$.`,
    patternReveal: `When both factors hug a common clean base $B$, expanding $(B+u)(B+v) = B(B+u+v) + uv$ keeps all work tiny.`,
  };
}

function makeLeftToRightProblem(difficulty: Difficulty, rng: Rng): GeneratedMentalProblem {
  const isMul = rng() < 0.5;
  if (!isMul) {
    const a =
      difficulty === 'warmup'
        ? randInt(rng, 145, 589)
        : difficulty === 'standard'
          ? randInt(rng, 367, 898)
          : randInt(rng, 1456, 6897);
    const b =
      difficulty === 'warmup'
        ? randInt(rng, 134, 487)
        : difficulty === 'standard'
          ? randInt(rng, 256, 879)
          : randInt(rng, 1378, 5946);
    const ans = a + b;
    const hundredsB = Math.floor(b / 100) * 100;
    const tensB = Math.floor((b % 100) / 10) * 10;
    const onesB = b % 10;
    const step1 = a + hundredsB;
    const step2 = step1 + tensB;

    return {
      instanceId: uid('mltradd'),
      nodeId: 'm-left-to-right',
      difficulty,
      prompt: `Compute $${a.toLocaleString('en-US')} + ${b.toLocaleString('en-US')}$ left-to-right.`,
      contextNote: 'Exact answer — hold one running total',
      answer: { kind: 'number', value: ans, display: String(ans) },
      hints: [
        {
          title: 'Add the most significant chunk first',
          body: `Start with $${a} + ${hundredsB} = ${step1}$ (keep only this one running total in memory).`,
        },
        {
          title: 'Add the tens chunk',
          body: `$${step1} + ${tensB} = ${step2}$.`,
        },
        {
          title: 'Add the ones digit',
          body: `$${step2} + ${onesB} = ${ans}$.`,
        },
      ],
      solutionSteps: [
        {
          label: 'Running total (high to low)',
          content: `$${a} \\xrightarrow{+${hundredsB}} ${step1} \\xrightarrow{+${tensB}} ${step2} \\xrightarrow{+${onesB}} ${ans}$.`,
        },
      ],
      verificationCheck: `Check ones digit ($${a % 10} + ${b % 10} \\equiv ${ans % 10}$) and digital root ($${digitalRoot(a)} + ${digitalRoot(b)} \\equiv ${digitalRoot(ans)} \\pmod 9$).`,
      patternReveal: `Adding from largest place value down updates a single running total with no right-to-left carries to juggle.`,
    };
  }

  // Single-digit times 3- or 4-digit left-to-right
  const factor = difficulty === 'warmup' ? randInt(rng, 3, 7) : randInt(rng, 4, 9);
  const big =
    difficulty === 'warmup'
      ? randInt(rng, 123, 389)
      : difficulty === 'standard'
        ? randInt(rng, 246, 897)
        : randInt(rng, 1234, 4876);
  const ans = factor * big;

  const places: { chunk: number; prod: number }[] = [];
  let rem = big;
  for (const p of [1000, 100, 10, 1]) {
    const c = Math.floor(rem / p) * p;
    if (c > 0) {
      places.push({ chunk: c, prod: c * factor });
      rem -= c;
    }
  }

  let running = 0;
  const trail = places.map((item) => {
    running += item.prod;
    return `$${factor} \\times ${item.chunk} = ${item.prod}$ (running total: $${running}$)`;
  });

  return {
    instanceId: uid('mltrmul'),
    nodeId: 'm-left-to-right',
    difficulty,
    prompt: `Compute $${factor} \\times ${big.toLocaleString('en-US')}$ left-to-right.`,
    contextNote: 'Exact answer — accumulate from largest place value',
    answer: { kind: 'number', value: ans, display: String(ans) },
    hints: [
      {
        title: 'Start with the leading place value',
        body: `Multiply the largest piece first: $${factor} \\times ${places[0].chunk} = ${places[0].prod}$.`,
      },
      {
        title: 'Fold in each smaller piece immediately',
        body: trail.slice(0, Math.max(2, trail.length - 1)).join('; ') + '.',
      },
      {
        title: 'Add the final ones contribution',
        body: `Adding the final piece gives $${ans}$.`,
      },
    ],
    solutionSteps: places.map((_item, idx) => ({
      label: `Stage ${idx + 1}`,
      content: trail[idx],
    })),
    verificationCheck: `Magnitude check: $\\approx ${factor} \\times ${Math.round(big / 100) * 100} = ${factor * Math.round(big / 100) * 100}$; last digit $(${factor} \\times ${big % 10}) \\bmod 10 = ${ans % 10}$.`,
    patternReveal: `Left-to-right multiplication gives the approximate magnitude immediately and refines it down to the exact ones digit.`,
  };
}

function makeTwoDigitCrossProblem(difficulty: Difficulty, rng: Rng): GeneratedMentalProblem {
  const a =
    difficulty === 'warmup'
      ? randInt(rng, 13, 39)
      : difficulty === 'standard'
        ? randInt(rng, 23, 79)
        : randInt(rng, 43, 98);
  const b =
    difficulty === 'warmup'
      ? randInt(rng, 12, 38)
      : difficulty === 'standard'
        ? randInt(rng, 24, 78)
        : randInt(rng, 44, 97);
  const ans = a * b;

  const a1 = Math.floor(a / 10);
  const a0 = a % 10;
  const b1 = Math.floor(b / 10);
  const b0 = b % 10;

  const hundreds = a1 * b1 * 100;
  const cross = (a1 * b0 + a0 * b1) * 10;
  const ones = a0 * b0;

  return {
    instanceId: uid('m2x2'),
    nodeId: 'm-two-digit-cross',
    difficulty,
    prompt: `Compute $${a} \\times ${b}$ mentally.`,
    contextNote: 'Exact 2-digit product',
    answer: { kind: 'number', value: ans, display: String(ans) },
    hints: [
      {
        title: 'Expand by place value $(10a_1+a_0)(10b_1+b_0)$',
        body: `First lock in the hundreds product: $${a1 * 10} \\times ${b1 * 10} = ${hundreds}$.`,
      },
      {
        title: 'Add the cross terms (tens)',
        body: `Cross terms: $(${a1} \\times ${b0} + ${a0} \\times ${b1}) \\times 10 = (${a1 * b0} + ${a0 * b1}) \\times 10 = ${cross}$. Running total: $${hundreds + cross}$.`,
      },
      {
        title: 'Add the ones product',
        body: `$${a0} \\times ${b0} = ${ones}$, giving $${hundreds + cross} + ${ones} = ${ans}$.`,
      },
    ],
    solutionSteps: [
      { label: 'Hundreds', content: `$${a1 * 10} \\times ${b1 * 10} = ${hundreds}$.` },
      {
        label: 'Cross terms (tens)',
        content: `$(${a1} \\cdot ${b0} + ${a0} \\cdot ${b1}) \\times 10 = ${cross} \\implies$ running total $${hundreds + cross}$.`,
      },
      {
        label: 'Ones',
        content: `$${a0} \\cdot ${b0} = ${ones} \\implies ${hundreds + cross} + ${ones} = ${ans}$.`,
      },
    ],
    alternativePaths: [
      {
        label: 'Split-and-combine left-to-right',
        steps: [
          `$${a} \\times ${b1 * 10} = ${a * b1 * 10}$, then add $${a} \\times ${b0} = ${a * b0}$ $\\Rightarrow ${ans}$.`,
        ],
      },
    ],
    verificationCheck: `Mod 9: $${digitalRoot(a)} \\times ${digitalRoot(b)} = ${digitalRoot(a) * digitalRoot(b)} \\equiv ${digitalRoot(ans)} \\pmod 9$.`,
    patternReveal: `General 2-digit products always yield to left-to-right cross accumulation: hundreds $\\to$ cross-tens $\\to$ ones.`,
  };
}

function makeDivisibilityModProblem(difficulty: Difficulty, rng: Rng): GeneratedMentalProblem {
  const variant = rng();

  if (variant < 0.45) {
    // Last digit of a^k
    const baseChoices = [2, 3, 7, 8, 4, 9];
    const base = pick(rng, baseChoices);
    const fullBase = difficulty === 'warmup' ? base : randInt(rng, 1, 9) * 10 + base;
    const exp =
      difficulty === 'warmup'
        ? randInt(rng, 9, 25)
        : difficulty === 'standard'
          ? randInt(rng, 23, 89)
          : randInt(rng, 103, 999);

    const cycle: number[] = [];
    let cur = base % 10;
    while (!cycle.includes(cur)) {
      cycle.push(cur);
      cur = (cur * base) % 10;
    }
    const len = cycle.length;
    const rem = exp % len;
    const idx = rem === 0 ? len - 1 : rem - 1;
    const ans = cycle[idx];

    return {
      instanceId: uid('mlastd'),
      nodeId: 'm-divisibility-mod',
      difficulty,
      prompt: `What is the last (ones) digit of $${fullBase}^{${exp}}$?`,
      contextNote: 'Single digit (0–9)',
      answer: { kind: 'number', value: ans, display: String(ans) },
      hints: [
        {
          title: 'Only the last digit of the base matters',
          body: `Mod $10$, $${fullBase}^{${exp}} \\equiv ${base}^{${exp}} \\pmod{10}$. List the first few powers of $${base}$ mod $10$.`,
        },
        {
          title: 'Find the cycle length',
          body: `Powers of $${base}$ mod $10$ repeat in a cycle of length $${len}$: $${cycle.join(', ')}, \\ldots$`,
        },
        {
          title: 'Reduce the exponent mod the cycle length',
          body: `$${exp} \\equiv ${rem} \\pmod{${len}}$, which lands on position $${idx + 1}$ of the cycle: $${ans}$.`,
        },
      ],
      solutionSteps: [
        {
          label: 'Cycle mod 10',
          content: `$${base}^1, ${base}^2, \\ldots \\pmod{10}$ cycles with period $${len}$: $[${cycle.join(', ')}]$.`,
        },
        {
          label: 'Reduce exponent',
          content: `$${exp} = ${Math.floor((exp - 1) / len)} \\times ${len} + ${idx + 1}$, so the last digit is $${ans}$.`,
        },
      ],
      verificationCheck: `Verify period: $${cycle[cycle.length - 1]} \\times ${base} \\equiv ${cycle[0]} \\pmod{10}$.`,
      patternReveal: `Last digits of powers are periodic with cycle length dividing $4$, reducing huge exponents to a tiny remainder.`,
    };
  }

  // Exact remainder mod 9 or mod 11
  const mod = difficulty === 'warmup' ? 9 : pick(rng, [9, 11]);
  const n =
    difficulty === 'warmup'
      ? randInt(rng, 234, 9876)
      : difficulty === 'standard'
        ? randInt(rng, 12345, 987654)
        : randInt(rng, 1234567, 9876543);
  const ans = n % mod;
  const digits = String(n).split('').map(Number);

  if (mod === 9) {
    const dSum = digits.reduce((s, d) => s + d, 0);
    return {
      instanceId: uid('mmod9'),
      nodeId: 'm-divisibility-mod',
      difficulty,
      prompt: `Find the remainder when $${n.toLocaleString('en-US')}$ is divided by $9$.`,
      contextNote: 'Integer from 0 to 8',
      answer: { kind: 'number', value: ans, display: String(ans) },
      hints: [
        {
          title: 'Use $10 \\equiv 1 \\pmod 9$',
          body: `Every power of $10$ leaves remainder $1$ mod $9$, so a number has the same remainder mod $9$ as the sum of its digits.`,
        },
        {
          title: 'Sum digits (casting out 9s as you go)',
          body: `Digit sum: $${digits.join(' + ')} = ${dSum}$.`,
        },
        {
          title: 'Reduce to $0$–$8$',
          body: `$${dSum} \\bmod 9 = ${ans}$.`,
        },
      ],
      solutionSteps: [
        {
          label: 'Digit-sum congruence',
          content: `$${n} \\equiv ${digits.join(' + ')} = ${dSum} \\equiv ${ans} \\pmod 9$.`,
        },
      ],
      verificationCheck: `Any pair of digits summing to $9$ can be dropped immediately without changing the remainder.`,
      patternReveal: `Because $10^k \\equiv 1 \\pmod 9$, casting out nines reduces multi-digit remainders to single-digit sums.`,
    };
  }

  // Mod 11 alternating sum from right (ones digit positive)
  const rev = [...digits].reverse();
  const altTerms = rev.map((d, idx) => (idx % 2 === 0 ? d : -d));
  const altSum = altTerms.reduce((s, x) => s + x, 0);
  const exprStr = rev
    .map((d, idx) => (idx === 0 ? `${d}` : idx % 2 === 0 ? `+ ${d}` : `- ${d}`))
    .join(' ');

  return {
    instanceId: uid('mmod11'),
    nodeId: 'm-divisibility-mod',
    difficulty,
    prompt: `Find the remainder when $${n.toLocaleString('en-US')}$ is divided by $11$.`,
    contextNote: 'Integer from 0 to 10',
    answer: { kind: 'number', value: ans, display: String(ans) },
    hints: [
      {
        title: 'Use $10 \\equiv -1 \\pmod{11}$',
        body: `Powers of $10$ alternate $+1, -1, +1, -1 \\pmod{11}$ starting from the ones place.`,
      },
      {
        title: 'Take the alternating digit sum (from ones digit)',
        body: `$${exprStr} = ${altSum}$.`,
      },
      {
        title: 'Normalize into $0\\ldots 10$',
        body: `Add or subtract $11$ as needed: $${altSum} \\equiv ${ans} \\pmod{11}$.`,
      },
    ],
    solutionSteps: [
      {
        label: 'Alternating sum from right',
        content: `$${n} \\equiv ${exprStr} = ${altSum} \\pmod{11}$.`,
      },
      {
        label: 'Normalize remainder',
        content: `$${altSum} \\equiv ${ans} \\pmod{11}$ (in $0\\ldots 10$).`,
      },
    ],
    verificationCheck: `Check that $(${n} - ${ans})$ has alternating digit sum divisible by $11$.`,
    patternReveal: `Because $10 \\equiv -1 \\pmod{11}$, alternating digit sums give exact mod-$11$ remainders in seconds.`,
  };
}

function makeExactRootsProblem(difficulty: Difficulty, rng: Rng): GeneratedMentalProblem {
  const isCube = difficulty !== 'warmup' && rng() < 0.55;
  if (isCube) {
    const root = difficulty === 'standard' ? randInt(rng, 12, 69) : randInt(rng, 41, 99);
    const cube = root * root * root;
    const tens = Math.floor(root / 10);
    const ones = root % 10;
    const thousandsGroup = Math.floor(cube / 1000);

    return {
      instanceId: uid('mcbrt'),
      nodeId: 'm-exact-roots',
      difficulty,
      prompt: `Given that $${cube.toLocaleString('en-US')}$ is a **perfect cube**, find $\\sqrt[3]{${cube.toLocaleString('en-US')}}$ mentally.`,
      contextNote: 'Exact integer cube root',
      answer: { kind: 'number', value: root, display: String(root) },
      hints: [
        {
          title: 'Split off the last three digits',
          body: `Separate $${cube.toLocaleString('en-US')}$ into the thousands part ($${thousandsGroup}$) and the last digit ($${cube % 10}$).`,
        },
        {
          title: 'Bracket the tens digit using cubes $1^3$–$9^3$',
          body: `Find the largest cube $\\le ${thousandsGroup}$: $${tens}^3 = ${tens ** 3} \\le ${thousandsGroup} < ${(tens + 1) ** 3} = ${tens + 1}^3$, so the tens digit is $${tens}$.`,
        },
        {
          title: 'Read the ones digit uniquely',
          body: `Every digit $0$–$9$ has a unique cube ending! Since $${ones}^3 = ${ones ** 3}$ ends in $${cube % 10}$, the ones digit must be $${ones}$.`,
        },
      ],
      solutionSteps: [
        {
          label: 'Tens digit from magnitude bracket',
          content: `$${tens}^3 = ${tens ** 3} \\le ${thousandsGroup} < ${(tens + 1) ** 3}$, so tens digit $= ${tens}$.`,
        },
        {
          label: 'Ones digit from mod 10 uniqueness',
          content: `Cubes preserve $0,1,4,5,6,9$ and swap $2 \\leftrightarrow 8$, $3 \\leftrightarrow 7$. Ending in $${cube % 10}$ uniquely gives ones digit $${ones}$.`,
        },
        { label: 'Combine', content: `$\\sqrt[3]{${cube.toLocaleString('en-US')}} = ${root}$.` },
      ],
      verificationCheck: `Mod-9 check: $(${digitalRoot(root)})^3 \\equiv ${digitalRoot(cube)} \\pmod 9$.`,
      patternReveal: `Because $d \\mapsto d^3 \\bmod 10$ is a bijection on $0\\ldots 9$, magnitude brackets + last digit pin down any 2-digit cube root uniquely.`,
    };
  }

  // Exact square root of a 4-digit perfect square
  const root =
    difficulty === 'warmup'
      ? randInt(rng, 21, 59)
      : difficulty === 'standard'
        ? randInt(rng, 32, 89)
        : randInt(rng, 61, 99);
  const sq = root * root;
  const tens = Math.floor(root / 10);
  const ones = root % 10;
  const hundredsPart = Math.floor(sq / 100);
  const lastDigit = sq % 10;
  const candidates = ones === 0 || ones === 5 ? [ones] : [Math.min(ones, 10 - ones), Math.max(ones, 10 - ones)];
  const midAnchor = tens * 10 + 5;
  const midSq = midAnchor * midAnchor;

  return {
    instanceId: uid('msqrt'),
    nodeId: 'm-exact-roots',
    difficulty,
    prompt: `Given that $${sq.toLocaleString('en-US')}$ is a **perfect square**, find $\\sqrt{${sq.toLocaleString('en-US')}}$ mentally.`,
    contextNote: 'Exact integer square root',
    answer: { kind: 'number', value: root, display: String(root) },
    hints: [
      {
        title: 'Find the tens digit from the leading digits',
        body: `Drop the last two digits: $${tens}^2 = ${tens * tens} \\le ${hundredsPart} < ${(tens + 1) ** 2}$, so the root is in the $${tens * 10}$s.`,
      },
      {
        title: 'Narrow the ones digit from the last digit',
        body: `A square ending in $${lastDigit}$ can only come from ones digit ${candidates.map((c) => `$${c}$`).join(' or ')}.`,
      },
      {
        title: 'Break the tie with the midpoint square',
        body: `Compare $${sq}$ against $${midAnchor}^2 = ${midSq}$: since $${sq} ${sq < midSq ? '<' : sq > midSq ? '>' : '='} ${midSq}$, the root is $${root}$.`,
      },
    ],
    solutionSteps: [
      {
        label: 'Tens digit',
        content: `$${tens * 10}^2 = ${(tens * 10) ** 2} \\le ${sq} < ${((tens + 1) * 10) ** 2} \\implies$ tens digit is $${tens}$.`,
      },
      {
        label: 'Candidate ones digits',
        content: `Last digit $${lastDigit} \\implies$ ones digit $\\in \\{${candidates.join(', ')}\\}$.`,
      },
      {
        label: 'Midpoint tie-breaker',
        content: `$${midAnchor}^2 = ${midSq}$; comparing $${sq}$ against $${midSq}$ selects $${root}$.`,
      },
    ],
    verificationCheck: `Check $(${root})^2$ via anchor squaring or mod-9 digital root ($${digitalRoot(root)}^2 \\equiv ${digitalRoot(sq)} \\pmod 9$).`,
    patternReveal: `Magnitude brackets, last-digit constraints, and the instant $(10t+5)^2$ midpoint pin down exact square roots without trial division.`,
  };
}

export const MENTAL_STRUCTURE_NODES: MentalNode[] = [
  {
    id: 'm-diff-squares',
    layer: 3,
    category: 'Algebraic Structure',
    title: 'Midpoint Symmetry ($a^2 - b^2$)',
    shortDescription: 'Collapse products of evenly spaced numbers into one easy square minus a tiny square.',
    prerequisites: ['m-squares-cubes'],
    supportsStrategyMix: true,
    guide: {
      pattern: 'Two factors separated by an even gap whose average is a clean number (e.g., $48 \\times 52$, $37 \\times 43$, $66 \\times 74$).',
      transformation: '$(m - d)(m + d) = m^2 - d^2$, where $m = \\frac{a+b}{2}$ and $d = \\frac{b-a}{2}$.',
      whyItWorks:
        'The linear cross terms $+md$ and $-md$ cancel identically, leaving only two squares.',
      mentalFlow: [
        'Average the two factors to spot the midpoint $m$ and half-gap $d$.',
        'Square the clean midpoint $m^2$.',
        'Subtract $d^2$ using base complementation if needed.',
      ],
      workingMemory: 'Hold only $m^2$ while subtracting $d^2$.',
      pitfalls: [
        'Using the full gap $b - a$ instead of the half-gap $d = (b-a)/2$.',
      ],
      verification: 'Last digit check plus rough estimate $m^2$ (exact answer is always strictly less than $m^2$).',
      workedExamples: [
        {
          problem: '$48 \\times 52$',
          steps: ['Midpoint $50$, half-gap $2$', '$50^2 - 2^2 = 2500 - 4$'],
          answer: '$2496$',
        },
      ],
    },
    generate: makeDiffSquaresProblem,
  },
  {
    id: 'm-anchor-square',
    layer: 3,
    category: 'Algebraic Structure',
    title: 'Squaring Near an Anchor',
    shortDescription: 'Square any 2- or 3-digit number by shifting symmetrically to the nearest round multiple of 10.',
    prerequisites: ['m-diff-squares', 'm-decompose'],
    supportsStrategyMix: true,
    guide: {
      pattern: 'Any square $n^2$ of a 2- or 3-digit number (especially when $n$ is within $5$ of a multiple of $10$ or $50$).',
      transformation: '$n^2 = (n - d)(n + d) + d^2$, choosing $d$ so one factor hits a multiple of $10$.',
      whyItWorks:
        'Adding $d^2$ to both sides of $(n-d)(n+d) = n^2 - d^2$ lets you push one copy of $n$ to a round number and pull the other copy by the exact same offset.',
      mentalFlow: [
        'Find the distance $d \\le 5$ from $n$ to the closest multiple of $10$.',
        'Shift one copy to that multiple of $10$ and shift the other copy by $d$ in the opposite direction.',
        'Multiply that easy pair, then add $d^2$.',
      ],
      workingMemory: 'Hold one running product while adding a square $\\le 25$.',
      pitfalls: [
        'Subtracting $d^2$ instead of adding $d^2$ — remember $n^2$ is always larger than $(n-d)(n+d)$!',
      ],
      verification: 'Check last digit $(n \\bmod 10)^2 \\bmod 10$ and mod-9 digital root.',
      workedExamples: [
        {
          problem: '$67^2$',
          steps: ['Shift by $d=3$ to $70$ and $64$', '$70 \\times 64 = 4480$', '$4480 + 3^2 = 4489$'],
          answer: '$4489$',
        },
      ],
    },
    generate: makeAnchorSquareProblem,
  },
  {
    id: 'm-percent-switch',
    layer: 3,
    category: 'Algebraic Structure',
    title: 'Percentage Reversal & Slicing',
    shortDescription: 'Exploit commutativity ($p\\%$ of $q = q\\%$ of $p$) and $10\\%/5\\%/1\\%$ decompositions.',
    prerequisites: ['m-equiv', 'm-decompose'],
    supportsStrategyMix: true,
    guide: {
      pattern: 'Awkward percentages of clean numbers ($8\\%$ of $25$, $16\\%$ of $75$) or arbitrary percentages like $18\\%$ of $240$.',
      transformation: '$p\\%\\text{ of }q = q\\%\\text{ of }p$, or split $p\\%$ into $10\\%, 5\\%, 1\\%$ slices.',
      whyItWorks:
        'Percentage is simply multiplication by $1/100$, so it inherits full commutativity and distributivity.',
      mentalFlow: [
        'First check if reversing ($q\\%$ of $p$) exposes a clean fraction like $25\\%, 50\\%, 75\\%,$ or $12.5\\%$.',
        'Otherwise compute $10\\%$ (shift decimal), halve for $5\\%$, shift again for $1\\%$, and assemble.',
      ],
      workingMemory: 'Two small numbers at a time.',
      pitfalls: [
        'Losing track of a decimal shift when finding $1\\%$ vs $10\\%$.',
      ],
      verification: 'Compare your result to $10\\%$ or $50\\%$ as a quick scale bound.',
      workedExamples: [
        {
          problem: '$16\\%$ of $25$',
          steps: ['Reverse to $25\\%$ of $16$', '$\\frac{1}{4} \\times 16$'],
          answer: '$4$',
        },
      ],
    },
    generate: makePercentSwitchProblem,
  },
  {
    id: 'm-same-base-cross',
    layer: 3,
    category: 'Algebraic Structure',
    title: 'Near-Base Deviation Products',
    shortDescription: 'Multiply two numbers hovering near a common round base $B$ using tiny signed offsets.',
    prerequisites: ['m-compensate', 'm-diff-squares'],
    supportsStrategyMix: true,
    guide: {
      pattern: 'Two factors both close to $100, 200, 500,$ or $1000$ (e.g. $97 \\times 94$, $106 \\times 108$, $96 \\times 107$).',
      transformation: '$(B + u)(B + v) = B(B + u + v) + uv$.',
      whyItWorks:
        'Factoring $B$ out of the first three terms of $B^2 + Bu + Bv + uv$ gives $B(B + u + v) + uv$, so you only add two tiny offsets and multiply two tiny offsets.',
      mentalFlow: [
        'Note the signed deviations $u = a - B$ and $v = b - B$.',
        'Compute the cross-adjusted base $B + u + v$ and multiply by $B$.',
        'Add the signed product $uv$ (subtracting if one factor was above $B$ and one below).',
      ],
      workingMemory: 'Hold the scaled base part while multiplying two small offsets.',
      pitfalls: [
        'Sign error when one number is above $B$ and one below: $(+u)(-v)$ is negative and must be subtracted!',
      ],
      verification: 'Check ones digit and digital root mod 9.',
      workedExamples: [
        {
          problem: '$97 \\times 94$',
          steps: ['Deviations from $100$: $-3$ and $-6$', '$100(100 - 3 - 6) = 9100$', '$(-3)(-6) = +18 \\Rightarrow 9118$'],
          answer: '$9118$',
        },
      ],
    },
    generate: makeNearBaseCrossProblem,
  },
  {
    id: 'm-left-to-right',
    layer: 4,
    category: 'Exact Arithmetic',
    title: 'Left-to-Right Running Totals',
    shortDescription: 'Accumulate from largest place value down so you hold only one number and refine accuracy at each step.',
    prerequisites: ['m-compensate', 'm-decompose'],
    supportsStrategyMix: true,
    guide: {
      pattern: 'Multi-digit additions ($468 + 379$) and single-digit-by-multi-digit products ($7 \\times 648$).',
      transformation: 'Fold hundreds $\\to$ tens $\\to$ ones into a single running total rather than working right-to-left.',
      whyItWorks:
        'Human working memory holds one evolving number far more reliably than a stack of backward-generated digits and carry flags—plus you know the approximate answer immediately.',
      mentalFlow: [
        'Start with the largest place-value chunk and speak/lock the running total.',
        'Compute the next smaller chunk and immediately add it to your running total, dropping the old total.',
        'Repeat down to the ones place.',
      ],
      workingMemory: 'Exactly one running total plus the next small chunk.',
      pitfalls: [
        'Trying to remember all partial products before adding — fold each chunk in immediately!',
      ],
      verification: 'Check the ones digit and rough leading-digit scale.',
      workedExamples: [
        {
          problem: '$6 \\times 438$',
          steps: ['$6 \\times 400 = 2400$', '$+ 6 \\times 30 = 2580$', '$+ 6 \\times 8 = 2628$'],
          answer: '$2628$',
        },
      ],
    },
    generate: makeLeftToRightProblem,
  },
  {
    id: 'm-two-digit-cross',
    layer: 4,
    category: 'Exact Arithmetic',
    title: 'General Two-Digit Product Flow',
    shortDescription: 'Multiply any arbitrary pair of 2-digit numbers mentally using left-to-right cross expansion.',
    prerequisites: ['m-left-to-right', 'm-decompose'],
    supportsStrategyMix: true,
    guide: {
      pattern: 'Any arbitrary 2-digit $\\times$ 2-digit product when no special shortcut (midpoint, near-base, doubling) jumps out.',
      transformation: '$(10a_1+a_0)(10b_1+b_0) = 100(a_1b_1) + 10(a_1b_0 + a_0b_1) + a_0b_0$.',
      whyItWorks:
        'Expanding left-to-right lets you maintain a single running total: hundreds first, then fold in each cross-term tens piece, then the ones product.',
      mentalFlow: [
        'Multiply the tens digits $\\times 100$ to set your running total.',
        'Add $10 \\times (a_1 b_0)$ to the running total, then add $10 \\times (a_0 b_1)$.',
        'Finally add $a_0 b_0$.',
      ],
      workingMemory: 'One running total — fold each cross-term in immediately instead of holding both at once.',
      pitfalls: [
        'Forgetting the factor of $10$ on the cross terms.',
        'Using cross-expansion blindly when a simpler shortcut like $48 \\times 52$ or $28 \\times 25$ is staring at you!',
      ],
      verification: 'Check mod 9 (digital roots) and ones digit.',
      workedExamples: [
        {
          problem: '$34 \\times 27$',
          steps: ['$30 \\times 20 = 600$', '$+ 30 \\times 7 = 810$; $+ 4 \\times 20 = 890$', '$+ 4 \\times 7 = 918$'],
          answer: '$918$',
        },
      ],
    },
    generate: makeTwoDigitCrossProblem,
  },
  {
    id: 'm-divisibility-mod',
    layer: 4,
    category: 'Number Theory',
    title: 'Remainders, Divisibility & Power Cycles',
    shortDescription: 'Find remainders mod 9 and 11 and last digits of huge powers using modular invariants.',
    prerequisites: ['m-complements'],
    supportsStrategyMix: true,
    guide: {
      pattern: 'Divisibility tests, remainders mod $9$ or $11$, and last digits of large powers like $7^{43}$.',
      transformation: '$10 \\equiv 1 \\pmod 9$, $10 \\equiv -1 \\pmod{11}$, and $a^k \\bmod 10$ repeats with period dividing $4$.',
      whyItWorks:
        'Replacing $10$ by $1$ (mod $9$) or $-1$ (mod $11$) collapses base-10 place values into tiny digit sums; finite rings force power sequences to cycle rapidly.',
      mentalFlow: [
        'For mod $9$: add digits and drop multiples of $9$ on the fly.',
        'For mod $11$: take alternating digit sum starting $+,-,+,-$ from the ones digit.',
        'For last digit of $a^k$: find the short cycle of $(a \\bmod 10)^m \\bmod 10$ and reduce $k$ modulo the cycle length.',
      ],
      workingMemory: 'Keep a single small residue (always $< 11$).',
      pitfalls: [
        'Starting the alternating mod-$11$ sum from the left with the wrong sign — always make the ones digit positive!',
        'Mapping remainder $0$ in a cycle to index $0$ instead of the last element of the cycle.',
      ],
      verification: 'For remainders, confirm $0 \\le r < m$; for cycles, confirm the last element times the base returns to the first.',
      workedExamples: [
        {
          problem: 'Last digit of $7^{43}$',
          steps: ['Cycle of $7^k \\bmod 10$: $7, 9, 3, 1$ (period $4$)', '$43 \\equiv 3 \\pmod 4 \\implies$ 3rd item'],
          answer: '$3$',
        },
      ],
    },
    generate: makeDivisibilityModProblem,
  },
  {
    id: 'm-exact-roots',
    layer: 4,
    category: 'Number Theory',
    title: 'Exact Integer Roots by Structure',
    shortDescription: 'Deduce exact square and cube roots of perfect powers using magnitude brackets and last-digit fingerprints.',
    prerequisites: ['m-squares-cubes', 'm-divisibility-mod'],
    supportsStrategyMix: false,
    guide: {
      pattern: 'Exact $\\sqrt{N}$ of 4-digit perfect squares or $\\sqrt[3]{N}$ of up to 6-digit perfect cubes.',
      transformation: 'Split off groups of 2 digits (squares) or 3 digits (cubes) for the tens digit; constrain the ones digit mod $10$.',
      whyItWorks:
        'Base-10 grouping isolates $(10t)^2 = 100t^2$ and $(10t)^3 = 1000t^3$, while $d^3 \\bmod 10$ is one-to-one and $d^2 \\bmod 10$ leaves at most two symmetric candidates resolved by $(10t+5)^2$.',
      mentalFlow: [
        'Ignore the last 2 digits (squares) or 3 digits (cubes) and bracket the leading group to find the tens digit $t$.',
        'Use the final digit to read the ones digit (unique for cubes; two symmetric choices for squares).',
        'For squares, compare against $(10t+5)^2 = 100t(t+1) + 25$ to pick the smaller or larger candidate.',
      ],
      workingMemory: 'Just the tens digit and one midpoint comparison.',
      pitfalls: [
        'Applying this shortcut to non-perfect powers — it only yields exact integer roots when the input is guaranteed to be a perfect square/cube.',
      ],
      verification: 'Verify with mod-9 digital root: $r^2 \\equiv N$ or $r^3 \\equiv N \\pmod 9$.',
      workedExamples: [
        {
          problem: '$\\sqrt[3]{175\\,616}$',
          steps: ['$5^3 = 125 \\le 175 < 216 = 6^3 \\implies$ tens $= 5$', 'Ends in $6 \\implies$ ones $= 6$'],
          answer: '$56$',
        },
      ],
    },
    generate: makeExactRootsProblem,
  },
];
