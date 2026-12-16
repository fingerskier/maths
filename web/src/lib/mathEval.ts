import type { AnswerSpec } from '../types/study';
import { createRng } from './rng';

type Token =
  | { type: 'number'; value: number }
  | { type: 'ident'; value: string }
  | { type: 'op'; value: '+' | '-' | '*' | '/' | '^' | '!' }
  | { type: 'lparen' }
  | { type: 'rparen' }
  | { type: 'comma' };

const FUNCTIONS = new Set([
  'sqrt',
  'cbrt',
  'abs',
  'sin',
  'cos',
  'tan',
  'asin',
  'acos',
  'atan',
  'sinh',
  'cosh',
  'tanh',
  'ln',
  'log',
  'log10',
  'log2',
  'exp',
  'floor',
  'ceil',
  'round',
]);

const CONSTANTS: Record<string, number> = {
  pi: Math.PI,
  e: Math.E,
  tau: Math.PI * 2,
  phi: (1 + Math.sqrt(5)) / 2,
  inf: Infinity,
  infinity: Infinity,
};

function normalizeRawExpression(raw: string): string {
  let s = raw.trim();
  // Remove commas used as thousands separators inside numbers (e.g. 1,024 -> 1024)
  s = s.replace(/(?<=\d),(?=\d{3}\b)/g, '');
  // Normalize common unicode math symbols
  s = s
    .replace(/[×·∗]/g, '*')
    .replace(/÷/g, '/')
    .replace(/[−–—]/g, '-')
    .replace(/π/g, 'pi')
    .replace(/√/g, 'sqrt')
    .replace(/\*\*/g, '^')
    .replace(/∞/g, 'infinity');
  // Strip optional leading "y = " or "f(x) = " if user wrote an equation for symbolic answer
  s = s.replace(/^[a-zA-Z](?:\([^)]*\))?\s*=\s*/, '');
  return s;
}

function tokenize(expr: string, knownVars: ReadonlySet<string>): Token[] | null {
  const tokens: Token[] = [];
  let i = 0;

  while (i < expr.length) {
    const ch = expr[i];
    if (/\s/.test(ch)) {
      i++;
      continue;
    }

    // Number (including scientific notation like 1.5e-3)
    if (/[0-9]/.test(ch) || (ch === '.' && i + 1 < expr.length && /[0-9]/.test(expr[i + 1]))) {
      let j = i;
      while (j < expr.length && /[0-9.]/.test(expr[j])) j++;
      if (j < expr.length && (expr[j] === 'e' || expr[j] === 'E')) {
        const next = expr[j + 1];
        if (next && (/[0-9]/.test(next) || ((next === '+' || next === '-') && /[0-9]/.test(expr[j + 2] ?? '')))) {
          j++;
          if (expr[j] === '+' || expr[j] === '-') j++;
          while (j < expr.length && /[0-9]/.test(expr[j])) j++;
        }
      }
      const num = Number(expr.slice(i, j));
      if (Number.isNaN(num)) return null;
      tokens.push({ type: 'number', value: num });
      i = j;
      continue;
    }

    // Identifier (function, constant, or variable(s) like xy -> x * y)
    if (/[a-zA-Z_]/.test(ch)) {
      let j = i;
      while (j < expr.length && /[a-zA-Z0-9_]/.test(expr[j])) j++;
      const word = expr.slice(i, j);
      const lower = word.toLowerCase();

      if (FUNCTIONS.has(lower) || lower in CONSTANTS || knownVars.has(word) || knownVars.has(lower)) {
        tokens.push({ type: 'ident', value: word });
      } else if (word.length > 1 && [...word].every((c) => knownVars.has(c) || knownVars.has(c.toLowerCase()) || c.toLowerCase() === 'e')) {
        // Split implicit product of single-letter vars like "xy" -> x * y
        for (let k = 0; k < word.length; k++) {
          if (k > 0) tokens.push({ type: 'op', value: '*' });
          tokens.push({ type: 'ident', value: word[k] });
        }
      } else {
        tokens.push({ type: 'ident', value: word });
      }
      i = j;
      continue;
    }

    if (ch === '+' || ch === '-' || ch === '*' || ch === '/' || ch === '^' || ch === '!') {
      tokens.push({ type: 'op', value: ch });
      i++;
      continue;
    }
    if (ch === '(' || ch === '[') {
      tokens.push({ type: 'lparen' });
      i++;
      continue;
    }
    if (ch === ')' || ch === ']') {
      tokens.push({ type: 'rparen' });
      i++;
      continue;
    }
    if (ch === ',') {
      tokens.push({ type: 'comma' });
      i++;
      continue;
    }

    // Unknown symbol
    return null;
  }

  // Insert implicit multiplication where mathematically natural:
  // number|rparen|!|non-func-ident followed by lparen|ident|number
  const withImplicit: Token[] = [];
  for (let idx = 0; idx < tokens.length; idx++) {
    const curr = tokens[idx];
    const prev = withImplicit[withImplicit.length - 1];
    if (prev) {
      const prevIsFunc = prev.type === 'ident' && FUNCTIONS.has(prev.value.toLowerCase());
      const prevEndsValue =
        prev.type === 'number' ||
        prev.type === 'rparen' ||
        (prev.type === 'op' && prev.value === '!') ||
        (prev.type === 'ident' && !prevIsFunc);
      const currStartsValue =
        curr.type === 'lparen' || curr.type === 'ident' || curr.type === 'number';
      if (prevEndsValue && currStartsValue) {
        withImplicit.push({ type: 'op', value: '*' });
      }
    }
    withImplicit.push(curr);
  }

  return withImplicit;
}

function factorial(n: number): number {
  if (!Number.isInteger(n) || n < 0 || n > 170) return NaN;
  let acc = 1;
  for (let k = 2; k <= n; k++) acc *= k;
  return acc;
}

class Parser {
  private pos = 0;

  constructor(
    private readonly tokens: Token[],
    private readonly vars: Record<string, number>,
  ) {}

  parse(): number | null {
    if (this.tokens.length === 0) return null;
    const val = this.parseAddSub();
    if (val === null || this.pos !== this.tokens.length) return null;
    return val;
  }

  private peek(): Token | undefined {
    return this.tokens[this.pos];
  }

  private consume(): Token | undefined {
    return this.tokens[this.pos++];
  }

  private parseAddSub(): number | null {
    let left = this.parseMulDiv();
    if (left === null) return null;

    while (true) {
      const t = this.peek();
      if (t?.type === 'op' && (t.value === '+' || t.value === '-')) {
        this.consume();
        const right = this.parseMulDiv();
        if (right === null) return null;
        left = t.value === '+' ? left + right : left - right;
      } else {
        break;
      }
    }
    return left;
  }

  private parseMulDiv(): number | null {
    let left = this.parseUnary();
    if (left === null) return null;

    while (true) {
      const t = this.peek();
      if (t?.type === 'op' && (t.value === '*' || t.value === '/')) {
        this.consume();
        const right = this.parseUnary();
        if (right === null) return null;
        left = t.value === '*' ? left * right : left / right;
      } else {
        break;
      }
    }
    return left;
  }

  private parseUnary(): number | null {
    const t = this.peek();
    if (t?.type === 'op' && t.value === '+') {
      this.consume();
      return this.parseUnary();
    }
    if (t?.type === 'op' && t.value === '-') {
      this.consume();
      const operand = this.parseUnary();
      return operand === null ? null : -operand;
    }
    return this.parsePower();
  }

  private parsePower(): number | null {
    const base = this.parsePostfix();
    if (base === null) return null;

    const t = this.peek();
    if (t?.type === 'op' && t.value === '^') {
      this.consume();
      const exp = this.parseUnary();
      if (exp === null) return null;
      return Math.pow(base, exp);
    }
    return base;
  }

  private parsePostfix(): number | null {
    let val = this.parsePrimary();
    if (val === null) return null;

    while (true) {
      const t = this.peek();
      if (t?.type === 'op' && t.value === '!') {
        this.consume();
        val = factorial(val);
      } else {
        break;
      }
    }
    return val;
  }

  private parsePrimary(): number | null {
    const t = this.peek();
    if (!t) return null;

    if (t.type === 'number') {
      this.consume();
      return t.value;
    }

    if (t.type === 'lparen') {
      this.consume();
      const inner = this.parseAddSub();
      if (inner === null || this.peek()?.type !== 'rparen') return null;
      this.consume();
      return inner;
    }

    if (t.type === 'ident') {
      this.consume();
      const name = t.value;
      const lower = name.toLowerCase();

      if (FUNCTIONS.has(lower)) {
        // Support both sin(x) and sin x (single-term argument)
        let arg: number | null;
        if (this.peek()?.type === 'lparen') {
          this.consume();
          arg = this.parseAddSub();
          if (arg === null || this.peek()?.type !== 'rparen') return null;
          this.consume();
        } else {
          arg = this.parseUnary();
          if (arg === null) return null;
        }
        return applyMathFn(lower, arg);
      }

      if (name in this.vars) return this.vars[name];
      if (lower in this.vars) return this.vars[lower];
      if (lower in CONSTANTS) return CONSTANTS[lower];
      return null;
    }

    return null;
  }
}

function applyMathFn(fn: string, x: number): number {
  switch (fn) {
    case 'sqrt':
      return Math.sqrt(x);
    case 'cbrt':
      return Math.cbrt(x);
    case 'abs':
      return Math.abs(x);
    case 'sin':
      return Math.sin(x);
    case 'cos':
      return Math.cos(x);
    case 'tan':
      return Math.tan(x);
    case 'asin':
      return Math.asin(x);
    case 'acos':
      return Math.acos(x);
    case 'atan':
      return Math.atan(x);
    case 'sinh':
      return Math.sinh(x);
    case 'cosh':
      return Math.cosh(x);
    case 'tanh':
      return Math.tanh(x);
    case 'ln':
    case 'log':
      return Math.log(x);
    case 'log10':
      return Math.log10(x);
    case 'log2':
      return Math.log2(x);
    case 'exp':
      return Math.exp(x);
    case 'floor':
      return Math.floor(x);
    case 'ceil':
      return Math.ceil(x);
    case 'round':
      return Math.round(x);
    default:
      return NaN;
  }
}

export function evaluateExpression(
  raw: string,
  vars: Record<string, number> = {},
): number | null {
  const normalized = normalizeRawExpression(raw);
  if (!normalized) return null;
  const knownVars = new Set(Object.keys(vars));
  const tokens = tokenize(normalized, knownVars);
  if (!tokens) return null;
  const parser = new Parser(tokens, vars);
  return parser.parse();
}

export interface CheckResult {
  correct: boolean;
  feedback: string;
  parsedValue?: string;
}

function parseNumberList(raw: string): number[] | null {
  const cleaned = raw.trim().replace(/^[[({<]\s*/, '').replace(/\s*[\])}>]$/, '');
  if (!cleaned) return [];
  const parts = cleaned.split(/\s*[,;]\s*/).filter(Boolean);
  const values: number[] = [];
  for (const part of parts) {
    const val = evaluateExpression(part);
    if (val === null || !Number.isFinite(val)) return null;
    values.push(val);
  }
  return values;
}

export function checkAnswer(userInput: string, spec: AnswerSpec): CheckResult {
  const trimmed = userInput.trim();
  if (spec.kind === 'self-grade') {
    return {
      correct: false,
      feedback: 'Compare your work against the solution steps and mark your self-assessment below.',
    };
  }

  if (!trimmed) {
    return { correct: false, feedback: 'Enter an answer first, or reveal a hint if you want a nudge.' };
  }

  if (spec.kind === 'number') {
    let candidate = trimmed;
    const hasPercent = candidate.endsWith('%');
    if (hasPercent) {
      candidate = candidate.slice(0, -1).trim();
    }
    // Strip trailing matching unit if present (e.g. "years", "km", "$")
    if (spec.unit) {
      const unitPattern = new RegExp(`\\s*${spec.unit.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}$`, 'i');
      candidate = candidate.replace(unitPattern, '').trim();
    }
    candidate = candidate.replace(/^\$\s*/, '');

    let parsed = evaluateExpression(candidate);
    if (parsed === null || Number.isNaN(parsed)) {
      return {
        correct: false,
        feedback: 'Could not parse that expression. Try a number, fraction (e.g. 3/4), or expression (e.g. sqrt(2)/2).',
      };
    }

    // Handle percentage input gracefully (e.g. "75%" matches 0.75 unless unit is "%")
    if (hasPercent && spec.unit !== '%') {
      if (Math.abs(parsed / 100 - spec.value) < Math.abs(parsed - spec.value)) {
        parsed = parsed / 100;
      }
    }

    const expected = spec.value;
    const diff = Math.abs(parsed - expected);

    if (spec.factorTolerance && expected > 0 && parsed > 0) {
      const ratio = Math.max(parsed / expected, expected / parsed);
      const ok = ratio <= spec.factorTolerance;
      return {
        correct: ok,
        parsedValue: String(parsed),
        feedback: ok
          ? `Within a factor of ${ratio.toFixed(2)}× of the reference estimate (${spec.display}). Solid quantitative intuition!`
          : `Off by a factor of ${ratio.toFixed(1)}× (target within ${spec.factorTolerance}×). Check your order-of-magnitude assumptions or open a hint.`,
      };
    }

    if (spec.relativeTolerance !== undefined && expected !== 0) {
      const relErr = diff / Math.abs(expected);
      const ok = relErr <= spec.relativeTolerance || diff <= (spec.tolerance ?? 1e-9);
      const pct = (relErr * 100).toFixed(1);
      return {
        correct: ok,
        parsedValue: String(parsed),
        feedback: ok
          ? `Within ${pct}% of ${spec.display} — well inside the ${(spec.relativeTolerance * 100).toFixed(0)}% target.`
          : `Off by ${pct}% (target within ${(spec.relativeTolerance * 100).toFixed(0)}%). Re-check your anchor or refine one step further.`,
      };
    }

    const tol = spec.tolerance ?? 1e-6;
    const ok = diff <= tol || (Math.abs(expected) > 1 && diff / Math.abs(expected) <= 1e-7);
    return {
      correct: ok,
      parsedValue: String(parsed),
      feedback: ok
        ? 'Exact match!'
        : 'Not quite yet — double-check your sign, carry, or magnitude, or reveal the next hint.',
    };
  }

  if (spec.kind === 'symbolic') {
    const rng = createRng(42197);
    let validChecks = 0;
    let maxRelErr = 0;

    for (let trial = 0; trial < 20 && validChecks < 10; trial++) {
      const vars: Record<string, number> = {};
      for (const v of spec.variables) {
        const [lo, hi] = spec.domain?.[v] ?? [0.65, 3.45];
        vars[v] = lo + rng() * (hi - lo);
      }

      const expectedVal = evaluateExpression(spec.expression, vars);
      const userVal = evaluateExpression(trimmed, vars);

      if (userVal === null) {
        return {
          correct: false,
          feedback: `Could not parse expression with variables (${spec.variables.join(', ')}). Use standard notation like 2*x*y - y^2 or sin(x).`,
        };
      }
      if (expectedVal === null || !Number.isFinite(expectedVal) || !Number.isFinite(userVal)) {
        continue;
      }

      const denom = Math.max(1, Math.abs(expectedVal));
      const relErr = Math.abs(userVal - expectedVal) / denom;
      maxRelErr = Math.max(maxRelErr, relErr);
      validChecks++;
    }

    if (validChecks < 4) {
      return {
        correct: false,
        feedback: 'Expression evaluated to undefined values on the test domain — check parentheses and variable names.',
      };
    }

    const ok = maxRelErr < 1e-5;
    return {
      correct: ok,
      feedback: ok
        ? 'Algebraically equivalent! Verified numerically across sample points.'
        : 'Not equivalent across sample points — check signs, coefficients, or chain/product rule terms.',
    };
  }

  if (spec.kind === 'set') {
    const parsed = parseNumberList(trimmed);
    if (!parsed) {
      return {
        correct: false,
        feedback: 'Enter values separated by commas, e.g. 1, 2 or -3, 1/2.',
      };
    }
    const tol = spec.tolerance ?? 1e-5;
    if (parsed.length !== spec.values.length) {
      return {
        correct: false,
        feedback: `Expected ${spec.values.length} value${spec.values.length === 1 ? '' : 's'}, got ${parsed.length}.`,
      };
    }
    const a = [...parsed].sort((x, y) => x - y);
    const b = [...spec.values].sort((x, y) => x - y);
    const ok = a.every((v, idx) => Math.abs(v - b[idx]) <= tol);
    return {
      correct: ok,
      feedback: ok ? 'All values match!' : 'One or more values differ — check each solution carefully.',
    };
  }

  if (spec.kind === 'vector') {
    const parsed = parseNumberList(trimmed);
    if (!parsed) {
      return {
        correct: false,
        feedback: 'Enter components separated by commas, e.g. (2, -1, 3) or 2, -1, 3.',
      };
    }
    const tol = spec.tolerance ?? 1e-5;
    if (parsed.length !== spec.values.length) {
      return {
        correct: false,
        feedback: `Expected ${spec.values.length} ordered components, got ${parsed.length}.`,
      };
    }
    const ok = parsed.every((v, idx) => Math.abs(v - spec.values[idx]) <= tol);
    return {
      correct: ok,
      feedback: ok ? 'Vector matches component-by-component!' : 'Check component ordering and signs.',
    };
  }

  if (spec.kind === 'exact') {
    const norm = (s: string) => s.toLowerCase().replace(/\s+/g, '').replace(/[()]/g, '');
    const userNorm = norm(trimmed);
    const ok = spec.accepted.some((a) => norm(a) === userNorm);
    return {
      correct: ok,
      feedback: ok ? 'Correct!' : 'Not quite — check your phrasing or simplify further.',
    };
  }

  return { correct: false, feedback: 'Unable to check answer.' };
}
