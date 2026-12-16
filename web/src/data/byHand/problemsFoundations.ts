import type { ByHandProblem } from '../../types/study';
import { gcd, pick, randInt, uid } from '../../lib/rng';

export const FOUNDATIONS_AND_DISCRETE_PROBLEMS: ByHandProblem[] = [
  // =========================================================================
  // LEVEL 0: Logic & Proofs
  // =========================================================================
  {
    id: 'bh-0-logic-contrapositive',
    topicId: 'bh-logic-proofs',
    level: 0,
    title: 'Parity Proof by Contrapositive',
    difficulty: 'warmup',
    estimatedMinutes: 6,
    statement:
      'Prove by contrapositive that for every integer $n \\in \\mathbb{Z}$:\n\n$$\\text{If } n^2 \\text{ is even, then } n \\text{ is even.}$$',
    answer: {
      kind: 'self-grade',
      display: 'Contrapositive: if n is odd (n = 2k+1), then n^2 = 2(2k^2+2k) + 1 is odd.',
      rubric: [
        'Stated the contrapositive accurately: "If $n$ is odd, then $n^2$ is odd."',
        'Wrote $n = 2k + 1$ for some integer $k$.',
        'Expanded $n^2 = 4k^2 + 4k + 1 = 2(2k^2 + 2k) + 1$ and explicitly noted $2k^2 + 2k \\in \\mathbb{Z}$.',
        'Concluded that because the contrapositive holds, the original implication holds.',
      ],
    },
    hints: [
      {
        title: 'Recall the contrapositive equivalence',
        body: '$(P \\implies Q) \\iff (\\neg Q \\implies \\neg P)$. Here $P$: "$n^2$ is even", $Q$: "$n$ is even".',
      },
      {
        title: 'Set up the algebraic form of $\\neg Q$',
        body: 'Assume $n$ is odd, so there exists an integer $k$ with $n = 2k + 1$.',
      },
      {
        title: 'Expand and factor out $2$',
        body: 'Compute $(2k+1)^2 = 4k^2 + 4k + 1$ and rewrite it in the form $2m + 1$.',
      },
    ],
    solutionSteps: [
      {
        label: 'State the contrapositive',
        content: 'We prove the logically equivalent statement: if $n$ is odd, then $n^2$ is odd.',
      },
      {
        label: 'Algebraic expansion',
        content: 'Let $n = 2k + 1$ for some $k \\in \\mathbb{Z}$. Then $n^2 = (2k+1)^2 = 4k^2 + 4k + 1 = 2(2k^2 + 2k) + 1$.',
      },
      {
        label: 'Conclude',
        content: 'Since $m = 2k^2 + 2k$ is an integer, $n^2 = 2m + 1$ is odd. Thus the contrapositive holds, proving the original implication.',
      },
    ],
    keyTakeaway: 'When a hypothesis gives you information about $n^2$ but you need structure on $n$, the contrapositive flips the direction into a clean direct substitution.',
    courseworkRef: 'coursework/0-foundations-of-mathematics/logic-and-proofs/problems/01_logic_and_proof_techniques.py',
  },
  {
    id: 'bh-0-logic-sqrt2',
    topicId: 'bh-logic-proofs',
    level: 0,
    title: 'Irrationality of $\\sqrt{2}$ by Contradiction',
    difficulty: 'standard',
    estimatedMinutes: 8,
    statement:
      'Prove by contradiction that $\\sqrt{2}$ is irrational — that is, there do not exist integers $p, q$ ($q \\neq 0$) such that $\\sqrt{2} = \\frac{p}{q}$.',
    answer: {
      kind: 'self-grade',
      display: 'Assume lowest terms gcd(p, q) = 1; deduce both p and q are even, contradicting lowest terms.',
      rubric: [
        'Assumed $\\sqrt{2} = p/q$ in **lowest terms**, i.e. $\\gcd(p, q) = 1$.',
        'Squared both sides to obtain $p^2 = 2q^2$, deducing $p^2$ is even and therefore $p = 2k$ is even.',
        'Substituted $p = 2k$ to get $4k^2 = 2q^2 \\implies q^2 = 2k^2$, deducing $q$ is also even.',
        'Pointed out the contradiction with $\\gcd(p, q) = 1$.',
      ],
    },
    hints: [
      {
        title: 'Choose the strongest version of the negation',
        body: 'Suppose $\\sqrt{2} = p/q$ with $p, q \\in \\mathbb{Z}$ and reduce the fraction completely so $\\gcd(p, q) = 1$.',
      },
      {
        title: 'Square both sides',
        body: '$2 = p^2/q^2 \\implies p^2 = 2q^2$. What does the parity lemma tell you about $p$?',
      },
      {
        title: 'Feed $p = 2k$ back into $p^2 = 2q^2$',
        body: 'Substituting $p = 2k$ yields $2k^2 = q^2$, forcing $q$ to be even as well!',
      },
    ],
    solutionSteps: [
      {
        label: 'Assumption for contradiction',
        content: 'Suppose $\\sqrt{2}$ is rational. Write $\\sqrt{2} = \\frac{p}{q}$ in lowest terms so that $\\gcd(p, q) = 1$.',
      },
      {
        label: 'Show $p$ is even',
        content: 'Squaring gives $p^2 = 2q^2$, so $p^2$ is even. Hence $p$ is even: write $p = 2k$ for $k \\in \\mathbb{Z}$.',
      },
      {
        label: 'Show $q$ is even and reach contradiction',
        content: 'Then $(2k)^2 = 2q^2 \\implies 4k^2 = 2q^2 \\implies q^2 = 2k^2$, so $q$ is also even. Thus $2 \\mid \\gcd(p,q)$, contradicting $\\gcd(p,q)=1$. Therefore $\\sqrt{2} \\notin \\mathbb{Q}$.',
      },
    ],
    keyTakeaway: 'Reducing a rational assumption to lowest terms (minimal representation) is the standard engine behind irrationality proofs.',
    courseworkRef: 'coursework/0-foundations-of-mathematics/logic-and-proofs/problems/03_proof_techniques.py',
  },
  {
    id: 'bh-0-logic-cnf-count',
    topicId: 'bh-logic-proofs',
    level: 0,
    title: 'Satisfying Assignments of a Propositional Formula',
    difficulty: 'standard',
    estimatedMinutes: 7,
    statement:
      'Consider the propositional formula over three Boolean variables $A, B, C$:\n\n$$\\Phi(A, B, C) = (A \\implies B) \\land (B \\implies C) \\land (A \\lor C)$$\n\nBy hand (using truth-table reasoning or case splitting), how many of the $8$ truth assignments make $\\Phi$ **True**?',
    answer: {
      kind: 'number',
      value: 3,
      display: '3',
    },
    hints: [
      {
        title: 'Notice the implication chain $A \\implies B \\implies C$',
        body: 'If $A$ is True, both $B$ and $C$ are forced to be True. Split into $A = \\text{T}$ vs $A = \\text{F}$.',
      },
      {
        title: 'Analyze $A = \\text{F}$',
        body: 'When $A = \\text{F}$, $(A \\lor C)$ simplifies to $C = \\text{T}$. And when $C = \\text{T}$, $(B \\implies C)$ is automatically True regardless of $B$!',
      },
      {
        title: 'Count the valid triples $(A, B, C)$',
        body: 'From $A = \\text{T}$: $(T,T,T)$. From $A = \\text{F}$: $(F,F,T)$ and $(F,T,T)$.',
      },
    ],
    solutionSteps: [
      { label: 'Case $A = T$', content: '$A \\implies B$ forces $B = T$; $B \\implies C$ forces $C = T$. $A \\lor C$ holds. (1 solution: $(T,T,T)$.)' },
      { label: 'Case $A = F$', content: '$A \\lor C$ forces $C = T$. Since $A = F$, $A \\implies B$ is vacuously True, and since $C = T$, $B \\implies C$ holds for both $B = F$ and $B = T$. (2 solutions: $(F,F,T), (F,T,T)$.)' },
      { label: 'Total', content: '$1 + 2 = 3$ satisfying assignments.' },
    ],
    keyTakeaway: 'Case-splitting on forced implications beats building an 8-row truth table from scratch.',
    courseworkRef: 'coursework/0-foundations-of-mathematics/logic-and-proofs/problems/02_propositional_logic.py',
  },

  // =========================================================================
  // LEVEL 0: Sets & Number Theory
  // =========================================================================
  {
    id: 'bh-0-nt-mod-inverse',
    topicId: 'bh-sets-number-theory',
    level: 0,
    title: 'Modular Inverse via Extended Euclidean Algorithm',
    difficulty: 'standard',
    estimatedMinutes: 7,
    statement:
      'Use the Extended Euclidean Algorithm by hand to find the multiplicative inverse of $17$ modulo $43$ — i.e., the unique integer $x \\in \\{0, 1, \\ldots, 42\\}$ such that:\n\n$$17x \\equiv 1 \\pmod{43}$$',
    answer: {
      kind: 'number',
      value: 38,
      display: '38',
    },
    hints: [
      {
        title: 'Run the forward Euclidean divisions',
        body: '$43 = 2(17) + 9$, then $17 = 1(9) + 8$, then $9 = 1(8) + 1$.',
      },
      {
        title: 'Back-substitute to express $1$ as a linear combination of $17$ and $43$',
        body: '$1 = 9 - 1(8) = 9 - (17 - 9) = 2(9) - 17$. Now replace $9 = 43 - 2(17)$.',
      },
      {
        title: 'Normalize the negative coefficient modulo $43$',
        body: '$1 = 2(43 - 2(17)) - 17 = 2(43) - 5(17)$, so $x \\equiv -5 \\equiv 43 - 5 = 38 \\pmod{43}$.',
      },
    ],
    solutionSteps: [
      { label: 'Euclidean divisions', content: '$43 = 2(17) + 9$; $17 = 1(9) + 8$; $9 = 1(8) + 1$.' },
      { label: 'Back-substitution', content: '$1 = 9 - 8 = 9 - (17 - 9) = 2(9) - 17 = 2(43 - 2\\cdot 17) - 17 = 2(43) - 5(17)$.' },
      { label: 'Reduce mod 43', content: '$-5 \\cdot 17 \\equiv 1 \\pmod{43} \\implies x \\equiv -5 + 43 = 38 \\pmod{43}$. Check: $17 \\times 38 = 646 = 15 \\times 43 + 1$.' },
    ],
    keyTakeaway: 'Whenever $\\gcd(a, m) = 1$, back-substituting Euclid’s remainders produces Bézout coefficients $ax + my = 1$ and hence $a^{-1} \\bmod m$.',
    courseworkRef: 'coursework/0-foundations-of-mathematics/sets-and-number-theory/problems/03_modular_arithmetic.py',
    generateVariant: (rng) => {
      const mod = pick(rng, [29, 31, 37, 41, 43, 47, 53]);
      let a = randInt(rng, 7, mod - 5);
      while (gcd(a, mod) !== 1) a++;
      // Extended Euclid
      let [oldR, r] = [a, mod];
      let [oldS, s] = [1, 0];
      const steps: string[] = [];
      while (r !== 0) {
        const q = Math.floor(oldR / r);
        steps.push(`$${oldR} = ${q}(${r}) + ${oldR - q * r}$`);
        [oldR, r] = [r, oldR - q * r];
        [oldS, s] = [s, oldS - q * s];
      }
      const inv = ((oldS % mod) + mod) % mod;
      return {
        id: uid('bh-modinv'),
        topicId: 'bh-sets-number-theory',
        level: 0,
        title: `Modular Inverse of $${a} \\pmod{${mod}}$`,
        difficulty: 'standard',
        estimatedMinutes: 7,
        statement: `Use the Extended Euclidean Algorithm by hand to find $x \\in \\{0, 1, \\ldots, ${mod - 1}\\}$ satisfying:\n\n$$${a}x \\equiv 1 \\pmod{${mod}}$$`,
        answer: { kind: 'number', value: inv, display: String(inv) },
        hints: [
          { title: 'Euclidean divisions', body: `Start dividing $${mod}$ by $${a}$: ${steps.slice(0, 2).join('; ')}.` },
          { title: 'Back-substitute to Bézout identity', body: `Full division chain: ${steps.join('; ')}. Express $1$ as $${a}s + ${mod}t$.` },
          { title: 'Normalize into $0\\ldots ${mod - 1}$', body: `You get $s = ${oldS}$, which reduces mod $${mod}$ to $${inv}$.` },
        ],
        solutionSteps: [
          { label: 'Division chain', content: steps.join(' $\\to$ ') + '.' },
          { label: 'Inverse modulo ' + mod, content: `$${a}(${inv}) = ${a * inv} = ${Math.floor((a * inv) / mod)}(${mod}) + 1$, so $x = ${inv}$.` },
        ],
        keyTakeaway: 'Every invertible residue mod $m$ has a unique inverse found constructively by reversing the Euclidean algorithm.',
        courseworkRef: 'coursework/0-foundations-of-mathematics/sets-and-number-theory/problems/03_modular_arithmetic.py',
      };
    },
  },
  {
    id: 'bh-0-nt-induction-squares',
    topicId: 'bh-sets-number-theory',
    level: 0,
    title: 'Induction Proof: Sum of First $n$ Squares',
    difficulty: 'standard',
    estimatedMinutes: 10,
    statement:
      'Prove by mathematical induction that for every integer $n \\ge 1$:\n\n$$\\sum_{k=1}^{n} k^2 = \\frac{n(n+1)(2n+1)}{6}$$',
    answer: {
      kind: 'self-grade',
      display: 'Base n=1 checks 1 = 6/6; inductive step factors (k+1)/6 to reach (k+1)(k+2)(2k+3)/6.',
      rubric: [
        'Verified base case $n = 1$: LHS $= 1^2 = 1$ and RHS $= \\frac{1 \\cdot 2 \\cdot 3}{6} = 1$.',
        'Stated the inductive hypothesis clearly for $n = k$.',
        'Added $(k+1)^2$ to the inductive hypothesis and factored out $\\frac{k+1}{6}$ cleanly.',
        'Factored $2k^2 + 7k + 6 = (k+2)(2k+3)$ to match the target formula at $n = k+1$.',
      ],
    },
    hints: [
      { title: 'Verify $n = 1$', body: 'Check both sides at $n=1$: $1^2 = 1$ and $\\frac{1(2)(3)}{6} = 1$.' },
      { title: 'Set up the $k \\to k+1$ step', body: 'Write $\\sum_{j=1}^{k+1} j^2 = \\frac{k(k+1)(2k+1)}{6} + (k+1)^2$. Do NOT expand everything blindly — factor out $\\frac{k+1}{6}$ first!' },
      { title: 'Factor the remaining quadratic', body: 'Inside the bracket you get $k(2k+1) + 6(k+1) = 2k^2 + 7k + 6 = (k+2)(2k+3)$.' },
    ],
    solutionSteps: [
      { label: 'Base case ($n=1$)', content: 'LHS $= 1^2 = 1$; RHS $= \\frac{1 \\cdot 2 \\cdot 3}{6} = 1$. Holds.' },
      { label: 'Inductive step', content: 'Assume $\\sum_{j=1}^{k} j^2 = \\frac{k(k+1)(2k+1)}{6}$. Adding $(k+1)^2$ gives $\\frac{k+1}{6}\\bigl[k(2k+1) + 6(k+1)\\bigr] = \\frac{k+1}{6}(2k^2 + 7k + 6)$.' },
      { label: 'Factor and conclude', content: 'Since $2k^2 + 7k + 6 = (k+2)(2k+3)$, we get $\\frac{(k+1)((k+1)+1)(2(k+1)+1)}{6}$, completing induction.' },
    ],
    keyTakeaway: 'In induction algebra, pulling out common factors like $(k+1)$ immediately avoids messy cubic expansions.',
    courseworkRef: 'coursework/0-foundations-of-mathematics/sets-and-number-theory/problems/02_induction.py',
  },

  // =========================================================================
  // LEVEL 0: Basic Algebra
  // =========================================================================
  {
    id: 'bh-0-alg-poly-div',
    topicId: 'bh-basic-algebra',
    level: 0,
    title: 'Polynomial Long Division & Factoring',
    difficulty: 'warmup',
    estimatedMinutes: 6,
    statement:
      'Perform polynomial long division by hand to divide $P(x) = x^3 - 2x^2 - 5x + 6$ by $(x - 1)$, and enter the **quotient polynomial** $Q(x)$ (e.g. `x^2 - x - 6`).',
    answer: {
      kind: 'symbolic',
      expression: 'x^2 - x - 6',
      variables: ['x'],
      display: 'x^2 - x - 6',
      placeholder: 'e.g. x^2 - x - 6',
    },
    hints: [
      { title: 'First term of the quotient', body: 'Divide the leading terms: $x^3 / x = x^2$. Subtract $x^2(x - 1) = x^3 - x^2$ from $P(x)$.' },
      { title: 'Second term', body: 'Remainder is $-x^2 - 5x + 6$. Leading term gives $-x$; subtract $-x(x - 1) = -x^2 + x$.' },
      { title: 'Final term and remainder check', body: 'New remainder is $-6x + 6 = -6(x - 1)$ with remainder $0$! Notice $P(1) = 1 - 2 - 5 + 6 = 0$.' },
    ],
    solutionSteps: [
      { label: 'Leading division', content: '$x^3 - 2x^2 - 5x + 6 = x^2(x - 1) + (-x^2 - 5x + 6)$.' },
      { label: 'Next two terms', content: '$-x^2 - 5x + 6 = -x(x - 1) + (-6x + 6) = -x(x - 1) - 6(x - 1)$.' },
      { label: 'Quotient', content: '$Q(x) = x^2 - x - 6 = (x - 3)(x + 2)$, remainder $R(x) = 0$.' },
    ],
    keyTakeaway: 'By the Remainder Theorem, $P(r) = 0$ immediately guarantees $(x - r)$ divides $P(x)$ cleanly.',
    courseworkRef: 'coursework/0-foundations-of-mathematics/basic-algebra/problems/01_polynomials.py',
  },
  {
    id: 'bh-0-alg-linear-system',
    topicId: 'bh-basic-algebra',
    level: 0,
    title: 'Gaussian Elimination on a $3 \\times 3$ System',
    difficulty: 'standard',
    estimatedMinutes: 8,
    statement:
      'Solve the linear system by hand using row reduction (Gaussian elimination):\n\n$$\\begin{cases} x + y + z = 6 \\\\ 2x - y + z = 3 \\\\ x + 2y - z = 2 \\end{cases}$$\n\nEnter the solution vector $(x, y, z)$.',
    answer: {
      kind: 'vector',
      values: [1, 2, 3],
      display: '(1, 2, 3)',
      placeholder: 'e.g. (1, 2, 3)',
    },
    hints: [
      { title: 'Eliminate $x$ from rows 2 and 3', body: 'Replace $R_2 \\leftarrow R_2 - 2R_1$ and $R_3 \\leftarrow R_3 - R_1$.' },
      { title: 'Solve the reduced $2 \\times 2$ block in $y, z$', body: 'You get $-3y - z = -9$ (i.e. $3y + z = 9$) and $y - 2z = -4$.' },
      { title: 'Back-substitute', body: 'From $y = 2z - 4$: $3(2z - 4) + z = 9 \\implies 7z = 21 \\implies z = 3$, then $y = 2$, $x = 1$.' },
    ],
    solutionSteps: [
      { label: 'Eliminate $x$', content: '$R_2 - 2R_1$: $-3y - z = -9$. $R_3 - R_1$: $y - 2z = -4$.' },
      { label: 'Eliminate $y$', content: 'Add $3(R_3\')$ to $R_2\'$: $-7z = -21 \\implies z = 3$.' },
      { label: 'Back-substitute', content: '$y = 2(3) - 4 = 2$, and $x = 6 - 2 - 3 = 1$. Solution: $(1, 2, 3)$.' },
    ],
    keyTakeaway: 'Eliminating downward into upper-triangular form and substituting upward scales cleanly to any $n \\times n$ system.',
    courseworkRef: 'coursework/0-foundations-of-mathematics/basic-algebra/problems/02_linear_systems.py',
    generateVariant: (rng) => {
      const x = randInt(rng, -3, 4);
      const y = randInt(rng, -3, 4);
      const z = randInt(rng, -3, 4);
      const b1 = x + y + z;
      const b2 = 2 * x - y + z;
      const b3 = x + 2 * y - z;
      return {
        id: uid('bh-linsys'),
        topicId: 'bh-basic-algebra',
        level: 0,
        title: 'Fresh $3 \\times 3$ Gaussian Elimination',
        difficulty: 'standard',
        estimatedMinutes: 8,
        statement: `Solve by row reduction:\n\n$$\\begin{cases} x + y + z = ${b1} \\\\ 2x - y + z = ${b2} \\\\ x + 2y - z = ${b3} \\end{cases}$$\n\nEnter $(x, y, z)$.`,
        answer: { kind: 'vector', values: [x, y, z], display: `(${x}, ${y}, ${z})`, placeholder: '(x, y, z)' },
        hints: [
          { title: 'Eliminate $x$', body: `$R_2 - 2R_1$: $-3y - z = ${b2 - 2 * b1}$. $R_3 - R_1$: $y - 2z = ${b3 - b1}$.` },
          { title: 'Eliminate $y$', body: `Combine $R_2' + 3R_3'$: $-7z = ${(b2 - 2 * b1) + 3 * (b3 - b1)}$, so $z = ${z}$.` },
          { title: 'Back-substitute', body: `$y = ${b3 - b1} + 2(${z}) = ${y}$, and $x = ${b1} - (${y}) - (${z}) = ${x}$.` },
        ],
        solutionSteps: [
          { label: 'Elimination', content: `$-7z = ${-7 * z} \\implies z = ${z}$.` },
          { label: 'Back-substitution', content: `$y = ${y}$, $x = ${x}$, so $(x, y, z) = (${x}, ${y}, ${z})$.` },
        ],
        keyTakeaway: 'Always plug your final $(x, y, z)$ back into all three original equations as a 10-second verification.',
        courseworkRef: 'coursework/0-foundations-of-mathematics/basic-algebra/problems/02_linear_systems.py',
      };
    },
  },

  // =========================================================================
  // LEVEL 0: Functions, Sequences & Series
  // =========================================================================
  {
    id: 'bh-0-func-telescoping',
    topicId: 'bh-functions',
    level: 0,
    title: 'Telescoping Partial-Fraction Series',
    difficulty: 'standard',
    estimatedMinutes: 6,
    statement:
      'Evaluate the exact infinite series by hand:\n\n$$S = \\sum_{n=1}^{\\infty} \\frac{1}{n(n+2)}$$',
    answer: {
      kind: 'number',
      value: 0.75,
      display: '3/4',
      placeholder: 'e.g. 3/4',
    },
    hints: [
      { title: 'Decompose into partial fractions', body: 'Write $\\frac{1}{n(n+2)} = \\frac{A}{n} + \\frac{B}{n+2}$ and solve for $A, B$.' },
      { title: 'Write out the $N$-th partial sum', body: '$\\frac{1}{n(n+2)} = \\frac{1}{2}\\left(\\frac{1}{n} - \\frac{1}{n+2}\\right)$. List the first 4 terms and watch the offset-2 cancellation!' },
      { title: 'Take $N \\to \\infty$', body: 'The surviving front terms are $\\frac{1}{2}\\left(1 + \\frac{1}{2}\\right)$ while the tail $-\\frac{1}{2}\\left(\\frac{1}{N+1} + \\frac{1}{N+2}\\right) \\to 0$.' },
    ],
    solutionSteps: [
      { label: 'Partial fractions', content: '$\\frac{1}{n(n+2)} = \\frac{1}{2}\\left(\\frac{1}{n} - \\frac{1}{n+2}\\right)$.' },
      { label: 'Telescoping partial sum', content: '$S_N = \\frac{1}{2}\\left(1 + \\frac{1}{2} - \\frac{1}{N+1} - \\frac{1}{N+2}\\right)$.' },
      { label: 'Limit', content: 'As $N \\to \\infty$, $S = \\frac{1}{2}\\cdot\\frac{3}{2} = \\frac{3}{4}$.' },
    ],
    keyTakeaway: 'Always compute the finite partial sum $S_N$ before taking the limit so you never drop surviving offset terms.',
    courseworkRef: 'coursework/0-foundations-of-mathematics/introduction-to-functions/problems/02_sequences_and_series.py',
  },

  // =========================================================================
  // LEVEL 1: Combinatorics & Counting
  // =========================================================================
  {
    id: 'bh-1-comb-stars-bars',
    topicId: 'bh-combinatorics',
    level: 1,
    title: 'Integer Compositions with Lower Bounds',
    difficulty: 'standard',
    estimatedMinutes: 6,
    statement:
      'How many integer solutions $(x_1, x_2, x_3, x_4)$ satisfy:\n\n$$x_1 + x_2 + x_3 + x_4 = 15$$\n\nwith $x_1 \\ge 2$, $x_2 \\ge 1$, $x_3 \\ge 0$, and $x_4 \\ge 3$?',
    answer: {
      kind: 'number',
      value: 220,
      display: '220',
    },
    hints: [
      { title: 'Shift variables to normalize lower bounds to $0$', body: 'Let $y_1 = x_1 - 2$, $y_2 = x_2 - 1$, $y_3 = x_3$, $y_4 = x_4 - 3$, so every $y_i \\ge 0$.' },
      { title: 'Compute the reduced sum', body: '$y_1 + y_2 + y_3 + y_4 = 15 - (2 + 1 + 0 + 3) = 9$.' },
      { title: 'Apply stars-and-bars', body: 'Non-negative integer solutions to $y_1 + \\dots + y_k = n$ number $\\binom{n + k - 1}{k - 1} = \\binom{9 + 4 - 1}{3} = \\binom{12}{3}$.' },
    ],
    solutionSteps: [
      { label: 'Variable shift', content: 'Pre-allocating the minimum requirements leaves $15 - 6 = 9$ units across $4$ non-negative variables.' },
      { label: 'Stars and bars', content: '$\\binom{9 + 4 - 1}{4 - 1} = \\binom{12}{3} = \\frac{12 \\times 11 \\times 10}{6} = 220$.' },
    ],
    keyTakeaway: 'Lower-bound constraints in distribution problems vanish immediately via a linear change of variables.',
    courseworkRef: 'coursework/1-discrete-mathematics-and-combinatorics/combinatorics-and-counting/problems/01_combinatorics.py',
  },
  {
    id: 'bh-1-comb-genfunc',
    topicId: 'bh-combinatorics',
    level: 1,
    title: 'Recurrence Solution via Generating Functions',
    difficulty: 'stretch',
    estimatedMinutes: 12,
    statement:
      'Consider the recurrence $a_0 = 1$, $a_n = 3a_{n-1} + 2^n$ for $n \\ge 1$.\n\nFind a closed-form expression for $a_n$ in terms of $n$ (e.g. `3*3^n - 2*2^n`).',
    answer: {
      kind: 'symbolic',
      expression: '3^(n+1) - 2^(n+1)',
      variables: ['n'],
      domain: { n: [1, 6] },
      display: '3^{n+1} - 2^{n+1}',
      placeholder: 'e.g. 3^(n+1) - 2^(n+1)',
    },
    hints: [
      { title: 'Multiply by $x^n$ and sum over $n \\ge 1$', body: 'Let $A(x) = \\sum_{n=0}^{\\infty} a_n x^n$. Then $A(x) - a_0 = 3x A(x) + \\sum_{n=1}^{\\infty} (2x)^n$.' },
      { title: 'Solve for $A(x)$ as a rational function', body: '$A(x)(1 - 3x) = 1 + \\frac{2x}{1 - 2x} = \\frac{1}{1 - 2x}$, so $A(x) = \\frac{1}{(1 - 3x)(1 - 2x)}$.' },
      { title: 'Partial fractions and extract $[x^n]$', body: '$\\frac{1}{(1-3x)(1-2x)} = \\frac{3}{1-3x} - \\frac{2}{1-2x}$, giving $a_n = 3\\cdot 3^n - 2\\cdot 2^n = 3^{n+1} - 2^{n+1}$.' },
    ],
    solutionSteps: [
      { label: 'Generating function equation', content: '$A(x) - 1 = 3xA(x) + \\frac{2x}{1-2x} \\implies A(x) = \\frac{1}{(1-3x)(1-2x)}$.' },
      { label: 'Partial fraction split', content: '$A(x) = \\frac{3}{1-3x} - \\frac{2}{1-2x} = \\sum_{n=0}^{\\infty} (3^{n+1} - 2^{n+1})x^n$.' },
      { label: 'Sanity check', content: '$a_0 = 3 - 2 = 1$, $a_1 = 9 - 4 = 5 = 3(1)+2$, $a_2 = 27 - 8 = 19 = 3(5)+4$.' },
    ],
    keyTakeaway: 'Ordinary generating functions convert linear recurrences into algebraic rational functions whose partial fractions read off the closed form directly.',
    courseworkRef: 'coursework/1-discrete-mathematics-and-combinatorics/combinatorics-and-counting/problems/03_generating_functions.py',
  },

  // =========================================================================
  // LEVEL 1: Graph Theory
  // =========================================================================
  {
    id: 'bh-1-graph-trees',
    topicId: 'bh-graph-theory',
    level: 1,
    title: 'Degree Sequence & Leaf Count in a Tree',
    difficulty: 'warmup',
    estimatedMinutes: 6,
    statement:
      'A tree $T$ has $n$ vertices: every internal (non-leaf) vertex has degree $3$, and there are exactly $5$ internal vertices.\n\nUsing the Handshaking Lemma and the edge count of a tree, how many **leaves** (degree-$1$ vertices) does $T$ have?',
    answer: {
      kind: 'number',
      value: 7,
      display: '7',
    },
    hints: [
      { title: 'Write total vertices and total edges in terms of leaf count $L$', body: 'Total vertices $n = L + 5$. Since $T$ is a tree, $|E| = n - 1 = L + 4$.' },
      { title: 'Apply the Handshaking Lemma $\\sum \\deg(v) = 2|E|$', body: 'Sum of degrees $= 1\\cdot L + 3\\cdot 5 = L + 15$.' },
      { title: 'Solve for $L$', body: '$L + 15 = 2(L + 4) = 2L + 8 \\implies L = 7$.' },
    ],
    solutionSteps: [
      { label: 'Count vertices & edges', content: '$|V| = L + 5$, so for a tree $|E| = |V| - 1 = L + 4$.' },
      { label: 'Handshaking Lemma', content: '$\\sum \\deg(v) = L(1) + 5(3) = 2|E| = 2(L + 4) \\implies L + 15 = 2L + 8 \\implies L = 7$.' },
    ],
    keyTakeaway: 'In any tree, $\\sum (\\deg(v) - 2) = -2$, so every vertex of degree $3$ forces $+1$ additional leaf beyond the base pair of $2$ leaves ($2 + 5 = 7$).',
    courseworkRef: 'coursework/1-discrete-mathematics-and-combinatorics/graph-theory/problems/03_trees_and_spanning.py',
  },
  {
    id: 'bh-1-graph-dijkstra',
    topicId: 'bh-graph-theory',
    level: 1,
    title: 'Shortest Path Distance by Hand',
    difficulty: 'standard',
    estimatedMinutes: 7,
    statement:
      'Consider a directed weighted graph on vertices $\\{S, A, B, C, T\\}$ with edges:\n\n- $S \\to A$ ($4$), $S \\to B$ ($2$)\n- $B \\to A$ ($1$), $B \\to C$ ($5$)\n- $A \\to C$ ($2$), $A \\to T$ ($6$)\n- $C \\to T$ ($1$)\n\nTrace Dijkstra’s algorithm by hand from $S$ and enter the shortest distance from $S$ to $T$.',
    answer: {
      kind: 'number',
      value: 6,
      display: '6',
    },
    hints: [
      { title: 'Relax out of $S$, then settle the closest unsettled node', body: 'From $S$: $d(A) = 4, d(B) = 2$. Settle $B$ next.' },
      { title: 'Relax edges from $B$', body: '$B \\to A$ improves $d(A)$ to $2 + 1 = 3$! And $d(C) = 2 + 5 = 7$.' },
      { title: 'Settle $A$, then $C$', body: 'From $A$ ($d=3$): $d(C) = \\min(7, 3+2) = 5$, $d(T) = 3+6 = 9$. From $C$ ($d=5$): $d(T) = \\min(9, 5+1) = 6$.' },
    ],
    solutionSteps: [
      { label: 'Settlement order', content: '$S(0) \\to B(2) \\to A(3) \\to C(5) \\to T(6)$.' },
      { label: 'Optimal path', content: '$S \\to B \\to A \\to C \\to T$ with total cost $2 + 1 + 2 + 1 = 6$.' },
    ],
    keyTakeaway: 'Dijkstra’s greedy step works because all edge weights are non-negative, ensuring once a vertex has minimum tentative distance, no later path can shorten it.',
    courseworkRef: 'coursework/1-discrete-mathematics-and-combinatorics/graph-theory/problems/02_shortest_paths.py',
  },

  // =========================================================================
  // LEVEL 1: Discrete Structures
  // =========================================================================
  {
    id: 'bh-1-disc-poset-div',
    topicId: 'bh-discrete-structures',
    level: 1,
    title: 'Divisibility Lattice: Meets & Joins',
    difficulty: 'warmup',
    estimatedMinutes: 6,
    statement:
      'Consider the poset $(D_{36}, \\mid)$ consisting of all positive divisors of $36$ ordered by divisibility ($a \\preceq b \\iff a \\mid b$).\n\n1. Compute the **meet** $12 \\land 18$ and **join** $12 \\lor 18$.\n2. Enter the ordered pair `(meet, join)`.',
    answer: {
      kind: 'vector',
      values: [6, 36],
      display: '(6, 36)',
      placeholder: 'e.g. (6, 36)',
    },
    hints: [
      { title: 'Translate meet and join for divisibility', body: 'The greatest lower bound (meet) of $a$ and $b$ under divisibility is the largest divisor of both — namely $\\gcd(a, b)$.' },
      { title: 'Translate join', body: 'The least upper bound (join) is the smallest common multiple — namely $\\operatorname{lcm}(a, b)$.' },
      { title: 'Compute for $12 = 2^2 \\cdot 3$ and $18 = 2 \\cdot 3^2$', body: 'Take min exponents for meet ($2^1 \\cdot 3^1 = 6$) and max exponents for join ($2^2 \\cdot 3^2 = 36$).' },
    ],
    solutionSteps: [
      { label: 'Prime factorizations', content: '$12 = 2^2 \\cdot 3^1$, $18 = 2^1 \\cdot 3^2$.' },
      { label: 'Meet and join', content: '$12 \\land 18 = \\gcd(12, 18) = 2^1 \\cdot 3^1 = 6$, and $12 \\lor 18 = \\operatorname{lcm}(12, 18) = 2^2 \\cdot 3^2 = 36$.' },
    ],
    keyTakeaway: 'The divisibility lattice is isomorphic to a product of integer chains via prime-exponent vectors, turning $\\gcd$/$\\operatorname{lcm}$ into coordinate-wise $\\min$/$\\max$.',
    courseworkRef: 'coursework/1-discrete-mathematics-and-combinatorics/discrete-structures/problems/02_lattices_and_posets.py',
  },
];
