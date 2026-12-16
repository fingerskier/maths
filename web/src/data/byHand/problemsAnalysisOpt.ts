import type { ByHandProblem } from '../../types/study';
import { randInt, uid } from '../../lib/rng';

export const ANALYSIS_OPT_PROB_PROBLEMS: ByHandProblem[] = [
  // =========================================================================
  // LEVEL 2: Multivariable Calculus
  // =========================================================================
  {
    id: 'bh-2-multi-partial',
    topicId: 'bh-multivariable',
    level: 2,
    title: 'Partial Derivatives & Gradient Vector',
    difficulty: 'warmup',
    estimatedMinutes: 6,
    statement:
      'For the function $f(x, y) = x^2 y + y^3 - 2x y^2$:\n\n1. Compute $\\dfrac{\\partial f}{\\partial x}$ and $\\dfrac{\\partial f}{\\partial y}$ analytically.\n2. Evaluate the gradient $\\nabla f(1, 2)$ and enter it as `(df/dx, df/dy)`.',
    answer: {
      kind: 'vector',
      values: [-4, 5],
      display: '(-4, 5)',
      placeholder: 'e.g. (-4, 5)',
    },
    hints: [
      { title: 'Treat the other variable as constant', body: 'When differentiating with respect to $x$, treat $y$ as a constant: $\\frac{\\partial}{\\partial x}(x^2 y) = 2xy$, $\\frac{\\partial}{\\partial x}(y^3) = 0$.' },
      { title: 'Write both partial derivatives', body: '$f_x(x, y) = 2xy - 2y^2$ and $f_y(x, y) = x^2 + 3y^2 - 4xy$.' },
      { title: 'Plug in $(1, 2)$', body: '$f_x(1,2) = 2(1)(2) - 2(4) = -4$; $f_y(1,2) = 1 + 12 - 8 = 5$.' },
    ],
    solutionSteps: [
      { label: 'Partial w.r.t. $x$', content: '$\\frac{\\partial f}{\\partial x} = 2xy - 2y^2 \\implies f_x(1,2) = 4 - 8 = -4$.' },
      { label: 'Partial w.r.t. $y$', content: '$\\frac{\\partial f}{\\partial y} = x^2 + 3y^2 - 4xy \\implies f_y(1,2) = 1 + 12 - 8 = 5$.' },
      { label: 'Gradient', content: '$\\nabla f(1, 2) = (-4, 5)$.' },
    ],
    keyTakeaway: 'The gradient $\\nabla f(x_0, y_0)$ points in the direction of steepest ascent and is perpendicular to the level curve through $(x_0, y_0)$.',
    courseworkRef: 'coursework/2-calculus-and-analysis/multivariable-calculus/problems/01_partial_derivatives.py',
    generateVariant: (rng) => {
      const a = randInt(rng, 1, 4);
      const b = randInt(rng, 1, 3);
      const c = randInt(rng, 1, 4);
      const x0 = randInt(rng, -2, 3);
      const y0 = randInt(rng, -2, 3);
      const fx = 2 * a * x0 * y0 - c * y0 * y0;
      const fy = a * x0 * x0 + 3 * b * y0 * y0 - 2 * c * x0 * y0;
      return {
        id: uid('bh-grad'),
        topicId: 'bh-multivariable',
        level: 2,
        title: 'Fresh Gradient Evaluation',
        difficulty: 'warmup',
        estimatedMinutes: 6,
        statement: `For $f(x, y) = ${a}x^2 y + ${b}y^3 - ${c}x y^2$, compute the gradient $\\nabla f(${x0}, ${y0})$ as \`(fx, fy)\`.`,
        answer: { kind: 'vector', values: [fx, fy], display: `(${fx}, ${fy})`, placeholder: '(fx, fy)' },
        hints: [
          { title: 'Partial w.r.t. $x$', body: `$f_x = ${2 * a}xy - ${c}y^2$.` },
          { title: 'Partial w.r.t. $y$', body: `$f_y = ${a}x^2 + ${3 * b}y^2 - ${2 * c}xy$.` },
          { title: 'Substitute $(x_0, y_0)$', body: `$f_x(${x0},${y0}) = ${fx}$, $f_y(${x0},${y0}) = ${fy}$.` },
        ],
        solutionSteps: [
          { label: 'Evaluate partials', content: `$\\nabla f(${x0}, ${y0}) = (${fx}, ${fy})$.` },
        ],
        keyTakeaway: 'Check mixed partials $f_{xy} = f_{yx}$ whenever you want a quick consistency check on your derivatives.',
        courseworkRef: 'coursework/2-calculus-and-analysis/multivariable-calculus/problems/01_partial_derivatives.py',
      };
    },
  },
  {
    id: 'bh-2-multi-lagrange',
    topicId: 'bh-multivariable',
    level: 2,
    title: 'Constrained Extrema via Lagrange Multipliers',
    difficulty: 'standard',
    estimatedMinutes: 10,
    statement:
      'Find the **maximum value** of $f(x, y) = x + 2y$ subject to the unit-circle constraint:\n\n$$g(x, y) = x^2 + y^2 = 5$$',
    answer: {
      kind: 'number',
      value: 5,
      display: '5',
    },
    hints: [
      { title: 'Set gradients parallel: $\\nabla f = \\lambda \\nabla g$', body: '$(1, 2) = \\lambda(2x, 2y)$, so $x = \\frac{1}{2\\lambda}$ and $y = \\frac{1}{\\lambda}$. Notice $y = 2x$!' },
      { title: 'Substitute into the constraint', body: '$x^2 + (2x)^2 = 5 \\implies 5x^2 = 5 \\implies x = \\pm 1$.' },
      { title: 'Compare the two stationary points', body: 'At $(1, 2)$, $f = 1 + 4 = 5$; at $(-1, -2)$, $f = -5$.' },
    ],
    solutionSteps: [
      { label: 'Lagrange condition', content: '$\\nabla f = \\lambda \\nabla g \\implies 1 = 2\\lambda x,\\; 2 = 2\\lambda y \\implies y = 2x$.' },
      { label: 'Enforce constraint', content: '$x^2 + (2x)^2 = 5 \\implies x = \\pm 1$, giving stationary points $(1, 2)$ and $(-1, -2)$.' },
      { label: 'Maximum value', content: '$f(1, 2) = 1 + 2(2) = 5$ (and by Cauchy–Schwarz, $|(1,2)\\cdot(x,y)| \\le \\sqrt{5}\\sqrt{5} = 5$).' },
    ],
    keyTakeaway: 'Lagrange multipliers capture the geometric fact that constrained optima occur where the objective’s level set is tangent to the constraint curve.',
    courseworkRef: 'coursework/2-calculus-and-analysis/multivariable-calculus/problems/05_lagrange_multipliers.py',
  },

  // =========================================================================
  // LEVEL 2: Ordinary Differential Equations
  // =========================================================================
  {
    id: 'bh-2-ode-second-order',
    topicId: 'bh-ode',
    level: 2,
    title: 'Second-Order Constant-Coefficient IVP',
    difficulty: 'standard',
    estimatedMinutes: 9,
    statement:
      'Solve the initial value problem by hand:\n\n$$y\'\' - 5y\' + 6y = 0, \\qquad y(0) = 3, \\quad y\'(0) = 7$$\n\nEnter the solution $y(t)$ in terms of $t$ (e.g. `2*exp(2*t) + exp(3*t)`).',
    answer: {
      kind: 'symbolic',
      expression: '2*exp(2*t) + exp(3*t)',
      variables: ['t'],
      domain: { t: [0.1, 2.0] },
      display: '2e^{2t} + e^{3t}',
      placeholder: 'e.g. 2*exp(2*t) + exp(3*t)',
    },
    hints: [
      { title: 'Form the characteristic equation', body: 'Try $y = e^{rt}$: $r^2 - 5r + 6 = 0 \\implies (r - 2)(r - 3) = 0$.' },
      { title: 'Write the general solution', body: '$y(t) = c_1 e^{2t} + c_2 e^{3t}$, so $y\'(t) = 2c_1 e^{2t} + 3c_2 e^{3t}$.' },
      { title: 'Apply the initial conditions at $t = 0$', body: '$c_1 + c_2 = 3$ and $2c_1 + 3c_2 = 7 \\implies c_2 = 1, c_1 = 2$.' },
    ],
    solutionSteps: [
      { label: 'Characteristic roots', content: '$r^2 - 5r + 6 = (r-2)(r-3) = 0 \\implies r_1 = 2, r_2 = 3$.' },
      { label: 'Match initial data', content: '$c_1 + c_2 = 3$ and $2c_1 + 3c_2 = 7$. Subtracting $2\\times$ the first gives $c_2 = 1$, hence $c_1 = 2$.' },
      { label: 'Solution', content: '$y(t) = 2e^{2t} + e^{3t}$.' },
    ],
    keyTakeaway: 'Constant-coefficient linear ODEs turn calculus into polynomial root finding because differentiation acts diagonally on exponentials $e^{rt}$.',
    courseworkRef: 'coursework/2-calculus-and-analysis/differential-equations/problems/03_second_order_constant_coeff.py',
  },
  {
    id: 'bh-2-ode-integrating-factor',
    topicId: 'bh-ode',
    level: 2,
    title: 'First-Order Linear ODE via Integrating Factor',
    difficulty: 'standard',
    estimatedMinutes: 8,
    statement:
      'Solve the first-order linear ODE by hand:\n\n$$\\frac{dy}{dt} + 2y = 6e^t, \\qquad y(0) = 5$$\n\nEnter $y(t)$ as a function of $t$.',
    answer: {
      kind: 'symbolic',
      expression: '2*exp(t) + 3*exp(-2*t)',
      variables: ['t'],
      domain: { t: [0.1, 2.0] },
      display: '2e^{t} + 3e^{-2t}',
      placeholder: 'e.g. 2*exp(t) + 3*exp(-2*t)',
    },
    hints: [
      { title: 'Find the integrating factor $\\mu(t) = e^{\\int P(t)\\,dt}$', body: 'Here $P(t) = 2$, so $\\mu(t) = e^{2t}$. Multiply the entire equation by $e^{2t}$.' },
      { title: 'Collapse the left-hand side via the product rule', body: '$\\frac{d}{dt}(e^{2t} y) = 6e^{3t}$. Integrate both sides with respect to $t$.' },
      { title: 'Divide by $e^{2t}$ and match $y(0) = 5$', body: '$e^{2t} y = 2e^{3t} + C \\implies y(t) = 2e^t + Ce^{-2t}$. Setting $t=0$ gives $2 + C = 5 \\implies C = 3$.' },
    ],
    solutionSteps: [
      { label: 'Integrating factor', content: '$\\mu(t) = e^{\\int 2\\,dt} = e^{2t} \\implies \\frac{d}{dt}(e^{2t} y) = 6e^{3t}$.' },
      { label: 'Integrate', content: '$e^{2t}y = 2e^{3t} + C \\implies y(t) = 2e^t + Ce^{-2t}$.' },
      { label: 'Initial condition', content: '$y(0) = 2 + C = 5 \\implies C = 3$, so $y(t) = 2e^t + 3e^{-2t}$.' },
    ],
    keyTakeaway: 'The integrating factor reverses the product rule, converting any first-order linear ODE into a single direct antiderivative.',
    courseworkRef: 'coursework/2-calculus-and-analysis/differential-equations/problems/02_linear_first_order.py',
  },

  // =========================================================================
  // LEVEL 2: Partial Differential Equations
  // =========================================================================
  {
    id: 'bh-2-pde-heat-decay',
    topicId: 'bh-pde',
    level: 2,
    title: '1D Heat Equation: Separation of Variables',
    difficulty: 'stretch',
    estimatedMinutes: 12,
    statement:
      'Consider the 1D heat equation on $x \\in [0, \\pi]$ with diffusivity $\\alpha = 1$ and zero boundary temperatures:\n\n$$u_t = u_{xx}, \\qquad u(0, t) = u(\\pi, t) = 0, \\qquad u(x, 0) = 4\\sin(x) - 2\\sin(3x)$$\n\n1. Use separation of variables $u(x, t) = X(x)T(t)$ to find $u(x, t)$.\n2. Evaluate the exact coefficient of $\\sin(3x)$ at $t = 1$ — i.e., write the expression for $u(x, t)$ in terms of `x` and `t`.',
    answer: {
      kind: 'symbolic',
      expression: '4*exp(-t)*sin(x) - 2*exp(-9*t)*sin(3*x)',
      variables: ['x', 't'],
      domain: { x: [0.3, 2.5], t: [0.1, 1.5] },
      display: '4e^{-t}\\sin(x) - 2e^{-9t}\\sin(3x)',
      placeholder: 'e.g. 4*exp(-t)*sin(x) - 2*exp(-9*t)*sin(3*x)',
    },
    hints: [
      { title: 'Separate variables $u(x,t) = X(x)T(t)$', body: '$\\frac{T\'}{T} = \\frac{X\'\'}{X} = -\\lambda$. With $X(0) = X(\\pi) = 0$, the eigenfunctions are $X_n(x) = \\sin(nx)$ with $\\lambda_n = n^2$.' },
      { title: 'Solve each time mode $T_n\' = -n^2 T_n$', body: 'Each mode decays exponentially: $T_n(t) = b_n e^{-n^2 t}$.' },
      { title: 'Superpose to match $u(x, 0)$', body: 'The initial condition is already a finite sine sum with $n=1$ ($b_1 = 4$) and $n=3$ ($b_3 = -2$, decay rate $3^2 = 9$).' },
    ],
    solutionSteps: [
      { label: 'Eigenmodes', content: 'Dirichlet BCs on $[0,\\pi]$ yield $u_n(x,t) = e^{-n^2 t}\\sin(nx)$ for $n = 1, 2, \\ldots$' },
      { label: 'Superposition', content: 'Matching $u(x, 0) = 4\\sin(x) - 2\\sin(3x)$ immediately picks out $n=1$ and $n=3$: $u(x,t) = 4e^{-t}\\sin(x) - 2e^{-9t}\\sin(3x)$.' },
    ],
    keyTakeaway: 'Higher spatial frequencies decay dramatically faster under diffusion ($e^{-n^2 t}$), which is why heat smooths sharp temperature kinks almost instantly.',
    courseworkRef: 'coursework/2-calculus-and-analysis/partial-differential-equations/problems/01_heat_equation_1d.py',
  },

  // =========================================================================
  // LEVEL 3: Linear Programming & Duality
  // =========================================================================
  {
    id: 'bh-3-lp-graphical-dual',
    topicId: 'bh-linear-prog',
    level: 3,
    title: 'LP Corner-Point Optimum & Strong Duality Check',
    difficulty: 'standard',
    estimatedMinutes: 10,
    statement:
      'Solve the linear program by hand (identifying the binding constraints and verifying via the dual):\n\n$$\\max\\; z = 3x_1 + 5x_2 \\quad \\text{subject to}\\quad \\begin{cases} x_1 \\le 4 \\\\ 2x_2 \\le 12 \\\\ 3x_1 + 2x_2 \\le 18 \\\\ x_1, x_2 \\ge 0 \\end{cases}$$\n\nEnter the optimal objective value $z^*$.',
    answer: {
      kind: 'number',
      value: 36,
      display: '36 (at x_1 = 2, x_2 = 6)',
    },
    hints: [
      { title: 'List the extreme points of the feasible polygon', body: 'Check intersections of the boundary lines $x_1=0, x_2=0, x_1=4, x_2=6, 3x_1+2x_2=18$.' },
      { title: 'Evaluate $z = 3x_1 + 5x_2$ at the active corners', body: 'Corners: $(0,6) \\to 30$; $(2,6) \\to 36$; $(4,3) \\to 27$; $(4,0) \\to 12$.' },
      { title: 'Verify optimality via a dual certificate', body: 'Write dual multipliers $y_1=0, y_2=\\frac{3}{2}, y_3=1$: $3x_1 + 5x_2 = \\frac{3}{2}(2x_2) + 1(3x_1 + 2x_2) \\le \\frac{3}{2}(12) + 1(18) = 36$!' },
    ],
    solutionSteps: [
      { label: 'Binding intersection', content: 'Intersecting $x_2 = 6$ with $3x_1 + 2x_2 = 18$ gives $3x_1 + 12 = 18 \\implies x_1 = 2$. At $(2, 6)$, $x_1 = 2 \\le 4$ is strictly feasible and $z = 3(2) + 5(6) = 36$.' },
      { label: 'Dual proof of optimality', content: 'Combining $\\frac{3}{2}(2x_2 \\le 12) + 1(3x_1 + 2x_2 \\le 18)$ yields $3x_1 + 5x_2 \\le 36$ for ALL feasible $(x_1, x_2)$, certifying $z^* = 36$.' },
    ],
    keyTakeaway: 'A single non-negative linear combination of constraints (the dual solution) provides an airtight, elementary upper bound proving global LP optimality.',
    courseworkRef: 'coursework/3-optimization/linear-programming/problems/03_duality.py',
  },

  // =========================================================================
  // LEVEL 3: Nonlinear Programming & KKT
  // =========================================================================
  {
    id: 'bh-3-nlp-kkt',
    topicId: 'bh-nonlinear-prog',
    level: 3,
    title: 'Convex Quadratic Optimization via KKT Conditions',
    difficulty: 'standard',
    estimatedMinutes: 10,
    statement:
      'Minimize $f(x, y) = (x - 3)^2 + (y - 2)^2$ subject to the linear inequality constraint:\n\n$$x + y \\le 3$$\n\nUse the Karush–Kuhn–Tucker (KKT) conditions to find the optimal point $(x^*, y^*)$.',
    answer: {
      kind: 'vector',
      values: [2, 1],
      display: '(2, 1)',
      placeholder: 'e.g. (2, 1)',
    },
    hints: [
      { title: 'Check whether the unconstrained minimum is feasible', body: 'Unconstrained minimum is $(3, 2)$, which has $3 + 2 = 5 > 3$ (infeasible). Therefore the inequality constraint must be active: $x + y = 3$ with $\\mu > 0$.' },
      { title: 'Write KKT stationarity $\\nabla f + \\mu \\nabla g = 0$', body: 'With $g(x, y) = x + y - 3 \\le 0$: $2(x - 3) + \\mu = 0$ and $2(y - 2) + \\mu = 0$.' },
      { title: 'Solve for $x, y, \\mu$', body: 'Subtracting gives $x - 3 = y - 2 \\implies x - y = 1$. Together with $x + y = 3$, we get $x = 2, y = 1$, and $\\mu = 2 > 0$.' },
    ],
    solutionSteps: [
      { label: 'Active-set check', content: 'Unconstrained minimizer $(3, 2)$ violates $x + y \\le 3$, so by convexity the constraint is active ($x + y = 3$) and $\\mu > 0$.' },
      { label: 'KKT stationarity', content: '$2(x - 3) + \\mu = 0$ and $2(y - 2) + \\mu = 0 \\implies x - y = 1$.' },
      { label: 'Solve & verify dual feasibility', content: 'Solving $x + y = 3, x - y = 1$ gives $(x^*, y^*) = (2, 1)$ with $\\mu = 2 \\ge 0$ (geometrically, the orthogonal projection of $(3,2)$ onto the half-space $x+y \\le 3$).' },
    ],
    keyTakeaway: 'For convex objectives with affine constraints, KKT conditions are both necessary and sufficient for global optimality.',
    courseworkRef: 'coursework/3-optimization/nonlinear-programming/problems/03_kkt_conditions.py',
  },

  // =========================================================================
  // LEVEL 3: Gradient Descent
  // =========================================================================
  {
    id: 'bh-3-gd-stability',
    topicId: 'bh-gradient-descent',
    level: 3,
    title: 'Maximum Stable Step Size for Quadratic Gradient Descent',
    difficulty: 'standard',
    estimatedMinutes: 8,
    statement:
      'Consider minimizing the strictly convex quadratic $f(x, y) = \\frac{1}{2}\\bigl(2x^2 + 10y^2\\bigr)$ using fixed-step gradient descent:\n\n$$z_{k+1} = z_k - \\alpha \\nabla f(z_k)$$\n\nWhat is the **supremum (upper limit) on step size $\\alpha$** for which gradient descent converges from any starting point $z_0$? (Enter as a fraction or decimal.)',
    answer: {
      kind: 'number',
      value: 0.2,
      display: '1/5 (0.2)',
      placeholder: 'e.g. 1/5',
    },
    hints: [
      { title: 'Write the update separately along each eigen-axis', body: '$\\nabla f(x, y) = (2x, 10y)$, so $x_{k+1} = (1 - 2\\alpha) x_k$ and $y_{k+1} = (1 - 10\\alpha) y_k$.' },
      { title: 'Require contraction $|1 - \\alpha \\lambda_i| < 1$ for every eigenvalue', body: 'We need $|1 - 2\\alpha| < 1$ AND $|1 - 10\\alpha| < 1$.' },
      { title: 'Identify the bottleneck eigenvalue', body: 'The largest curvature $\\lambda_{\\max} = 10$ forces $0 < \\alpha < \\frac{2}{\\lambda_{\\max}} = \\frac{2}{10} = \\frac{1}{5}$.' },
    ],
    solutionSteps: [
      { label: 'Decoupled recursion', content: 'Hessian $H = \\operatorname{diag}(2, 10)$ gives $x_{k+1} = (1-2\\alpha)x_k$ and $y_{k+1} = (1-10\\alpha)y_k$.' },
      { label: 'Stability bound', content: 'Convergence requires $|1 - \\alpha \\lambda_i| < 1 \\iff 0 < \\alpha < \\frac{2}{\\lambda_i}$. The tightest bound is $\\alpha < \\frac{2}{10} = 0.2$.' },
    ],
    keyTakeaway: 'Steepest curvature ($L = \\lambda_{\\max}$) dictates the stability ceiling $\\alpha < 2/L$, while the condition number $\\kappa = \\lambda_{\\max}/\\lambda_{\\min}$ dictates how slowly the flat direction converges.',
    courseworkRef: 'coursework/3-optimization/gradient-descent/problems/07_convergence_analysis.py',
  },

  // =========================================================================
  // LEVEL 4: Probability & Stochastic Processes
  // =========================================================================
  {
    id: 'bh-4-prob-markov',
    topicId: 'bh-probability-stochastic',
    level: 4,
    title: 'Stationary Distribution of a 2-State Markov Chain',
    difficulty: 'warmup',
    estimatedMinutes: 7,
    statement:
      'A weather model transitions daily between **Sunny (State 1)** and **Rainy (State 2)** with transition matrix:\n\n$$P = \\begin{pmatrix} 0.8 & 0.2 \\\\ 0.6 & 0.4 \\end{pmatrix}$$\n\nFind the stationary distribution $\\pi = (\\pi_1, \\pi_2)$ satisfying $\\pi P = \\pi$ and $\\pi_1 + \\pi_2 = 1$. Enter `(\\pi_1, \\pi_2)`.',
    answer: {
      kind: 'vector',
      values: [0.75, 0.25],
      display: '(3/4, 1/4)',
      placeholder: 'e.g. (3/4, 1/4)',
    },
    hints: [
      { title: 'Use detailed balance between the two states', body: 'In equilibrium, probability flow out of Sunny equals flow into Sunny: $0.2\\,\\pi_1 = 0.6\\,\\pi_2$.' },
      { title: 'Express $\\pi_1$ in terms of $\\pi_2$', body: '$\\pi_1 = 3\\pi_2$.' },
      { title: 'Normalize $\\pi_1 + \\pi_2 = 1$', body: '$3\\pi_2 + \\pi_2 = 1 \\implies \\pi_2 = \\frac{1}{4}, \\pi_1 = \\frac{3}{4}$.' },
    ],
    solutionSteps: [
      { label: 'Balance equation', content: '$\\pi_1 = 0.8\\pi_1 + 0.6\\pi_2 \\implies 0.2\\pi_1 = 0.6\\pi_2 \\implies \\pi_1 = 3\\pi_2$.' },
      { label: 'Normalize', content: '$4\\pi_2 = 1 \\implies \\pi = (\\frac{3}{4}, \\frac{1}{4})$.' },
    ],
    keyTakeaway: 'For any 2-state chain with off-diagonal rates $p_{12}, p_{21}$, equilibrium flow balance immediately gives $\\pi = \\left(\\frac{p_{21}}{p_{12}+p_{21}},\\; \\frac{p_{12}}{p_{12}+p_{21}}\\right)$.',
    courseworkRef: 'coursework/4-probability-and-statistics/probability-and-stochastic-processes/problems/03_markov_chains.py',
  },
  {
    id: 'bh-4-prob-bayes-test',
    topicId: 'bh-probability-stochastic',
    level: 4,
    title: 'Base-Rate Update via Bayes’ Theorem',
    difficulty: 'standard',
    estimatedMinutes: 7,
    statement:
      'A rare condition affects $1\\%$ of a population ($P(D) = 0.01$). A diagnostic test has:\n\n- Sensitivity $P(+ \\mid D) = 0.99$\n- False-positive rate $P(+ \\mid \\neg D) = 0.04$\n\nGiven that a randomly selected person tests **positive**, what is the exact posterior probability $P(D \\mid +)$? (Enter as a fraction or decimal rounded to 3+ digits.)',
    answer: {
      kind: 'number',
      value: 99 / 495,
      tolerance: 0.001,
      display: '1/5 (0.20)',
      placeholder: 'e.g. 1/5 or 0.2',
    },
    hints: [
      { title: 'Think in natural frequencies (e.g., 10,000 people)', body: 'Out of $10\\,000$ people, $100$ have the condition and $9\\,900$ do not.' },
      { title: 'Count true positives vs false positives', body: 'True positives: $0.99 \\times 100 = 99$. False positives: $0.04 \\times 9900 = 396$.' },
      { title: 'Divide true positives by all positives', body: '$P(D \\mid +) = \\frac{99}{99 + 396} = \\frac{99}{495} = \\frac{1}{5} = 0.20$.' },
    ],
    solutionSteps: [
      { label: 'Bayes’ formula', content: '$P(D \\mid +) = \\frac{0.99 \\times 0.01}{0.99 \\times 0.01 + 0.04 \\times 0.99} = \\frac{1}{1 + 4} = \\frac{1}{5} = 0.20$.' },
    ],
    keyTakeaway: 'Notice how $0.99$ cancels cleanly between numerator and denominator! In odds form, prior odds $1:99$ times likelihood ratio $99:4$ instantly yields posterior odds $1:4$ ($20\\%$).',
    courseworkRef: 'coursework/4-probability-and-statistics/probability-and-stochastic-processes/problems/01_discrete_probability.py',
  },

  // =========================================================================
  // LEVEL 4: Statistical Inference & Regression
  // =========================================================================
  {
    id: 'bh-4-stat-mle-exp',
    topicId: 'bh-statistical-inference',
    level: 4,
    title: 'Maximum Likelihood Estimator for Exponential Lifetimes',
    difficulty: 'standard',
    estimatedMinutes: 8,
    statement:
      'Suppose $x_1, x_2, \\ldots, x_n$ are i.i.d. observations from an Exponential($\\lambda$) distribution with density $f(x \\mid \\lambda) = \\lambda e^{-\\lambda x}$ ($x > 0$).\n\n1. Derive the MLE $\\hat{\\lambda}_{\\text{MLE}}$ by maximizing the log-likelihood.\n2. For the observed sample $\\{2, 5, 3, 6\\}$, evaluate $\\hat{\\lambda}_{\\text{MLE}}$.',
    answer: {
      kind: 'number',
      value: 0.25,
      display: '1/4 (0.25)',
      placeholder: 'e.g. 1/4',
    },
    hints: [
      { title: 'Write the log-likelihood $\\ell(\\lambda)$', body: '$L(\\lambda) = \\prod_{i=1}^n \\lambda e^{-\\lambda x_i} = \\lambda^n e^{-\\lambda \\sum x_i}$, so $\\ell(\\lambda) = n \\ln\\lambda - \\lambda \\sum_{i=1}^n x_i$.' },
      { title: 'Differentiate and set to zero', body: '$\\frac{d\\ell}{d\\lambda} = \\frac{n}{\\lambda} - \\sum x_i = 0 \\implies \\hat{\\lambda} = \\frac{n}{\\sum x_i} = \\frac{1}{\\bar{x}}$.' },
      { title: 'Plug in $\\{2, 5, 3, 6\\}$', body: 'Sample mean $\\bar{x} = \\frac{2+5+3+6}{4} = 4$, so $\\hat{\\lambda} = \\frac{1}{4}$.' },
    ],
    solutionSteps: [
      { label: 'Log-likelihood derivative', content: '$\\ell\'(\\lambda) = \\frac{n}{\\lambda} - \\sum_{i=1}^n x_i = 0 \\implies \\hat{\\lambda}_{\\text{MLE}} = \\frac{1}{\\bar{x}}$ (and $\\ell\'\'(\\lambda) = -n/\\lambda^2 < 0$ confirms a maximum).' },
      { label: 'Numeric evaluation', content: '$\\bar{x} = \\frac{16}{4} = 4 \\implies \\hat{\\lambda}_{\\text{MLE}} = \\frac{1}{4} = 0.25$.' },
    ],
    keyTakeaway: 'Taking the logarithm converts products of densities into sums whose stationary conditions match intuitive sample moments.',
    courseworkRef: 'coursework/4-probability-and-statistics/statistical-modeling-and-inference/problems/01_estimation.py',
  },
  {
    id: 'bh-4-data-ols',
    topicId: 'bh-data-regression',
    level: 4,
    title: 'Simple Least-Squares Slope & Intercept by Hand',
    difficulty: 'warmup',
    estimatedMinutes: 7,
    statement:
      'Fit an ordinary least-squares line $\\hat{y} = \\beta_0 + \\beta_1 x$ to the three data points:\n\n$$(0, 1), \\quad (1, 3), \\quad (2, 2)$$\n\nCompute the exact least-squares parameter vector `(\\beta_0, \\beta_1)`.',
    answer: {
      kind: 'vector',
      values: [1.5, 0.5],
      display: '(3/2, 1/2)',
      placeholder: 'e.g. (3/2, 1/2)',
    },
    hints: [
      { title: 'Center $x$ and $y$ around their means', body: '$\\bar{x} = 1$, $\\bar{y} = 2$. Centered $x$: $(-1, 0, 1)$; centered $y$: $(-1, 1, 0)$.' },
      { title: 'Compute the slope $\\beta_1 = \\frac{\\sum (x_i - \\bar{x})(y_i - \\bar{y})}{\\sum (x_i - \\bar{x})^2}$', body: 'Numerator: $(-1)(-1) + 0(1) + 1(0) = 1$. Denominator: $1 + 0 + 1 = 2 \\implies \\beta_1 = \\frac{1}{2}$.' },
      { title: 'Recover intercept from $(\\bar{x}, \\bar{y})$', body: '$\\beta_0 = \\bar{y} - \\beta_1 \\bar{x} = 2 - \\frac{1}{2}(1) = \\frac{3}{2}$.' },
    ],
    solutionSteps: [
      { label: 'Centered covariance / variance', content: '$\\bar{x} = 1, \\bar{y} = 2 \\implies \\beta_1 = \\frac{(-1)(-1) + (0)(1) + (1)(0)}{(-1)^2 + 0^2 + 1^2} = \\frac{1}{2}$.' },
      { label: 'Intercept', content: '$\\beta_0 = \\bar{y} - \\beta_1 \\bar{x} = 2 - \\frac{1}{2} = \\frac{3}{2}$. Thus $(\\beta_0, \\beta_1) = (3/2, 1/2)$.' },
    ],
    keyTakeaway: 'Centering data first makes the normal-equation matrix $X^\\top X$ diagonal for simple linear regression, reducing slope computation to one dot product.',
    courseworkRef: 'coursework/4-probability-and-statistics/data-analysis/problems/02_regression_basics.py',
  },
];
