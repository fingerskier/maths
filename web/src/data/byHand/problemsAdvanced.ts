import type { ByHandProblem } from '../../types/study';

export const ADVANCED_BY_HAND_PROBLEMS: ByHandProblem[] = [
  // =========================================================================
  // LEVEL 5: Numerical & Scientific Computing
  // =========================================================================
  {
    id: 'bh-5-num-newton-step',
    topicId: 'bh-numerical-analysis',
    level: 5,
    title: 'Two Hand Iterations of Newton’s Method for $\\sqrt{2}$',
    difficulty: 'warmup',
    estimatedMinutes: 6,
    statement:
      'Apply Newton’s method to $f(x) = x^2 - 2 = 0$ starting from $x_0 = 1$:\n\n$$x_{k+1} = x_k - \\frac{f(x_k)}{f\'(x_k)}$$\n\nCompute the exact rational iterate **$x_2$** (after two steps) by hand.',
    answer: {
      kind: 'number',
      value: 17 / 12,
      display: '17/12 (≈ 1.4167)',
      placeholder: 'e.g. 17/12',
    },
    hints: [
      { title: 'Simplify the Newton update for $x^2 - 2$', body: '$x_{k+1} = x_k - \\frac{x_k^2 - 2}{2x_k} = \\frac{1}{2}\\left(x_k + \\frac{2}{x_k}\\right)$ (the classical average-with-quotient rule!).' },
      { title: 'Compute $x_1$', body: '$x_1 = \\frac{1}{2}(1 + 2/1) = \\frac{3}{2}$.' },
      { title: 'Compute $x_2$', body: '$x_2 = \\frac{1}{2}\\left(\\frac{3}{2} + \\frac{4}{3}\\right) = \\frac{1}{2}\\cdot\\frac{17}{6} = \\frac{17}{12}$.' },
    ],
    solutionSteps: [
      { label: 'Step 1', content: '$x_1 = \\frac{1}{2}\\left(1 + \\frac{2}{1}\\right) = \\frac{3}{2} = 1.5$.' },
      { label: 'Step 2', content: '$x_2 = \\frac{1}{2}\\left(\\frac{3}{2} + \\frac{4}{3}\\right) = \\frac{17}{12} \\approx 1.4167$ (already accurate to within $0.0025$ of $\\sqrt{2} = 1.4142\\ldots$!).' },
    ],
    keyTakeaway: 'Quadratic convergence roughly doubles the number of accurate digits at every iteration ($x_3 = 577/408 \\approx 1.4142157$, 5 accurate digits!).',
    courseworkRef: 'coursework/5-numerical-and-scientific-computing/numerical-analysis/problems/01_root_finding.py',
  },
  {
    id: 'bh-5-num-simpson',
    topicId: 'bh-numerical-analysis',
    level: 5,
    title: 'Simpson’s Rule Quadrature & Exactness Degree',
    difficulty: 'standard',
    estimatedMinutes: 7,
    statement:
      'Use Simpson’s rule with $n = 2$ subintervals ($h = 1$) to approximate:\n\n$$I = \\int_0^2 x^3\\,dx$$\n\nCompute the Simpson approximation by hand and compare it against the exact integral.',
    answer: {
      kind: 'number',
      value: 4,
      display: '4 (exact!)',
    },
    hints: [
      { title: 'Recall Simpson’s formula for 3 nodes $x_0=0, x_1=1, x_2=2$', body: '$S = \\frac{h}{3}\\bigl[f(x_0) + 4f(x_1) + f(x_2)\\bigr]$.' },
      { title: 'Evaluate $f(x) = x^3$ at the nodes', body: '$f(0) = 0$, $f(1) = 1$, $f(2) = 8$.' },
      { title: 'Combine', body: '$S = \\frac{1}{3}(0 + 4(1) + 8) = \\frac{12}{3} = 4$ — matching $\\left[\\frac{x^4}{4}\\right]_0^2 = 4$ with zero error!' },
    ],
    solutionSteps: [
      { label: 'Simpson rule', content: '$S = \\frac{1}{3}(0^3 + 4\\cdot 1^3 + 2^3) = \\frac{12}{3} = 4$.' },
      { label: 'Why zero error on a cubic?', content: 'Although Simpson’s rule interpolates a quadratic, symmetry cancels the odd cubic error term, giving degree of exactness $3$ (error $\\propto f^{(4)}(\\xi)h^4$).' },
    ],
    keyTakeaway: 'Symmetry grants Simpson’s rule a "free" extra order of exactness, integrating all cubics with zero error.',
    courseworkRef: 'coursework/5-numerical-and-scientific-computing/numerical-analysis/problems/03_numerical_integration.py',
  },
  {
    id: 'bh-5-hpc-dft4',
    topicId: 'bh-hpc-spectral',
    level: 5,
    title: '4-Point Discrete Fourier Transform by Hand',
    difficulty: 'standard',
    estimatedMinutes: 8,
    statement:
      'Compute the 4-point DFT $X_k = \\sum_{n=0}^{3} x_n e^{-i 2\\pi k n / 4}$ of the real signal $x = (1, 0, -1, 0)$.\n\nEnter the vector of real parts (all imaginary parts vanish here!) `(X_0, X_1, X_2, X_3)`.',
    answer: {
      kind: 'vector',
      values: [0, 2, 0, 2],
      display: '(0, 2, 0, 2)',
      placeholder: 'e.g. (0, 2, 0, 2)',
    },
    hints: [
      { title: 'Use the 4th root of unity $\\omega = e^{-i\\pi/2} = -i$', body: 'Only $n=0$ ($x_0=1$) and $n=2$ ($x_2=-1$) are non-zero, so $X_k = 1 + (-1)(-i)^{2k} = 1 - (-1)^k$!' },
      { title: 'Evaluate $1 - (-1)^k$ for $k = 0, 1, 2, 3$', body: '$k=0 \\to 0$, $k=1 \\to 2$, $k=2 \\to 0$, $k=3 \\to 2$.' },
    ],
    solutionSteps: [
      { label: 'Evaluate sum', content: '$X_k = x_0 \\omega^0 + x_2 \\omega^{2k} = 1 - (-1)^k$.' },
      { label: 'Spectrum', content: '$X = (0, 2, 0, 2)$ — pure cosine wave at frequency bin $k=1$ (and conjugate bin $k=3$) with zero DC component!' },
    ],
    keyTakeaway: 'A cosine sampled at 4 points per period $(1, 0, -1, 0)$ concentrates 100% of its spectral energy in bins $k=1$ and $k=N-1=3$.',
    courseworkRef: 'coursework/5-numerical-and-scientific-computing/scientific-computing-and-hpc/problems/02_fft_and_spectral.py',
  },
  {
    id: 'bh-5-mc-se-scaling',
    topicId: 'bh-monte-carlo',
    level: 5,
    title: 'Monte Carlo Sample Scaling & Metropolis Acceptance',
    difficulty: 'warmup',
    estimatedMinutes: 6,
    statement:
      'A Monte Carlo estimator achieves standard error $\\text{SE} = 0.04$ using $N = 1000$ independent samples.\n\nHow many total independent samples $N_{\\text{new}}$ are needed to reduce the standard error by a factor of **$10$** (down to $0.004$)?',
    answer: {
      kind: 'number',
      value: 100000,
      display: '100,000 (10^5)',
    },
    hints: [
      { title: 'Recall Monte Carlo error scaling', body: '$\\text{SE} = \\frac{\\sigma}{\\sqrt{N}} \\propto N^{-1/2}$.' },
      { title: 'Invert the square-root relationship', body: 'Cutting error by a factor of $10$ requires $10^2 = 100\\times$ as many samples.' },
    ],
    solutionSteps: [
      { label: 'Square-root law', content: '$\\frac{\\text{SE}_{\\text{new}}}{\\text{SE}} = \\sqrt{\\frac{N}{N_{\\text{new}}}} = \\frac{1}{10} \\implies N_{\\text{new}} = 100 N = 100\\,000$.' },
    ],
    keyTakeaway: 'Monte Carlo converges at $O(N^{-1/2})$ regardless of dimension $d$ — slow in 1D, but immune to the curse of dimensionality in high dimensions.',
    courseworkRef: 'coursework/5-numerical-and-scientific-computing/monte-carlo-methods/problems/01_basic_monte_carlo.py',
  },

  // =========================================================================
  // LEVEL 6: Machine Learning & Data Science
  // =========================================================================
  {
    id: 'bh-6-ml-pca-eig',
    topicId: 'bh-stat-learning',
    level: 6,
    title: 'Principal Component Variance Explained (2D Covariance)',
    difficulty: 'standard',
    estimatedMinutes: 8,
    statement:
      'A centered 2D dataset has sample covariance matrix:\n\n$$\\Sigma = \\begin{pmatrix} 5 & 3 \\\\ 3 & 5 \\end{pmatrix}$$\n\nFind the **fraction of total variance** captured by the first principal component (PC1). (Enter as a fraction or decimal.)',
    answer: {
      kind: 'number',
      value: 0.8,
      display: '4/5 (0.80)',
      placeholder: 'e.g. 4/5',
    },
    hints: [
      { title: 'Find eigenvalues using trace and determinant (or symmetry!)', body: '$\\operatorname{tr}(\\Sigma) = \\lambda_1 + \\lambda_2 = 10$ and $\\det(\\Sigma) = \\lambda_1 \\lambda_2 = 25 - 9 = 16$.' },
      { title: 'Read off the eigenvalues', body: 'Two numbers summing to $10$ with product $16$: $\\lambda_1 = 8$, $\\lambda_2 = 2$ (eigenvectors $(1,1)$ and $(1,-1)$).' },
      { title: 'Compute PC1 variance share', body: '$\\frac{\\lambda_1}{\\lambda_1 + \\lambda_2} = \\frac{8}{10} = 0.80$.' },
    ],
    solutionSteps: [
      { label: 'Eigenvalues', content: 'By symmetry of $\\Sigma$, $(1,1)^\\top$ has eigenvalue $5+3=8$ and $(1,-1)^\\top$ has eigenvalue $5-3=2$.' },
      { label: 'Explained variance ratio', content: '$\\frac{\\lambda_1}{\\operatorname{tr}(\\Sigma)} = \\frac{8}{8+2} = \\frac{4}{5} = 80\\%$.' },
    ],
    keyTakeaway: 'For any $2 \\times 2$ symmetric matrix $\\begin{pmatrix} a & b \\\\ b & a \\end{pmatrix}$, the eigenvectors are always $(1,1)$ and $(1,-1)$ with eigenvalues $a \\pm b$.',
    courseworkRef: 'coursework/6-machine-learning-and-data-science/statistical-learning/problems/02_dimensionality_reduction.py',
  },
  {
    id: 'bh-6-nn-backprop',
    topicId: 'bh-neural-nets',
    level: 6,
    title: 'Reverse-Mode Backpropagation by Hand',
    difficulty: 'standard',
    estimatedMinutes: 8,
    statement:
      'Consider the scalar computation graph:\n\n$$u = w x + b, \\qquad a = u^2, \\qquad L = \\frac{1}{2}(a - y)^2$$\n\nAt $x = 2$, $w = 1$, $b = 1$, and target $y = 5$, compute the exact parameter gradient vector `(\\partial L / \\partial w,\\; \\partial L / \\partial b)` by running one forward pass and one backward pass.',
    answer: {
      kind: 'vector',
      values: [48, 24],
      display: '(48, 24)',
      placeholder: 'e.g. (48, 24)',
    },
    hints: [
      { title: 'Forward pass', body: '$u = 1(2) + 1 = 3$; $a = 3^2 = 9$; $L = \\frac{1}{2}(9 - 5)^2 = 8$.' },
      { title: 'Backward pass to $u$', body: '$\\frac{\\partial L}{\\partial a} = a - y = 9 - 5 = 4$. Then $\\frac{\\partial L}{\\partial u} = \\frac{\\partial L}{\\partial a}\\cdot 2u = 4 \\times 6 = 24$.' },
      { title: 'Propagate to $w$ and $b$', body: '$\\frac{\\partial L}{\\partial w} = 24 \\cdot x = 48$, and $\\frac{\\partial L}{\\partial b} = 24 \\cdot 1 = 24$.' },
    ],
    solutionSteps: [
      { label: 'Forward values', content: '$u = 3$, $a = 9$, $L = 8$.' },
      { label: 'Adjoints (chain rule)', content: '$\\bar{a} = 9 - 5 = 4$; $\\bar{u} = 4 \\cdot (2\\cdot 3) = 24$; $\\bar{w} = 24 \\cdot 2 = 48$; $\\bar{b} = 24$.' },
    ],
    keyTakeaway: 'Reverse-mode automatic differentiation computes gradients w.r.t. ALL parameters in a single backward sweep by caching forward activations.',
    courseworkRef: 'coursework/6-machine-learning-and-data-science/neural-networks/problems/02_automatic_differentiation.py',
  },
  {
    id: 'bh-6-bayes-elbo',
    topicId: 'bh-bayesian-ml',
    level: 6,
    title: 'Derive the Evidence Lower Bound (ELBO) via Jensen’s Inequality',
    difficulty: 'stretch',
    estimatedMinutes: 10,
    statement:
      'For latent variables $z$, observed data $x$, and any variational distribution $q(z)$ with positive support, prove by hand that:\n\n$$\\log p(x) \\ge \\mathbb{E}_{q(z)}\\!\\left[\\log \\frac{p(x, z)}{q(z)}\\right] = \\mathbb{E}_{q(z)}[\\log p(x \\mid z)] - D_{\\mathrm{KL}}(q(z) \\parallel p(z))$$\n\nand identify the exact gap $\\log p(x) - \\text{ELBO}(q)$.',
    answer: {
      kind: 'self-grade',
      display: 'Insert q(z)/q(z) inside log integral, apply Jensen to concave log, and show gap equals KL(q(z) || p(z|x)) >= 0.',
      rubric: [
        'Wrote $\\log p(x) = \\log \\int p(x, z)\\,dz = \\log \\int q(z) \\frac{p(x, z)}{q(z)}\\,dz = \\log \\mathbb{E}_q[p(x,z)/q(z)]$.',
        'Applied Jensen’s inequality to the concave function $\\log$ to move it inside the expectation.',
        'Factored $p(x, z) = p(x \\mid z)p(z)$ to split the ELBO into expected log-likelihood minus $D_{\\mathrm{KL}}(q \\parallel p(z))$.',
        'Verified that $\\log p(x) - \\text{ELBO}(q) = D_{\\mathrm{KL}}(q(z) \\parallel p(z \\mid x)) \\ge 0$.',
      ],
    },
    hints: [
      { title: 'Multiply and divide by $q(z)$ inside the marginalization integral', body: '$p(x) = \\int p(x, z)\\,dz = \\int q(z)\\frac{p(x, z)}{q(z)}\\,dz = \\mathbb{E}_{q(z)}\\!\\left[\\frac{p(x, z)}{q(z)}\\right]$.' },
      { title: 'Apply Jensen’s inequality', body: 'Since $\\log(\\cdot)$ is concave, $\\log \\mathbb{E}[Y] \\ge \\mathbb{E}[\\log Y]$.' },
      { title: 'Compute the exact gap', body: 'Rewrite $p(x, z) = p(z \\mid x)p(x)$ inside $\\mathbb{E}_q[\\log(p(x,z)/q(z))]$ to pull out $\\log p(x)$ and $-D_{\\mathrm{KL}}(q(z) \\parallel p(z \\mid x))$.' },
    ],
    solutionSteps: [
      { label: 'Jensen lower bound', content: '$\\log p(x) = \\log \\mathbb{E}_q\\!\\left[\\frac{p(x,z)}{q(z)}\\right] \\ge \\mathbb{E}_q\\!\\left[\\log \\frac{p(x,z)}{q(z)}\\right] = \\text{ELBO}(q)$.' },
      { label: 'Likelihood–prior decomposition', content: '$\\text{ELBO}(q) = \\mathbb{E}_q[\\log p(x\\mid z)] + \\mathbb{E}_q\\!\\left[\\log \\frac{p(z)}{q(z)}\\right] = \\mathbb{E}_q[\\log p(x\\mid z)] - D_{\\mathrm{KL}}(q(z) \\parallel p(z))$.' },
      { label: 'Exact gap identity', content: 'Using $p(x,z) = p(z\\mid x)p(x)$ gives $\\text{ELBO}(q) = \\log p(x) - D_{\\mathrm{KL}}(q(z) \\parallel p(z \\mid x))$, so maximizing ELBO minimizes KL to the true posterior!' },
    ],
    keyTakeaway: 'Variational inference converts intractable posterior integration into optimization because $\\log p(x) = \\text{ELBO}(q) + D_{\\mathrm{KL}}(q \\parallel p(\\cdot \\mid x))$.',
    courseworkRef: 'coursework/6-machine-learning-and-data-science/bayesian-methods/problems/02_variational_inference.py',
  },

  // =========================================================================
  // LEVEL 7: Advanced Simulation & Data-Integrated Methods
  // =========================================================================
  {
    id: 'bh-7-uq-sobol',
    topicId: 'bh-uq',
    level: 7,
    title: 'First-Order Sobol Sensitivity Index by Hand',
    difficulty: 'standard',
    estimatedMinutes: 8,
    statement:
      'Let $X_1, X_2 \\sim \\mathcal{N}(0, 1)$ be independent standard normal inputs to the model:\n\n$$Y = 3X_1 + 4X_2 + X_1 X_2$$\n\nCompute the exact **first-order Sobol sensitivity index** $S_1 = \\dfrac{\\operatorname{Var}(\\mathbb{E}[Y \\mid X_1])}{\\operatorname{Var}(Y)}$ for input $X_1$.',
    answer: {
      kind: 'number',
      value: 9 / 26,
      tolerance: 1e-4,
      display: '9/26 (≈ 0.346)',
      placeholder: 'e.g. 9/26',
    },
    hints: [
      { title: 'Compute the conditional expectation $\\mathbb{E}[Y \\mid X_1]$', body: 'Since $\\mathbb{E}[X_2] = 0$ and $X_1 \\perp X_2$, $\\mathbb{E}[Y \\mid X_1] = 3X_1 + 0 + X_1(0) = 3X_1$, which has variance $9$.' },
      { title: 'Compute total variance $\\operatorname{Var}(Y)$', body: 'The three terms $3X_1$, $4X_2$, and $X_1 X_2$ are pairwise uncorrelated (check expectations of cross products!).' },
      { title: 'Sum the component variances', body: '$\\operatorname{Var}(3X_1) = 9$, $\\operatorname{Var}(4X_2) = 16$, and $\\operatorname{Var}(X_1 X_2) = \\mathbb{E}[X_1^2]\\mathbb{E}[X_2^2] - 0 = 1 \\implies \\operatorname{Var}(Y) = 26$.' },
    ],
    solutionSteps: [
      { label: 'Main effect of $X_1$', content: '$\\mathbb{E}[Y \\mid X_1] = 3X_1 \\implies V_1 = \\operatorname{Var}(3X_1) = 9$.' },
      { label: 'Total variance', content: 'Because $X_1, X_2, X_1 X_2$ are orthogonal in $L^2$, $\\operatorname{Var}(Y) = 9 + 16 + 1 = 26$.' },
      { label: 'Sobol index', content: '$S_1 = \\frac{9}{26} \\approx 0.346$ (while $S_2 = \\frac{16}{26}$ and interaction $S_{12} = \\frac{1}{26}$).' },
    ],
    keyTakeaway: 'ANOVA / Sobol decomposition orthogonally partitions output variance into main effects plus interaction terms summing to $1$.',
    courseworkRef: 'coursework/7-advanced-simulation-and-data-integrated-methods/uncertainty-quantification/problems/02_sensitivity_analysis.py',
  },
  {
    id: 'bh-7-inv-tikhonov',
    topicId: 'bh-inverse-problems',
    level: 7,
    title: 'Tikhonov Regularization Filter Factor',
    difficulty: 'standard',
    estimatedMinutes: 7,
    statement:
      'Consider minimizing the Tikhonov-regularized inverse problem for a scalar observation with singular value $\\sigma = 0.1$, noisy measurement $y = 0.2$, and regularization parameter $\\lambda = 0.1$:\n\n$$\\min_{x \\in \\mathbb{R}}\\; (\\sigma x - y)^2 + \\lambda^2 x^2$$\n\nFind the regularized estimate $x_\\lambda$ by hand (and notice how it compares to the unregularized $y/\\sigma = 2$!).',
    answer: {
      kind: 'number',
      value: 1,
      display: '1',
    },
    hints: [
      { title: 'Differentiate the quadratic objective w.r.t. $x$', body: '$2\\sigma(\\sigma x - y) + 2\\lambda^2 x = 0 \\implies (\\sigma^2 + \\lambda^2)x = \\sigma y$.' },
      { title: 'Identify the filter factor $\\frac{\\sigma^2}{\\sigma^2 + \\lambda^2}$', body: '$x_\\lambda = \\frac{\\sigma}{\\sigma^2 + \\lambda^2} y = \\frac{\\sigma^2}{\\sigma^2 + \\lambda^2}\\left(\\frac{y}{\\sigma}\\right)$.' },
      { title: 'Plug in $\\sigma = 0.1, \\lambda = 0.1, y = 0.2$', body: '$x_\\lambda = \\frac{0.01}{0.01 + 0.01} \\times 2 = \\frac{1}{2} \\times 2 = 1$.' },
    ],
    solutionSteps: [
      { label: 'Normal equation', content: '$(\\sigma^2 + \\lambda^2)x_\\lambda = \\sigma y \\implies x_\\lambda = \\frac{0.1 \\times 0.2}{0.01 + 0.01} = 1$.' },
      { label: 'Spectral filtering intuition', content: 'Small singular values ($\\sigma \\ll \\lambda$) get damped by $\\sigma^2/(\\sigma^2 + \\lambda^2) \\to 0$, preventing noise amplification.' },
    ],
    keyTakeaway: 'Tikhonov regularization leaves large singular modes nearly untouched while aggressively damping tiny singular modes where noise explodes.',
    courseworkRef: 'coursework/7-advanced-simulation-and-data-integrated-methods/inverse-problems/problems/01_parameter_estimation.py',
  },
  {
    id: 'bh-7-di-pinn-residual',
    topicId: 'bh-data-integrated',
    level: 7,
    title: 'Physics-Informed PDE Residual Loss',
    difficulty: 'warmup',
    estimatedMinutes: 7,
    statement:
      'A simple surrogate model $u_\\theta(x) = \\theta x(1 - x)$ is proposed for the 1D Poisson problem $-u\'\'(x) = 6$ on $x \\in [0, 1]$ with boundary conditions $u(0) = u(1) = 0$.\n\nNotice $u_\\theta$ satisfies the boundary conditions automatically for any $\\theta$. Find the value of $\\theta$ that drives the **PDE residual** $r(x; \\theta) = -u_\\theta\'\'(x) - 6$ to identically zero.',
    answer: {
      kind: 'number',
      value: 3,
      display: '3',
    },
    hints: [
      { title: 'Differentiate $u_\\theta(x) = \\theta(x - x^2)$ twice', body: '$u_\\theta\'(x) = \\theta(1 - 2x)$, and $u_\\theta\'\'(x) = -2\\theta$.' },
      { title: 'Substitute into the PDE residual', body: '$r(x; \\theta) = -(-2\\theta) - 6 = 2\\theta - 6$.' },
      { title: 'Minimize $r^2$', body: 'Setting $2\\theta - 6 = 0$ gives $\\theta = 3$, yielding the exact solution $u(x) = 3x(1-x)$!' },
    ],
    solutionSteps: [
      { label: 'Second derivative', content: '$u_\\theta\'\'(x) = -2\\theta \\implies r(x; \\theta) = 2\\theta - 6$.' },
      { label: 'Zero residual', content: '$2\\theta - 6 = 0 \\implies \\theta = 3$.' },
    ],
    keyTakeaway: 'Physics-informed models embed differential equations directly into the loss functional, turning PDE solving into residual minimization.',
    courseworkRef: 'coursework/7-advanced-simulation-and-data-integrated-methods/data-integrated-methods/problems/01_physics_informed_nn.py',
  },

  // =========================================================================
  // LEVEL 8: Applied Domains
  // =========================================================================
  {
    id: 'bh-8-fluid-poiseuille',
    topicId: 'bh-fluid-dynamics',
    level: 8,
    title: 'Planar Poiseuille Flow Velocity Profile',
    difficulty: 'standard',
    estimatedMinutes: 9,
    statement:
      'Steady, incompressible laminar flow between two stationary parallel plates at $y = -h$ and $y = +h$ satisfies the reduced Navier–Stokes momentum equation:\n\n$$\\mu \\frac{d^2 u}{dy^2} = \\frac{dp}{dx} = -G, \\qquad u(-h) = u(h) = 0$$\n\nwhere $G > 0$ is the constant driving pressure gradient magnitude. Enter the dimensionless ratio $\\dfrac{u_{\\max}}{u_{\\text{avg}}}$ between the centerline peak speed and the cross-channel average speed.',
    answer: {
      kind: 'number',
      value: 1.5,
      display: '3/2 (1.5)',
      placeholder: 'e.g. 3/2',
    },
    hints: [
      { title: 'Integrate twice and apply no-slip BCs $u(\\pm h) = 0$', body: '$u(y) = \\frac{G}{2\\mu}(h^2 - y^2)$ — a parabolic profile peaking at $y = 0$.' },
      { title: 'Compute $u_{\\max}$ and $u_{\\text{avg}}$', body: '$u_{\\max} = \\frac{G h^2}{2\\mu}$, while $u_{\\text{avg}} = \\frac{1}{2h}\\int_{-h}^h \\frac{G}{2\\mu}(h^2 - y^2)\\,dy$.' },
      { title: 'Evaluate the integral of $1 - (y/h)^2$', body: 'Average value of $1 - s^2$ on $[-1, 1]$ is $1 - \\frac{1}{3} = \\frac{2}{3}$, so $u_{\\max}/u_{\\text{avg}} = \\frac{3}{2}$.' },
    ],
    solutionSteps: [
      { label: 'Exact parabolic profile', content: '$u(y) = \\frac{G}{2\\mu}(h^2 - y^2) = u_{\\max}\\left(1 - \\frac{y^2}{h^2}\\right)$.' },
      { label: 'Channel average', content: '$u_{\\text{avg}} = u_{\\max}\\cdot\\frac{1}{2}\\int_{-1}^1 (1 - s^2)\\,ds = \\frac{2}{3} u_{\\max} \\implies \\frac{u_{\\max}}{u_{\\text{avg}}} = \\frac{3}{2}$.' },
    ],
    keyTakeaway: 'Exact 1D reductions of Navier–Stokes provide indispensable analytical benchmarks for validating 2D/3D CFD solvers.',
    courseworkRef: 'coursework/8-applied-domains/fluid-dynamics/problems/01_navier_stokes_cavity.py',
  },
  {
    id: 'bh-8-bio-lv-eq',
    topicId: 'bh-comp-biology',
    level: 8,
    title: 'Lotka–Volterra Coexistence Equilibrium',
    difficulty: 'warmup',
    estimatedMinutes: 6,
    statement:
      'Consider the predator–prey Lotka–Volterra system:\n\n$$\\frac{dx}{dt} = 1.2 x - 0.3 x y, \\qquad \\frac{dy}{dt} = 0.1 x y - 0.5 y$$\n\nFind the non-trivial coexistence equilibrium $(x^*, y^*)$ where both prey $x > 0$ and predator $y > 0$ remain constant.',
    answer: {
      kind: 'vector',
      values: [5, 4],
      display: '(5, 4)',
      placeholder: 'e.g. (5, 4)',
    },
    hints: [
      { title: 'Factor out $x$ and $y$ from each rate equation', body: '$x(1.2 - 0.3y) = 0$ and $y(0.1x - 0.5) = 0$.' },
      { title: 'Solve each factor for positive $x, y$', body: '$1.2 - 0.3y^* = 0 \\implies y^* = 4$; $0.1x^* - 0.5 = 0 \\implies x^* = 5$.' },
    ],
    solutionSteps: [
      { label: 'Zero growth rates', content: 'For $x^*, y^* > 0$: $y^* = 1.2 / 0.3 = 4$ and $x^* = 0.5 / 0.1 = 5$.' },
      { label: 'Stability note', content: 'Notice the surprising cross-coupling: increasing prey growth rate raises the equilibrium *predator* population $y^*$, not prey $x^*$!' },
    ],
    keyTakeaway: 'In predator–prey feedback loops, equilibrium prey density is controlled entirely by predator parameters, and vice versa.',
    courseworkRef: 'coursework/8-applied-domains/computational-biology/problems/01_population_dynamics.py',
  },
  {
    id: 'bh-8-energy-dispatch',
    topicId: 'bh-energy-systems',
    level: 8,
    title: 'Economic Dispatch via Equal Marginal Cost',
    difficulty: 'standard',
    estimatedMinutes: 8,
    statement:
      'Two generators supply a total electrical load of $P_1 + P_2 = 100\\text{ MW}$ with quadratic fuel costs:\n\n$$C_1(P_1) = 10 P_1 + 0.05 P_1^2, \\qquad C_2(P_2) = 14 P_2 + 0.10 P_2^2$$\n\nMinimize total generation cost $C_1(P_1) + C_2(P_2)$ subject to $P_1 + P_2 = 100$ and enter the optimal dispatch `(P_1, P_2)` in MW.',
    answer: {
      kind: 'vector',
      values: [80, 20],
      display: '(80, 20)',
      placeholder: 'e.g. (80, 20)',
    },
    hints: [
      { title: 'Set marginal costs equal ($\\frac{dC_1}{dP_1} = \\frac{dC_2}{dP_2} = \\lambda$)', body: '$C_1\'(P_1) = 10 + 0.10 P_1$ and $C_2\'(P_2) = 14 + 0.20 P_2$.' },
      { title: 'Solve together with $P_1 + P_2 = 100$', body: '$10 + 0.10(100 - P_2) = 14 + 0.20 P_2 \\implies 20 - 0.10 P_2 = 14 + 0.20 P_2$.' },
      { title: 'Finish for $P_2$ and $P_1$', body: '$0.30 P_2 = 6 \\implies P_2 = 20\\text{ MW}$, $P_1 = 80\\text{ MW}$ (system marginal price $\\lambda = \\$18/\\text{MWh}$).' },
    ],
    solutionSteps: [
      { label: 'Lagrange condition (equal incremental cost)', content: '$10 + 0.1P_1 = 14 + 0.2P_2 = \\lambda$.' },
      { label: 'Enforce load balance', content: 'Substituting $P_1 = 100 - P_2$ gives $20 - 0.1P_2 = 14 + 0.2P_2 \\implies 0.3P_2 = 6 \\implies P_2 = 20, P_1 = 80$.' },
    ],
    keyTakeaway: 'The Lagrange multiplier $\\lambda = \\$18/\\text{MWh}$ is literally the locational marginal electricity price — the exact cost of serving one extra megawatt.',
    courseworkRef: 'coursework/8-applied-domains/energy-systems/problems/02_renewable_optimization.py',
  },
];
