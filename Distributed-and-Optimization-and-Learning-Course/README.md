# Distributed Optimization and Learning (DOL)


This repository contains my coursework in **distributed optimization and learning**, covering convex analysis, numerical optimization, federated learning, and information-theoretic generalization bounds.

---

## [Homework 1 — Convex Analysis and Numerical Optimization](./HW%231/)

### Theoretical Analysis (Q1–Q6)

- **Convexity and Concavity** — Examined the curvature of different functions using first- and second-order optimality criteria.
- **Lagrangian Duality** — Derived the dual formulation of an $\ell_1$-norm projection problem and investigated Slater’s condition and strong duality.
- **Karush–Kuhn–Tucker Conditions** — Characterized candidate solutions to constrained non-convex quadratic problems and examined their global optimality.
- **Exact Line Search** — Derived analytical expressions for optimal step sizes along given descent directions.

### Numerical Experiments (Q7–Q8)

**Projected Subgradient Method**

I implemented the projected subgradient method to minimize a piecewise-linear objective over a constrained feasible set. I compared four constant and diminishing step-size strategies and examined their effects on convergence and the optimality gap.

**Steepest Descent and Newton’s Method**

I implemented steepest descent, Newton’s method, and a hybrid method with backtracking line search. I compared their convergence rates and numerical stability across strongly convex and non-convex objectives, including the Rosenbrock function.

**Tools** — Python, NumPy, Matplotlib, and CVXPY for numerical verification.

---

## [Homework 2 — Privacy-Preserving Federated Learning and Information-Theoretic Generalization Bounds](./HW%232/)

**Theoretical Research Assignment** · [Presentation](./HW%232/Federated_privacy_presentation.pdf)

For this assignment, I studied how much information a federated learning model can reveal about individual training samples and how limiting this information affects its ability to generalize to unseen data.

I reviewed research on differentially private federated learning and worked through the mathematical arguments connecting privacy guarantees, algorithmic stability, and generalization error.

### Differential Privacy and Noisy Optimization

- Modeled projected gradient updates with additive Gaussian noise as a sequence of **Markov kernels**.
- Studied $(\varepsilon,\delta)$-differential privacy through **$f$-divergences** and the hockey-stick divergence $E_\varepsilon$.
- Examined how contraction coefficients characterize the reduction of privacy leakage across successive training rounds.
- Investigated the effects of subsampling, noise variance, projection radius, and gradient sensitivity on the final privacy bound.

### Information-Theoretic Generalization Bounds

I studied the generalization gap as the difference between population risk and empirical risk,

$$
\Delta_A(S) = L_{\mathcal{D}}(A(S)) - L_S(A(S)).
$$

Under an $R$-sub-Gaussian loss assumption, I examined how the expected generalization gap can be bounded using the mutual information between the learned model $W$ and individual training samples $Z_i$.

$$
\left|\mathbb{E}[\Delta_A(S)]\right|
\leq
\frac{1}{n}\sum_{i=1}^{n}
\sqrt{2R^2 I(W;Z_i)}.
$$

This bound helped me understand how the statistical dependence between a trained model and its training data influences generalization.

### Distributed Learning and Communication Constraints

I extended my study to distributed settings with $K$ participating clients and examined how local privacy guarantees and communication budgets affect generalization bounds.

For a client restricted to transmitting $B$ bits, the mutual information between its transmitted output $W_k$ and local dataset $S_k$ satisfies

$$
I(W_k;S_k) \leq H(W_k) \leq B\log 2.
$$

I investigated how this information constraint connects model compression, quantization, and differential privacy to statistical learning theory. I also examined the limitations of these bounds under non-IID client data, non-convex objectives, and worst-case sensitivity assumptions.

### Main References

- Shahab Asoodeh and Flavio P. Calmon, *Differentially Private Federated Learning: An Information-Theoretic Perspective*.
- Leighton P. Barnes, Alex Dytso, and H. Vincent Poor, *Improved Information Theoretic Generalization Bounds for Distributed and Federated Learning*.
- Qinbin Li et al., *A Survey on Federated Learning Systems: Vision, Hype and Reality for Data Privacy and Protection*.
