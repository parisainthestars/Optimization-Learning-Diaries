# Distributed Optimization and Learning (DOL)


This repository contains my coursework in **distributed optimization and learning**, covering convex analysis, numerical optimization, federated learning, and information-theoretic generalization bounds.

---

## [Homework 1 ](./HW%231/)

- **Convex Analysis and Numerical Optimization**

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

## [Homework 2](./HW%232/)

- **Privacy-Preserving Federated Learning and Information-Theoretic Generalization Bounds**


**Theoretical Research Assignment** · [Presentation](./HW%232/Federated_privacy_presentation.pdf)

I reviewed research on **differentially private federated learning** and its connection to information-theoretic generalization bounds. My theoretical analysis covered:

- **Differential Privacy** — Gaussian mechanisms, privacy amplification through subsampling, and divergence contraction across training rounds.
- **Generalization Bounds** — Mutual information, algorithmic stability, and bounds on the expected generalization gap.
- **Communication Constraints** — The effects of limited communication budgets, model compression, and local privacy guarantees on distributed learning.
### Main References

- Shahab Asoodeh and Flavio P. Calmon, *Differentially Private Federated Learning: An Information-Theoretic Perspective*.
- Leighton P. Barnes, Alex Dytso, and H. Vincent Poor, *Improved Information Theoretic Generalization Bounds for Distributed and Federated Learning*.
- Qinbin Li et al., *A Survey on Federated Learning Systems: Vision, Hype and Reality for Data Privacy and Protection*.
