# Riemannian Optimization

**EPFL · MATH-512 · Spring 2023 lecture series**

I audited **Riemannian Optimization** online through EPFL’s recorded lectures. I annotated the slides and worked through the weekly exercises by hand. I learned how to formulate constrained optimization problems on smooth manifolds and how the geometry of the feasible set affects each update.

## My coursework

- [**Annotated slides**](./Annotated-Slides/) — My notes on the lecture slides, organized by week.
- [**Handwritten solutions**](./Homework-Solutions/) — My solutions and derivations for the weekly exercises.

## Instructor and course materials

- **Instructor** — [Prof. Nicolas Boumal](https://www.nicolasboumal.net/), Associate Professor of Mathematics and head of the Chair of Continuous Optimization at EPFL.
- **Textbook** — Nicolas Boumal, [*An Introduction to Optimization on Smooth Manifolds*](https://doi.org/10.1017/9781009166164), Cambridge University Press, 2023. [Author’s pre-publication PDF](https://www.nicolasboumal.net/book/IntroOptimManifolds_Boumal_2023.pdf)
- **Lectures** — [Recordings, original slides, and exercise sets](https://www.nicolasboumal.net/book/#lectures). Nicolas Boumal prepared the exercises and official solutions with Christopher Criscitiello and Timon Miehling.

## What I learned each week

Each heading links to the original exercise set for that week.

### [Week 1 — Optimization on manifolds](https://www.nicolasboumal.net/book/?list=sphererayleigh02,MaxTraceStiefel06#exercises)

I learned to express constraints through the choice of a manifold. I studied how the **unit sphere** represents a norm constraint and how the **Stiefel manifold** represents matrices with orthonormal columns.

### [Week 2 — Embedded submanifolds and tangent spaces](https://www.nicolasboumal.net/book/?list=smallstiefel01,rankrmatrices01,productmanifold01,cross01,DiffMatInv01#exercises)

I learned to identify embedded submanifolds using defining functions and local changes of coordinates. For a regular level set of $h$, I derived the **tangent space** as the kernel of the differential, $T_x\mathcal{M}=\ker Dh(x)$.

### [Week 3 — Differentials and retractions](https://www.nicolasboumal.net/book/?list=smoothdiff01,EmbedManif01,spherester03,QRstiefel02,Polarstiefel03,ExpSOn01#exercises)

I studied how the **differential** of a smooth map acts on tangent vectors. I learned how a **retraction** turns a tangent step into a point on the manifold while preserving the initial direction of motion.

### [Week 4 — Riemannian metrics and gradients](https://www.nicolasboumal.net/book/?list=FrechMeanSphere04,ProdSphere05,ProdMet01,DistortedRd01#exercises)

I learned how the choice of metric determines the **Riemannian gradient**. For an embedded manifold with the induced Euclidean metric, I computed it by projecting the gradient of a smooth extension onto the tangent space.

### [Week 5 — Gradient descent and convergence](https://www.nicolasboumal.net/book/?list=RGDprodsphere06,RGDstiefel04,PLcond01#exercises)

I used a first-order Taylor expansion to derive the stationarity condition. I then studied **Riemannian gradient descent** and how backtracking line search chooses a step size that gives sufficient decrease.

$$
x_{k+1}=R_{x_k}\!\left(-\alpha_k\,\operatorname{grad} f(x_k)\right)
$$

Here $\alpha_k$ is the step size, and $R_{x_k}$ maps the step back onto the manifold.

### [Week 6 — Riemannian connections](https://www.nicolasboumal.net/book/?list=RiemannConnSphere07,Liebrack01#exercises)

Tangent spaces change as we move along a manifold. I learned how a **connection** lets us differentiate vector fields and why metric compatibility and zero torsion uniquely determine the **Levi-Civita connection**.

### [Week 7 — Hessians and geodesics](https://www.nicolasboumal.net/book/?list=RiemHessStiefel05,SecOrdSphere08,GeodSphere09#exercises)

I derived the **Riemannian Hessian** by taking the covariant derivative of the gradient. I also studied how geodesics and second-order retractions simplify the second-order Taylor expansion along a curve.

### [Week 8 — Newton’s method and conjugate gradients](https://www.nicolasboumal.net/book/?list=newton01#exercises)

I studied second-order optimality conditions and derived the **Newton equation** in the tangent space. For a positive-definite Hessian, I learned to solve this system with **conjugate gradients**. The method only needs Hessian–vector products.

### [Week 9 — Riemannian trust regions](https://www.nicolasboumal.net/book/?list=ImplementingRTR01,Rank2BMappMC01,CauchyStep01#exercises)

I learned to build a local quadratic model and compare its predicted decrease with the actual decrease in the objective. I studied how the **truncated conjugate gradient method** handles negative curvature and steps that reach the trust-region boundary.

### [Week 10 — Momentum and vector transport](https://www.nicolasboumal.net/book/?list=ParalellTrans01,ParallelTransSphere10,TransSOd02#exercises)

I learned why momentum and **nonlinear conjugate gradient** methods need to move search directions between tangent spaces. I studied how **parallel transport** preserves inner products along a curve.

### [Week 11 — Geodesic convexity](https://www.nicolasboumal.net/book/?list=PropgConv01,MinGeoNE01,IntgConv02,FrechMeanSphere11,RobCovEst01#exercises)

I studied convexity along geodesics and the conditions under which every local minimum is global. I also learned how the **Polyak–Łojasiewicz inequality**, together with sufficient decrease, gives a linear convergence rate for the objective gap.

### [Week 12 — General smooth manifolds](https://www.nicolasboumal.net/book/?list=SphereSmoothMan12,SmoothFunSphere13,TangVectSphere14,TopoSphere15#exercises)

I learned how **charts and atlases** define a smooth structure without an ambient Euclidean space. I then worked through the definition of tangent vectors as equivalence classes of curves.
