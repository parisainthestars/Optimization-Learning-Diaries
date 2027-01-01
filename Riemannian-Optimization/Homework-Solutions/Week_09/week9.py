# Week 9 - Riemannian trust regions with a Cauchy step or tCG
# a problem P has P.f(x), P.grad(x), P.hess(x, u), P.retr(x, u);  metric <u, v> = sum(u*v)
import numpy as np
from types import SimpleNamespace

eps = np.finfo(float).eps
ip = lambda u, v: float(np.sum(u*v))
nm = lambda u: np.sqrt(ip(u, u))

def cauchy(g, H, D):
    Hg = H(g); c = ip(g, Hg)
    t = 1/max(nm(g)/D, c/ip(g, g))      # one formula, no cases
    return -t*g, -t*Hg, 1

def tcg(g, H, D, kmax=1000):
    v = 0*g; Hv = 0*g; r = -g; p = r; rr = ip(r, r); r0 = np.sqrt(rr)
    for k in range(1, kmax + 1):
        q = H(p); c = ip(p, q); a = rr/c if c > 0 else np.inf
        if c <= 0 or nm(v + a*p) >= D:
            vp, pp = ip(v, p), ip(p, p)
            t = (-vp + np.sqrt(vp**2 + pp*(D**2 - ip(v, v))))/pp
            return v + t*p, Hv + t*q, k
        v = v + a*p; Hv = Hv + a*q; r = r - a*q
        s = ip(r, r)
        if np.sqrt(s) <= r0*min(r0, 0.1): break
        p = r + (s/rr)*p; rr = s
    return v, Hv, k

def rtr(P, x, solver, Dmax, tol=1e-6, kmax=20000, rhomin=0.1):
    D = Dmax/8; f = P.f(x); log = []; calls = 0
    for k in range(kmax + 1):
        g = P.grad(x); log.append((nm(g), f, D, calls))
        if nm(g) <= tol: break
        s, Hs, j = solver(g, lambda u: P.hess(x, u), D); calls += j
        dm = -ip(g, s) - ip(s, Hs)/2     # m(0) - m(s)
        y = P.retr(x, s); fy = P.f(y)
        e = 1e3*eps*max(1, abs(f))
        rho = (f - fy + e)/(dm + e)      # safe when both are at rounding level
        if rho < 1/4: D = D/4
        elif rho > 3/4 and nm(s) > 0.999*D: D = min(2*D, Dmax)
        if rho > rhomin: x, f = y, fy
    return x, np.array(log)

def rayleigh(A):                         # f(x) = x'Ax on the sphere
    pr = lambda x, z: z - (x @ z)*x
    return SimpleNamespace(f=lambda x: x @ A @ x, grad=lambda x: 2*pr(x, A @ x),
                hess=lambda x, u: 2*(pr(x, A @ u) - (x @ A @ x)*u),
                retr=lambda x, u: (x + u)/np.linalg.norm(x + u))

def maxcut(C):                           # f(Y) = tr(CYY'), rows of Y have unit norm
    row = lambda A, B: np.sum(A*B, axis=1, keepdims=True)
    pr = lambda Y, Z: Z - row(Y, Z)*Y
    return SimpleNamespace(f=lambda Y: ip(Y, C @ Y), grad=lambda Y: 2*pr(Y, C @ Y),
                hess=lambda Y, V: 2*pr(Y, C @ V - row(C @ Y, Y)*V),
                retr=lambda Y, V: (Y + V)/np.linalg.norm(Y + V, axis=1, keepdims=True))

def rand_sym(n, rng):
    C = rng.standard_normal((n, n)); return (C + C.T)/2

def rand_rows(n, p, rng):
    Y = rng.standard_normal((n, p)); return Y/np.linalg.norm(Y, axis=1, keepdims=True)

if __name__ == "__main__":
    rng = np.random.default_rng(1)
    d = 10; A = rand_sym(d, rng); x0 = rng.standard_normal(d); x0 /= nm(x0)
    print("Rayleigh quotient, d = 10")
    for name, s in (("Cauchy", cauchy), ("tCG", tcg)):
        x, L = rtr(rayleigh(A), x0, s, np.pi)
        print("  %-7s k = %4d  Hessian calls = %4d  |grad| = %.1e  f - lmin = %.1e" % (name, len(L)-1, L[-1, 3], L[-1, 0], L[-1, 1] - np.linalg.eigvalsh(A)[0]))
    n = 10; C = rand_sym(n, rng); Y0 = rand_rows(n, 2, rng)
    print("Max-Cut, n = 10, p = 2")
    for name, s in (("Cauchy", cauchy), ("tCG", tcg)):
        Y, L = rtr(maxcut(C), Y0, s, np.pi*np.sqrt(n))
        S = C - np.diag(np.sum((C @ Y)*Y, axis=1))
        print("  %-7s k = %4d  Hessian calls = %4d  |grad| = %.1e  f = %.6f  lmin(S) = %.1e" % (name, len(L)-1, L[-1, 3], L[-1, 0], L[-1, 1], np.linalg.eigvalsh(S)[0]))
