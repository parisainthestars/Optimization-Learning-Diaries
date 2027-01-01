# Week 11 - Frechet mean on the sphere, and Tyler's estimator on P_d   (needs week9.py for rtr, tcg)
import numpy as np
from week9 import rtr, tcg

nm = np.linalg.norm

# ---------- Frechet mean: f(x) = 1/(2n) sum dist(x, x_j)^2,  the x_j are the rows of X
def polar(X, x):                               # angles th_j and unit directions u_j = Log_x(x_j)/th_j
    c = X @ x; W = X - np.outer(c, x); s = nm(W, axis=1)
    return np.arctan2(s, c), W/np.maximum(s, 1e-300)[:, None]

def cost(X, x):
    return np.mean(polar(X, x)[0]**2)/2

def grad(X, x):
    th, U = polar(X, x)
    return -(th @ U)/len(X)

def hess(X, x, v):                             # mean of  <u,v>u + th*cot(th)*(v - <u,v>u)
    th, U = polar(X, x); k = np.where(th > 1e-9, th/np.tan(np.maximum(th, 1e-9)), 1.)
    a = U @ v
    return np.mean(k)*v + ((1 - k)*a) @ U/len(X)

def exp(x, v):
    t = nm(v)
    return x if t == 0 else np.cos(t)*x + np.sin(t)*v/t

def rgd(X, x, tol=1e-9, kmax=20000):           # step 1: x <- Exp_x( mean of Log_x(x_j) )
    for k in range(kmax):
        g = grad(X, x)
        if nm(g) <= tol: break
        x = exp(x, -g); x = x/nm(x)
    return x, k

def rgd_ls(X, x, tol=1e-9, kmax=20000):        # backtracking
    for k in range(kmax):
        g = grad(X, x); q = g @ g; t = 2.; f = cost(X, x) + 1e-15
        if np.sqrt(q) <= tol: break
        while cost(X, exp(x, -t*g)) > f - 0.1*t*q and t > 1e-12: t /= 2
        x = exp(x, -t*g); x = x/nm(x)
    return x, k

def problem(X):
    from types import SimpleNamespace as N
    return N(f=lambda x: cost(X, x), grad=lambda x: grad(X, x), hess=lambda x, v: hess(X, x, v), retr=exp)

def spectrum(X, x):                            # eigenvalues of Hess f(x) on T_x
    Q = np.linalg.svd(x[None])[2][1:]
    return np.linalg.eigvalsh(np.array([Q @ hess(X, x, q) for q in Q]))

def cap(n, d, r, rng):                         # n points at distance <= r from the pole e_d
    v = rng.standard_normal((n, d)); v[:, -1] = 0; v /= nm(v, axis=1)[:, None]
    t = r*np.sqrt(rng.random(n))[:, None]
    return np.cos(t)*np.eye(d)[-1] + np.sin(t)*v

def rand_pt(d, rng):
    x = rng.standard_normal(d); return x/nm(x)

# ---------- Tyler: f(S) = log det S + (d/n) sum log x_j' S^-1 x_j
def tyler_f(X, S):
    n, d = X.shape
    return np.linalg.slogdet(S)[1] + d*np.mean(np.log(np.sum(X*np.linalg.solve(S, X.T).T, axis=1)))

def tyler_map(X, S):                           # F(S) = (d/n) sum x_j x_j'/(x_j' S^-1 x_j),  grad f(S) = S - F(S)
    n, d = X.shape
    q = np.sum(X*np.linalg.solve(S, X.T).T, axis=1)
    return d/n*(X/q[:, None]).T @ X

def gnorm(X, S):                               # norm of grad f in the Fisher-Rao metric
    M = np.linalg.solve(S, S - tyler_map(X, S))
    return np.sqrt(max(np.trace(M @ M), 0))

def tyler(X, tol=1e-10, kmax=1000):            # RGD, step 1, R_S(U) = S + U
    S = np.eye(X.shape[1]); h = []
    for k in range(kmax):
        h.append(gnorm(X, S))
        if h[-1] <= tol: break
        S = tyler_map(X, S); S = S*len(S)/np.trace(S)
    return S, h

def dist(A, B):                                # Fisher-Rao distance
    return nm(np.log(np.linalg.eigvals(np.linalg.solve(A, B)).real))

def student(n, L, nu, rng):                    # heavy tails for small nu
    Z = rng.standard_normal((n, len(L))) @ L.T
    return Z if np.isinf(nu) else Z/np.sqrt(rng.chisquare(nu, n)/nu)[:, None]

if __name__ == "__main__":
    rng = np.random.default_rng(1); d, n = 3, 50; X = cap(n, d, 0.5, rng); x0 = rand_pt(d, rng)
    x, v = rand_pt(d, rng), rng.standard_normal(d); v -= (x @ v)*x; v /= nm(v); t = 1e-4
    p = [cost(X, exp(x, s*v)) for s in (-t, 0, t)]
    print("checks: grad %.1e  Hess %.1e" % (abs((p[2] - p[0])/(2*t) - grad(X, x) @ v), abs((p[2] - 2*p[1] + p[0])/t**2 - v @ hess(X, x, v))))
    a, ka = rgd(X, x0, 1e-7); b, kb = rgd_ls(X, x0, 1e-7); c, L = rtr(problem(X), x0, tcg, np.pi, 1e-7)
    print("RGD step 1: %d,  RGD line search: %d,  RTR: %d iterations" % (ka, kb, len(L) - 1))
    print("distance between the limits", nm(a - b), nm(a - c), " spectrum", spectrum(X, a))
    d, n = 5, 200; G = rng.standard_normal((d, d)); St = G @ G.T; St *= d/np.trace(St); C = np.linalg.cholesky(St)
    for nu in (np.inf, 3, 1):
        X = student(n, C, nu, rng); S, h = tyler(X); W = X.T @ X/n; W *= d/np.trace(W)
        print("nu = %4s:  Tyler k = %d, |grad| = %.1e, dist to truth: Tyler %.3f, sample covariance %.3f" % (nu, len(h) - 1, h[-1], dist(St, S), dist(St, W)))
