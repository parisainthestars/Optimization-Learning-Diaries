"""Week 7: Riemannian Hessian of f(X) = tr(X'AX) on St(n,p), exact and by finite differences."""
import numpy as np

sym = lambda B: (B + B.T) / 2
proj = lambda X, Z: Z - X @ sym(X.T @ Z)

def grad(A, X):
    return 2 * proj(X, A @ X)

def hess(A, X, U):
    return 2 * proj(X, A @ U - U @ (X.T @ A @ X))

def retr(X, V):                       # polar retraction
    P, s, Wt = np.linalg.svd(X + V, False)
    return P @ Wt

def hess_fd(A, X, U, t):
    return (proj(X, grad(A, retr(X, t * U))) - grad(A, X)) / t

if __name__ == "__main__":
    nm = np.linalg.norm; r = np.random.default_rng(0); n, p = 10, 4
    A = sym(r.normal(size=(n, n))); X = np.linalg.qr(r.normal(size=(n, p)))[0]
    U = proj(X, r.normal(size=(n, p))); U /= nm(U); V = proj(X, r.normal(size=(n, p)))
    H = hess(A, X, U)
    for t in (1e-1, 1e-2, 1e-4, 1e-6, 1e-7, 1e-8, 1e-10, 1e-12):
        fw = nm(hess_fd(A, X, U, t) - H); ce = nm((hess_fd(A, X, U, t) + hess_fd(A, X, U, -t)) / 2 - H)
        print(f"t={t:.0e}  forward {fw:.2e}  fw/t {fw/t:.3f}  central {ce:.2e}")
    print("symmetry", np.sum(V * H) - np.sum(U * hess(A, X, V)), "tangent", nm(sym(X.T @ H)), "|H|", nm(H))
    bad = 2 * proj(X, A @ U) - proj(X, U @ X.T @ A @ X); print("website formula error", nm(bad - H))
    q = np.sum(U * (2 * A @ U)) - np.trace(U.T @ U @ (2 * X.T @ A @ X)); print("quad form", q - np.sum(U * H))
